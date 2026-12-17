from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

import nextlab
from nextlab import cli
from nextlab.config import (
    ConfigError,
    load_config_file,
    merge_config,
    parse_bool_env,
    read_jsonl,
    redact_secrets,
    sha256_file,
    to_manifest_dict,
    write_json,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class ExampleConfig:
    path: Path = Path("default")
    optional_path: Optional[Path] = None
    fallback_path: Path | None = None
    paths: list[Path] = field(default_factory=list)
    label: str = "default"
    limit: int = 1
    enabled: bool = True


@pytest.mark.parametrize(
    ("name", "contents"),
    [("config.toml", "[data]\ncount = 3"), ("config.json", '{"data": {"count": 3}}')],
)
def test_load_config_file(tmp_path, name, contents):
    path = tmp_path / name
    path.write_text(contents, encoding="utf-8")
    assert load_config_file(str(path)) == {"data": {"count": 3}}
    assert load_config_file(path, section="data") == {"count": 3}
    assert load_config_file(path, section="rag") == {"data": {"count": 3}}


def test_load_flat_config(tmp_path):
    path = tmp_path / "flat.toml"
    path.write_text("count = 3", encoding="utf-8")
    assert load_config_file(path, section="data") == {"count": 3}


@pytest.mark.parametrize(
    ("name", "contents", "section"),
    [
        ("missing.toml", None, None),
        ("bad.toml", "data = [", None),
        ("bad.json", '{"data":', None),
        ("array.json", "[]", None),
        ("section.toml", "data = 3", "data"),
        ("section.json", '{"data": null}', "data"),
        ("unsupported.yaml", "data: 3", None),
    ],
)
def test_reject_invalid_config(tmp_path, name, contents, section):
    path = tmp_path / name
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    with pytest.raises(ConfigError, match=name):
        load_config_file(path, section=section)


def test_merge_config_precedence_and_falsey_values():
    result = merge_config(
        ExampleConfig,
        defaults={"path": "defaults", "limit": 2, "enabled": True, "label": "defaults"},
        file_data={"path": "file", "limit": 3, "enabled": True, "label": "file", "paths": ["file"]},
        env_overrides={"path": "environment", "limit": 0, "enabled": None, "label": "env"},
        cli_overrides={"path": "cli", "limit": None, "enabled": False, "label": "", "paths": []},
    )
    assert result == ExampleConfig(path=Path("cli"), limit=0, enabled=False, label="", paths=[])
    assert merge_config(ExampleConfig, defaults={"label": "defaults"}).label == "defaults"
    assert merge_config(ExampleConfig, env_overrides={"path": None}).path == Path("default")
    file_config = merge_config(ExampleConfig, file_data={"path": "file"}, cli_overrides={"path": None})
    assert file_config.path == Path("file")
    cleared_path = merge_config(ExampleConfig, defaults={"optional_path": "default"}, file_data={"optional_path": None})
    assert cleared_path.optional_path is None


def test_merge_config_coerces_paths():
    path = Path("existing")
    result = merge_config(
        ExampleConfig,
        file_data={"path": "one", "optional_path": "two", "fallback_path": "three", "paths": ["four", path]},
    )
    assert result.path == Path("one")
    assert result.optional_path == Path("two")
    assert result.fallback_path == Path("three")
    assert result.paths == [Path("four"), path]
    assert result.paths[1] is path


def test_merge_config_coerces_paths_with_unresolved_annotations():
    @dataclass
    class ForwardReferences(ExampleConfig):
        unrelated: UnimportedType | None = None  # type: ignore[name-defined]

    result = merge_config(
        ForwardReferences,
        file_data={"path": "one", "optional_path": "two", "fallback_path": "three", "paths": ["four"]},
    )
    assert result.path == Path("one")
    assert result.optional_path == Path("two")
    assert result.fallback_path == Path("three")
    assert result.paths == [Path("four")]


def test_merge_config_checks_unknown_keys_in_all_layers():
    with pytest.raises(ConfigError) as error:
        merge_config(
            ExampleConfig,
            defaults={"unknown_default": 1},
            file_data={"unknown_file": 1},
            env_overrides={"unknown_env": None},
            cli_overrides={"unknown_cli": None},
        )
    assert "unknown_cli, unknown_default, unknown_env, unknown_file" in str(error.value)
    assert "Allowed keys: enabled, fallback_path, label, limit, optional_path, path, paths" in str(error.value)


@pytest.mark.parametrize("wrong_type", [dict, ExampleConfig()])
def test_merge_config_requires_a_dataclass_type(wrong_type):
    with pytest.raises(ConfigError, match="dataclass type"):
        merge_config(wrong_type)


@pytest.mark.parametrize("error_type", [TypeError, ValueError])
def test_merge_config_wraps_dataclass_validation(error_type):
    @dataclass
    class InvalidConfig:
        def __post_init__(self):
            raise error_type("invalid input")

    with pytest.raises(ConfigError, match="Invalid InvalidConfig: invalid input") as error:
        merge_config(InvalidConfig)
    assert isinstance(error.value.__cause__, error_type)


def test_redact_secrets_recurses_without_mutating_the_input():
    config = {
        "API_KEY": "value",
        "password_hint": None,
        "items": [{"Authorization": "value", "path": Path("one")}, {"refresh_TOKEN": "value"}],
        "tuple": ({"secret_value": "value"}, {"password": 0}),
        "name": "visible",
    }
    assert redact_secrets(config) == {
        "API_KEY": "[REDACTED]",
        "password_hint": None,
        "items": [{"Authorization": "[REDACTED]", "path": "one"}, {"refresh_TOKEN": "[REDACTED]"}],
        "tuple": [{"secret_value": "[REDACTED]"}, {"password": "[REDACTED]"}],
        "name": "visible",
    }
    assert config["items"][0] == {"Authorization": "value", "path": Path("one")}


def test_to_manifest_dict_serializes_nested_dataclasses():
    @dataclass
    class Credentials:
        paths: tuple[Path, ...]
        api_key: str

    manifest = to_manifest_dict({"config": Credentials((Path("weights"),), "sensitive")})
    assert json.loads(json.dumps(manifest)) == {"config": {"paths": ["weights"], "api_key": "[REDACTED]"}}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", True), ("TRUE", True), ("yes", True), (" on ", True),
        ("0", False), ("FALSE", False), ("no", False), (" off ", False),
        ("", None), ("  ", None),
    ],
)
def test_parse_bool_env(raw, expected):
    assert parse_bool_env("FLAG", {"FLAG": raw}) is expected


def test_parse_bool_env_uses_the_provided_environment(monkeypatch):
    monkeypatch.setenv("NEXTLAB_TEST_FLAG", "yes")
    assert parse_bool_env("NEXTLAB_TEST_FLAG") is True
    assert parse_bool_env("NEXTLAB_TEST_FLAG", {}) is None
    with pytest.raises(ConfigError, match="NEXTLAB_TEST_FLAG"):
        parse_bool_env("NEXTLAB_TEST_FLAG", {"NEXTLAB_TEST_FLAG": "maybe"})


def test_json_helpers_write_deterministic_files(tmp_path):
    path = tmp_path / "nested" / "rows.jsonl"
    write_jsonl(path, iter([{"name": "café", "id": 1}]))
    assert path.read_text(encoding="utf-8") == '{"id": 1, "name": "café"}\n'
    assert read_jsonl(path) == [{"id": 1, "name": "café"}]
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = path.with_name("manifest.json")
    write_json(manifest, {"count": 1, "name": "café"})
    first = manifest.read_bytes()
    write_json(manifest, {"name": "café", "count": 1})
    assert manifest.read_bytes() == first
    assert json.loads(first) == {"count": 1, "name": "café"}


def test_write_jsonl_keeps_previous_file_after_serialization_error(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, [{"old": True}])
    with pytest.raises(TypeError):
        write_jsonl(path, [{"new": True}, {"broken": object()}])
    assert read_jsonl(path) == [{"old": True}]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("invalid_row", ["[]", "{"])
def test_read_jsonl_reports_invalid_rows(tmp_path, invalid_row):
    path = tmp_path / "rows.jsonl"
    path.write_text(f'\n{{"id": 1}}\n{invalid_row}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="rows.jsonl, line 3"):
        read_jsonl(path)


@pytest.mark.parametrize("name", ["data", "rag", "train", "eval", "demo"])
def test_example_config_parses(name):
    assert load_config_file(ROOT / "configs" / f"{name}.toml", section=name)


def test_import_and_help_use_only_the_standard_library():
    code = """
import sys
import nextlab
from nextlab.cli import main

try:
    main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError('Expected argparse to exit after printing help')

optional = {'qdrant_client', 'fastembed', 'torch', 'transformers', 'peft', 'gradio', 'pypdf', 'yaml', 'numpy'}
assert not optional.intersection(sys.modules)
pipelines = {'nextlab.data', 'nextlab.rag', 'nextlab.training', 'nextlab.evaluation', '_nextlab_demo_app'}
assert not pipelines.intersection(sys.modules)
"""
    result = subprocess.run([sys.executable, "-S", "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "{data,rag,train,eval,demo}" in result.stdout


def test_module_entry_point_prints_help():
    result = subprocess.run(
        [sys.executable, "-S", "-m", "nextlab", "--help"], cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "{data,rag,train,eval,demo}" in result.stdout


@pytest.mark.parametrize(
    ("class_name", "module_name"),
    [
        ("DataPipeline", ".data.pipeline"),
        ("RagPipeline", ".rag.pipeline"),
        ("TrainingPipeline", ".training.pipeline"),
        ("EvaluationPipeline", ".evaluation.pipeline"),
    ],
)
def test_pipeline_class_is_loaded_on_access(monkeypatch, class_name, module_name):
    marker = object()

    def import_pipeline(module, package):
        assert (module, package) == (module_name, "nextlab")
        return SimpleNamespace(**{class_name: marker})

    monkeypatch.setattr(nextlab, "import_module", import_pipeline)
    assert getattr(nextlab, class_name) is marker


@pytest.mark.parametrize(
    ("command", "module_name"),
    [
        ("data", "nextlab.data.cli"),
        ("rag", "nextlab.rag.cli"),
        ("train", "nextlab.training.cli"),
        ("eval", "nextlab.evaluation.cli"),
    ],
)
def test_cli_dispatch_preserves_arguments(monkeypatch, command, module_name):
    arguments = ["--config=example.toml", "subcommand", "--help", "--", "question"]

    def pipeline_main(argv):
        assert argv == arguments
        return 7

    def import_pipeline(module):
        assert module == module_name
        return SimpleNamespace(main=pipeline_main)

    monkeypatch.setattr(cli, "import_module", import_pipeline)
    assert cli.main([command, *arguments]) == 7


def test_cli_reports_missing_pipeline(monkeypatch, capsys):
    def import_pipeline(module):
        raise ModuleNotFoundError(name="nextlab.data")

    monkeypatch.setattr(cli, "import_module", import_pipeline)
    assert cli.main(["data", "run"]) == 2
    assert capsys.readouterr().err.startswith("error: The data command is unavailable.")


@pytest.mark.parametrize("error_type", [ValueError, ConfigError])
def test_cli_reports_validation_errors(monkeypatch, capsys, error_type):
    def pipeline_main(argv):
        raise error_type("invalid settings")

    monkeypatch.setattr(cli, "import_module", lambda module: SimpleNamespace(main=pipeline_main))
    assert cli.main(["train", "run"]) == 2
    assert capsys.readouterr().err == "error: invalid settings\n"


def test_cli_loads_demo_from_checkout(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "nextlab" / "cli.py"))
    monkeypatch.setitem(sys.modules, "_nextlab_demo_app", None)
    demo = tmp_path / "demo" / "app.py"
    demo.parent.mkdir()
    demo.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class DemoConfig:\n"
        "    port: int = 7860\n"
        "def main(argv):\n"
        "    assert argv == ['--resolve-config', '--config=demo.toml']\n",
        encoding="utf-8",
    )
    assert cli.main(["demo", "--resolve-config", "--config=demo.toml"]) == 0


def test_cli_reports_missing_demo(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "nextlab" / "cli.py"))
    assert cli.main(["demo"]) == 2
    assert capsys.readouterr().err == "error: Demo app is missing. Run python demo/app.py from a Next Lab checkout.\n"


def test_redact_secrets_scrubs_url_credentials():
    redacted = redact_secrets(
        {
            "base_url": "https://user:pass@example.invalid/v1?token=SECRET123&mode=fast",
            "padded_url": "  https://user:pass@example.invalid/v1?token=SECRET456&mode=fast  ",
            "api_key": "K",
        }
    )
    assert redacted["api_key"] == "[REDACTED]"
    assert "pass" not in redacted["base_url"]
    assert "SECRET123" not in redacted["base_url"]
    assert "mode=fast" in redacted["base_url"]
    assert "pass" not in redacted["padded_url"]
    assert "SECRET456" not in redacted["padded_url"]
    assert "mode=fast" in redacted["padded_url"]


def test_load_config_file_rejects_stray_top_level_key_with_section(tmp_path):
    path = tmp_path / "stray.toml"
    path.write_text('stray = 1\n[rag]\ntop_k = 5\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="stray"):
        load_config_file(path, section="rag")


def test_resolve_backend_layers_isolates_cross_origin_api_key():
    from nextlab.config import resolve_backend_layers

    file_data = {}
    env = {"base_url": "https://old.invalid/v1", "api_key": "OLD_SECRET"}
    cli_args = {"base_url": "https://new.invalid/v1"}
    resolve_backend_layers((file_data, env, cli_args))
    assert "api_key" not in env

    # Key in env paired with base_url from file must also be cleared when CLI changes origin.
    file_origin = {"base_url": "https://old.invalid/v1"}
    env_key_only = {"api_key": "OLD_SECRET"}
    cli_new = {"base_url": "https://new.invalid/v1"}
    resolve_backend_layers((file_origin, env_key_only, cli_new))
    assert "api_key" not in env_key_only

    # Key in env with no lower-layer base_url is retained for a CLI-specified endpoint.
    env_standalone = {"api_key": "CLI_SECRET"}
    resolve_backend_layers(({}, env_standalone, {"base_url": "https://new.invalid/v1"}))
    assert env_standalone["api_key"] == "CLI_SECRET"

    env_same = {"base_url": "https://same.invalid/v1", "api_key": "SAME_SECRET"}
    cli_same = {"base_url": "https://same.invalid/v1"}
    resolve_backend_layers(({}, env_same, cli_same))
    assert env_same["api_key"] == "SAME_SECRET"

    # Explicit backend selects the matching settings even when another layer names the opposite backend.
    openai_file = {"base_url": "https://old.invalid/v1", "api_key": "OLD_SECRET"}
    openai_env = {"model_path": "/env/weights"}
    resolve_backend_layers((openai_file, openai_env, {"backend": "openai"}))
    assert openai_file["base_url"] == "https://old.invalid/v1"
    assert openai_file["api_key"] == "OLD_SECRET"
    assert "model_path" not in openai_env

    hf_file = {"model_path": "/file/weights"}
    hf_env = {"base_url": "https://env.invalid/v1", "api_key": "ENV_SECRET"}
    resolve_backend_layers((hf_file, hf_env, {"backend": "hf"}))
    assert hf_file["model_path"] == "/file/weights"
    assert "base_url" not in hf_env
    assert "api_key" not in hf_env


def test_eval_example_config_accepts_uncommented_answer_arm():
    import tomllib

    raw = (Path(__file__).resolve().parents[1] / "configs" / "eval.toml").read_text(encoding="utf-8")
    uncommented = "\n".join(
        line[2:] if line.startswith("# ") and ("answer_arms" in line or line.startswith("# name =") or line.startswith("# base_url =")) else line
        for line in raw.splitlines()
    )
    parsed = tomllib.loads(uncommented)
    assert parsed["answer_arms"] == [{"name": "hybrid", "base_url": "http://127.0.0.1:8081/v1"}]
