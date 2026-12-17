"""Configuration and manifest helpers shared by the Next Lab pipelines."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import tomllib
import urllib.parse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

T = TypeVar("T")
_SECRET_KEYS = ("api_key", "token", "secret", "password", "authorization")
_URL_SECRET_PARAMS = ("api_key", "apikey", "key", "token", "secret", "password", "auth", "sig", "signature")


class ConfigError(ValueError):
    pass


def load_config_file(path: Path | str, *, section: str | None = None) -> dict[str, Any]:
    path = Path(path)
    readers = {".toml": tomllib.load, ".json": json.load}
    reader = readers.get(path.suffix.lower())
    if reader is None:
        raise ConfigError(f"Unsupported config extension for {path}. Use .toml or .json.")

    try:
        with path.open("rb") as source:
            data = reader(source)
    except (OSError, UnicodeError, tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Could not load {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Config in {path} must be an object.")
    if section is not None and section in data:
        if not isinstance(data[section], dict):
            raise ConfigError(f"Config section {section!r} in {path} must be an object.")
        stray = sorted(
            str(key) for key, val in data.items() if key != section and not isinstance(val, dict)
        )
        if stray:
            raise ConfigError(
                f"Unexpected top-level keys alongside [{section}] in {path}: {', '.join(stray)}."
            )
        return dict(data[section])
    return dict(data)


def _coerce_paths(annotation: Any, value: Any) -> Any:
    if isinstance(annotation, str):
        annotation = annotation.strip("'\"").replace(" ", "").replace("pathlib.", "").replace("typing.", "")
    if annotation in (Path, Path | None, "Path", "Path|None", "None|Path", "Optional[Path]"):
        return Path(value) if isinstance(value, str) else value
    if annotation in ("list[Path]", "List[Path]") or (
        get_origin(annotation) is list and get_args(annotation) == (Path,)
    ):
        if isinstance(value, list):
            return [Path(item) if isinstance(item, str) else item for item in value]
    return value


def merge_config(
    cls: type[T],
    *,
    defaults: Mapping[str, Any] | None = None,
    file_data: Mapping[str, Any] | None = None,
    env_overrides: Mapping[str, Any] | None = None,
    cli_overrides: Mapping[str, Any] | None = None,
) -> T:
    if not isinstance(cls, type) or not is_dataclass(cls):
        raise ConfigError("Expected a dataclass type.")

    config_fields = fields(cls)
    allowed = {field.name for field in config_fields}
    unknown = set()
    merged = {}
    for overrides, skip_none in (
        (defaults, False),
        (file_data, False),
        (env_overrides, True),
        (cli_overrides, True),
    ):
        for key, value in (overrides or {}).items():
            if key not in allowed:
                unknown.add(key)
            elif value is not None or not skip_none:
                merged[key] = value
    if unknown:
        unknown_keys = ", ".join(sorted(map(str, unknown)))
        allowed_keys = ", ".join(sorted(allowed))
        raise ConfigError(f"Unknown config keys: {unknown_keys}. Allowed keys: {allowed_keys}.")

    try:
        annotations = get_type_hints(cls)
    except (AttributeError, NameError, TypeError):
        annotations = {field.name: field.type for field in config_fields}

    try:
        return cls(**{key: _coerce_paths(annotations[key], value) for key, value in merged.items()})
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid {cls.__name__}: {exc}") from exc


def _redact_url(text: str) -> str:
    stripped = text.strip()
    lower = stripped.lower()
    if not (lower.startswith("http://") or lower.startswith("https://")):
        return text
    parsed = urllib.parse.urlsplit(stripped)
    changed = False
    netloc = parsed.netloc
    if parsed.username is not None or parsed.password is not None:
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        netloc = f"[REDACTED]@{host}{port}"
        changed = True
    query = parsed.query
    if query:
        pairs = urllib.parse.parse_qsl(query, keep_blank_values=True)
        scrubbed = []
        for name, val in pairs:
            if any(frag in name.lower() for frag in _URL_SECRET_PARAMS):
                scrubbed.append((name, "REDACTED"))
                changed = True
            else:
                scrubbed.append((name, val))
        if changed:
            query = urllib.parse.urlencode(scrubbed)
    if not changed:
        return text
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))


def url_origin(url: str | None) -> tuple[str, str, int | None] | None:
    if not url or not isinstance(url, str):
        return None
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    return parsed.scheme.lower(), parsed.hostname.lower(), port


def resolve_backend_layers(layers: Sequence[dict[str, Any]], *, backend: str | None = None) -> None:
    """Resolve mutually exclusive base_url vs model_path across precedence layers.

    When an effective backend ("openai" or "hf") is given or set in the layers,
    discards overrides for the other backend before applying precedence. Also
    prevents a higher-priority base_url targeting a different origin from
    inheriting an api_key paired with a lower-priority base_url.
    """
    effective = backend
    if effective is None:
        for layer in reversed(layers):
            candidate = layer.get("backend")
            if candidate is not None:
                effective = str(candidate)
                break
    if effective == "openai":
        for layer in layers:
            layer.pop("model_path", None)
    elif effective == "hf":
        for layer in layers:
            layer.pop("base_url", None)
            layer.pop("api_key", None)
        return
    for index in range(len(layers) - 1, -1, -1):
        layer = layers[index]
        if layer.get("base_url") is not None:
            winning_origin = url_origin(str(layer["base_url"]))
            for other in layers:
                other.pop("model_path", None)
            for lower_idx in range(index):
                effective_origin = None
                for k in range(lower_idx, -1, -1):
                    candidate_url = layers[k].get("base_url")
                    if candidate_url is not None:
                        effective_origin = url_origin(str(candidate_url))
                        break
                if effective_origin is not None and effective_origin != winning_origin:
                    layers[lower_idx].pop("api_key", None)
            break
        if layer.get("model_path") is not None:
            for other in layers:
                other.pop("base_url", None)
                other.pop("api_key", None)
            break


def redact_secrets(value: Any) -> Any:
    """Return a JSON-ready copy, with secret values and URL credentials removed."""
    if is_dataclass(value) and not isinstance(value, type):
        value = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, Mapping):
        return {
            key: "[REDACTED]"
            if item is not None and any(fragment in str(key).lower() for fragment in _SECRET_KEYS)
            else redact_secrets(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_secrets(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return _redact_url(value)
    return value


def to_manifest_dict(obj: Any) -> Any:
    """Serialize config values for a run manifest and redact secrets."""
    return redact_secrets(obj)


def parse_bool_env(name: str, env: Mapping[str, str] | None = None) -> bool | None:
    value = (os.environ if env is None else env).get(name, "").strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    if not value:
        return None
    raise ConfigError(f"Invalid boolean for {name}. Use 1/0, true/false, yes/no, or on/off.")


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, line {line_number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}, line {line_number}: expected a JSON object")
            rows.append(row)
    return rows


def _atomic_write(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        with temp:
            temp.writelines(lines)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    _atomic_write(path, (json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def write_json(path: Path, payload: Any) -> None:
    _atomic_write(path, (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",))
