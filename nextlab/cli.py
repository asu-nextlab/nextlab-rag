"""Dispatch Next Lab commands without importing their optional dependencies."""

import argparse
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_PIPELINES = {
    "data": "nextlab.data.cli",
    "rag": "nextlab.rag.cli",
    "train": "nextlab.training.cli",
    "eval": "nextlab.evaluation.cli",
}
_COMMAND_HELP = {
    "data": "Build and verify datasets",
    "rag": "Index, search, and answer questions",
    "train": "Prepare, train, and export models",
    "eval": "Compare retrieval and answer results",
    "demo": "Launch the web demo",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nextlab", description="Next Lab pipeline tools", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in _COMMAND_HELP.items():
        commands.add_parser(command, help=help_text, add_help=False)
    return parser


def _run_demo(argv: list[str]) -> int | None:
    app = Path(__file__).resolve().parents[1] / "demo" / "app.py"
    if not app.is_file():
        raise ValueError("Demo app is missing. Run python demo/app.py from a Next Lab checkout.")

    spec = spec_from_file_location("_nextlab_demo_app", app)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load demo app at {app}.")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[spec.name]
        raise
    return module.main(argv)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    # Each command parses its own options, including --help.
    command = build_parser().parse_args(args[:1]).command
    remaining = args[1:]
    try:
        if command == "demo":
            result = _run_demo(remaining)
        else:
            module_name = _PIPELINES[command]
            try:
                module = import_module(module_name)
            except ModuleNotFoundError as exc:
                if exc.name and (module_name == exc.name or module_name.startswith(f"{exc.name}.")):
                    raise ValueError(f"The {command} command is unavailable. Missing module {exc.name}.") from exc
                raise ValueError(
                    f"The {command} command requires optional dependency {exc.name!r}. "
                    f"Install the matching extra from pyproject.toml."
                ) from exc
            result = module.main(remaining)
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0 if result is None else result
