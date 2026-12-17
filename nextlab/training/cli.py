"""Command-line tools for dataset preparation, training, and model export."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import get_type_hints

from nextlab.config import ConfigError, load_config_file, merge_config, parse_bool_env, to_manifest_dict

from .interfaces import (
    EXPORT_FORMATS,
    METHODS,
    PROMPT_STYLES,
    DatasetPrepConfig,
    TrainingConfig,
)
from .pipeline import TrainingPipeline, assemble_sft_dataset, export_model


@dataclass
class _ExportConfig:
    checkpoint_dir: Path
    output_dir: Path
    export_format: str = "gguf-plan"
    base_model_id: str | None = None
    quant: str = "Q8_0"


def _add_training_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--model", dest="model_id")
    parser.add_argument("--model-revision")
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--val-file", type=Path)
    parser.add_argument("--eval-file", action="append", dest="eval_files", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--grad-accum", type=int)
    parser.add_argument("--lora-r", type=int)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--skip-generation-check", action=argparse.BooleanOptionalAction)
    parser.add_argument("--repo-root", type=Path, help="Path to a Next Lab checkout")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nextlab train", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Build SFT splits from prepared evaluation records")
    prepare.add_argument("--prepared-path", "--prepared", dest="prepared_path", type=Path)
    prepare.add_argument("--output-dir", type=Path)
    prepare.add_argument("--prompt-style", choices=PROMPT_STYLES)
    prepare.add_argument("--max-sources", type=int)
    prepare.add_argument("--max-per-doc", type=int)
    prepare.add_argument("--val-fraction", type=float)
    prepare.add_argument("--min-val-examples", type=int)
    prepare.add_argument("--seed", type=int)

    leakage = commands.add_parser("check-leakage", help="Check both training splits against evaluation files")
    leakage.add_argument("--report", "--leakage-report", dest="report_path", type=Path)
    _add_training_options(leakage)

    run = commands.add_parser("run", help="Plan or run fine-tuning")
    _add_training_options(run)
    run.add_argument("--dry-run", action="store_true")

    export = commands.add_parser("export", help="Plan GGUF conversion or export a Hugging Face model")
    export.add_argument("--checkpoint-dir", type=Path)
    export.add_argument("--output-dir", type=Path)
    export.add_argument("--format", dest="export_format", choices=EXPORT_FORMATS)
    export.add_argument("--base-model-id")
    export.add_argument("--quant")

    for command in (prepare, leakage, run, export):
        command.add_argument("--config", type=Path, help="TOML or JSON configuration file")
    return parser


def _resolve_config(cls, args: argparse.Namespace, *, section: str, **overrides):
    config_path = args.config or os.environ.get("NEXTLAB_TRAIN_CONFIG")
    file_data = load_config_file(config_path, section=section) if config_path else None
    annotations = get_type_hints(cls)
    env_overrides = {}
    cli_overrides = {}
    for field in fields(cls):
        name = field.name
        cli_overrides[name] = getattr(args, name, None)
        if cli_overrides[name] is not None:
            continue
        key = f"NEXTLAB_TRAIN_{name.upper()}"
        value = os.environ.get(key)
        if not value:
            continue
        annotation = annotations[name]
        try:
            if annotation is bool:
                value = parse_bool_env(key)
            elif annotation is int or annotation is float:
                value = annotation(value)
            elif annotation == list[Path]:
                value = value.split(os.pathsep)
        except ValueError as exc:
            raise ConfigError(f"Invalid value for {key}: {exc}") from exc
        env_overrides[name] = value
    return merge_config(
        cls, file_data=file_data, env_overrides=env_overrides, cli_overrides={**cli_overrides, **overrides}
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "prepare":
            config = _resolve_config(DatasetPrepConfig, args, section="prepare")
            result = assemble_sft_dataset(config)
        elif args.command == "export":
            config = _resolve_config(_ExportConfig, args, section="export")
            result = to_manifest_dict(export_model(**asdict(config)))
        else:
            config = _resolve_config(TrainingConfig, args, section="train")
            pipeline = TrainingPipeline(config, repo_root=args.repo_root)
            if args.command == "check-leakage":
                report = pipeline.check_leakage(args.report_path or config.run_dir / "leakage-report.json")
                print(json.dumps(asdict(report), indent=2))
                return 0 if report.passed else 1
            result = pipeline.run(dry_run=args.dry_run)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 2
    print(json.dumps(result, indent=2))
    return 0
