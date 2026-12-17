"""Command-line commands for building and verifying Next Lab datasets."""

import argparse
import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

from nextlab.config import ConfigError, load_config_file, merge_config

from .interfaces import DataConfig
from .pipeline import DataPipeline, run_reviewed_export, verify_dataset, verify_reviewed_export


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nextlab data", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Build a dataset from raw sources")
    run.add_argument("--config", type=Path)
    run.add_argument("--input-dir", type=Path)
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--collector")
    run.add_argument("--normalizer")
    run.add_argument("--redactor")
    run.add_argument("--chunker")
    run.add_argument("--chunk-size", type=int)
    run.add_argument("--chunk-overlap", type=int)
    run.add_argument("--rights-status")
    run.add_argument("--dataset-version")

    verify = commands.add_parser("verify", help="Check the required dataset files and their records")
    verify.add_argument("--dataset-dir", type=Path, required=True)

    export = commands.add_parser("export", help="Build or verify a reviewed export")
    export.add_argument("--repo-root", type=Path, default=Path.cwd())
    export.add_argument("--export-dir", type=Path, required=True)
    export.add_argument("--review-dir", type=Path, required=True)
    export.add_argument("--input-dir", type=Path, action="append")
    export.add_argument("--verify-only", action="store_true")

    for command in (run, verify, export):
        command.add_argument("--json", action="store_true", help="Print the result as JSON")
    return parser


def _resolve_run_config(args: argparse.Namespace) -> DataConfig:
    file_data = load_config_file(args.config, section="data") if args.config else None
    cli_overrides = {field.name: getattr(args, field.name, None) for field in fields(DataConfig)}
    env_overrides: dict[str, Any] = {}
    for field in fields(DataConfig):
        name = f"NEXTLAB_DATA_{field.name.upper()}"
        value = os.environ.get(name)
        if value is None or cli_overrides[field.name] is not None:
            continue
        try:
            if field.type is int:
                env_overrides[field.name] = int(value)
            elif field.name == "seed_urls":
                env_overrides[field.name] = json.loads(value)
            else:
                env_overrides[field.name] = value
        except ValueError as exc:
            raise ConfigError(f"Invalid value for {name}") from exc
    return merge_config(DataConfig, file_data=file_data, env_overrides=env_overrides, cli_overrides=cli_overrides)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            result = DataPipeline(_resolve_run_config(args)).run()
            counts = result["counts"]
            status = f"Built dataset {result['dataset_version']}"
        elif args.command == "verify":
            result = verify_dataset(args.dataset_dir)
            counts = result
            status = "Verified dataset"
        elif args.verify_only:
            result = verify_reviewed_export(args.repo_root, args.export_dir, args.review_dir)
            counts = result
            status = "Verified reviewed export"
        else:
            result = run_reviewed_export(args.repo_root, args.export_dir, args.review_dir, input_dirs=args.input_dir)
            counts = result["output"]
            status = "Built reviewed export"
    except (ConfigError, ValueError, OSError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        print(f"{status} with {counts['documents']} documents and {counts['chunks']} chunks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
