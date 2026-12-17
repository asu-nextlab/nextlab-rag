"""Command-line commands for building and verifying Next Lab datasets."""

import argparse
import json
import os
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

from nextlab.config import ConfigError, load_config_file, merge_config, read_jsonl

from .interfaces import DataConfig
from .pipeline import DataPipeline, run_reviewed_export, verify_dataset, verify_reviewed_export

_CHUNK_OPS = ("add", "update", "upsert", "remove")
_CHUNK_FIELDS = ("doc_id", "chunk_id", "text", "section_heading", "section_level", "rights_status", "license_status")


def _source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    for name in ("collector", "normalizer", "redactor", "chunker"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--chunk-overlap", type=int)
    parser.add_argument("--rights-status")
    parser.add_argument("--dataset-version")


def _chunk_commands(commands: argparse.ArgumentParser) -> None:
    subcommands = commands.add_subparsers(dest="chunk_command", required=True)
    for name in (*_CHUNK_OPS, "apply"):
        command = subcommands.add_parser(name)
        command.add_argument("--dataset-dir", type=Path, required=True)
        command.add_argument("--redactor", default="none")
        command.add_argument("--dataset-version")
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--json", action="store_true", help="Print the result as JSON")
        if name == "apply":
            command.add_argument("--patch", type=Path, required=True)
        else:
            command.add_argument("--file", type=Path)
            if name == "remove":
                command.add_argument("--chunk-id", action="append", default=[])
            else:
                for field in _CHUNK_FIELDS:
                    command.add_argument(f"--{field.replace('_', '-')}", type=int if field == "section_level" else str)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nextlab data", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Build a dataset from raw sources")
    _source_args(run)

    verify = commands.add_parser("verify", help="Check the required dataset files and their records")
    verify.add_argument("--dataset-dir", type=Path, required=True)

    export = commands.add_parser("export", help="Build or verify a reviewed export")
    export.add_argument("--repo-root", type=Path, default=Path.cwd())
    export.add_argument("--export-dir", type=Path, required=True)
    export.add_argument("--review-dir", type=Path, required=True)
    export.add_argument("--input-dir", type=Path, action="append")
    export.add_argument("--verify-only", action="store_true")

    update = commands.add_parser("update", help="Add, replace, remove, or re-chunk documents")
    _source_args(update)
    update.add_argument("--dataset-dir", type=Path)
    update.add_argument("--seed-url", dest="seed_urls", action="append")
    update.add_argument("--max-pages", type=int)
    update.add_argument("--license-status")
    for name in ("remove-doc-id", "remove-url", "rechunk-doc-id"):
        update.add_argument(f"--{name}", action="append", default=[])
    for name in ("rechunk-all", "force", "dry-run"):
        update.add_argument(f"--{name}", action="store_true")

    _chunk_commands(commands.add_parser("chunks", help="Edit individual dataset chunks"))
    for command in (run, verify, export, update):
        command.add_argument("--json", action="store_true", help="Print the result as JSON")
    return parser


def _resolve_config(args: argparse.Namespace) -> tuple[DataConfig, str | None]:
    file_data = load_config_file(args.config, section="data") if args.config else None
    cli_overrides = {field.name: getattr(args, field.name, None) for field in fields(DataConfig)}
    if getattr(args, "dataset_dir", None) is not None:
        cli_overrides["output_dir"] = args.dataset_dir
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
    config = merge_config(DataConfig, file_data=file_data, env_overrides=env_overrides, cli_overrides=cli_overrides)
    explicit_version = any(
        (layer or {}).get("dataset_version") is not None for layer in (cli_overrides, env_overrides, file_data)
    )
    return config, config.dataset_version if explicit_version else None


def _read_chunk_file(path: Path) -> Any:
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _chunk_patch(args: argparse.Namespace) -> dict[str, list[Any]]:
    edits: dict[str, list[Any]] = {name: [] for name in _CHUNK_OPS}
    name = args.chunk_command
    if name == "apply":
        patch = _read_chunk_file(args.patch)
        if isinstance(patch, dict) and "op" not in patch:
            for operation, rows in patch.items():
                if operation not in edits or not isinstance(rows, list):
                    raise ValueError(f"Expected a list for each chunk operation in {args.patch}")
                edits[operation].extend(rows)
        else:
            for row in patch if isinstance(patch, list) else [patch]:
                if not isinstance(row, dict) or row.get("op") not in _CHUNK_OPS:
                    raise ValueError(f"Expected a chunk operation in {args.patch}")
                edits[row["op"]].append({key: value for key, value in row.items() if key != "op"})
    else:
        if args.file:
            rows = _read_chunk_file(args.file)
            edits[name].extend(rows if isinstance(rows, list) else [rows])
        if name == "remove":
            edits[name].extend(args.chunk_id)
        else:
            inline = {key: getattr(args, key) for key in _CHUNK_FIELDS if getattr(args, key) is not None}
            if inline:
                edits[name].append(inline)
    edits["remove"] = [row.get("chunk_id") if isinstance(row, dict) else row for row in edits["remove"]]
    return edits


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            config, _ = _resolve_config(args)
            result = DataPipeline(config).run()
            counts = result["counts"]
            status = f"Built dataset {result['dataset_version']}"
        elif args.command == "verify":
            result = verify_dataset(args.dataset_dir)
            counts = result
            status = "Verified dataset"
        elif args.command in {"update", "chunks"}:
            if args.command == "update":
                config, version = _resolve_config(args)
                result = DataPipeline(config).update(
                    remove_doc_ids=args.remove_doc_id, remove_urls=args.remove_url,
                    rechunk_doc_ids=args.rechunk_doc_id, rechunk_all=args.rechunk_all,
                    force=args.force, dry_run=args.dry_run, dataset_version=version,
                )
            else:
                config = DataConfig(output_dir=args.dataset_dir, redactor=args.redactor)
                result = DataPipeline(config).update_chunks(
                    **_chunk_patch(args), dry_run=args.dry_run, dataset_version=args.dataset_version,
                )
            counts = result["counts"]
            status = f"Dataset {result['dataset_version']} is unchanged"
            if result["changed"]:
                action = "Would update" if args.dry_run else "Updated"
                status = f"{action} dataset {result['dataset_version']}"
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
