"""Configuration and results for training workflows."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nextlab.config import ConfigError

METHODS = ("qlora", "lora", "full_bf16")
PROMPT_STYLES = ("qwen", "compact", "natural")
EXPORT_FORMATS = ("gguf-plan", "hf-merged")


def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ConfigError(f"{name} must be a positive integer")


@dataclass
class DatasetPrepConfig:
    prepared_path: Path
    output_dir: Path
    prompt_style: str = "qwen"
    max_sources: int = 5
    max_per_doc: int = 2
    val_fraction: float = 0.15
    min_val_examples: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.prompt_style not in PROMPT_STYLES:
            raise ConfigError(f"prompt_style must be one of {PROMPT_STYLES}")
        _positive_int("max_sources", self.max_sources)
        _positive_int("max_per_doc", self.max_per_doc)
        if type(self.val_fraction) not in (int, float) or not 0 <= self.val_fraction <= 1:
            raise ConfigError("val_fraction must be between 0 and 1")
        if type(self.min_val_examples) is not int or self.min_val_examples < 0:
            raise ConfigError("min_val_examples must be a non-negative integer")


@dataclass
class TrainingConfig:
    model_id: str = "Qwen/Qwen3.5-0.8B"
    model_revision: str | None = None
    method: str = "qlora"
    train_file: Path = Path("training/data/gen_sft_train.jsonl")
    val_file: Path = Path("training/data/gen_sft_val.jsonl")
    eval_files: list[Path] = field(default_factory=list)
    run_dir: Path = Path("training/runs/run-0001")
    epochs: int = 2
    lr: float = 1e-4
    grad_accum: int = 4
    lora_r: int = 16
    max_len: int = 3072
    seed: int = 0
    skip_generation_check: bool = False

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ConfigError(f"method must be one of {METHODS}")
        for name in ("epochs", "grad_accum", "lora_r", "max_len"):
            _positive_int(name, getattr(self, name))
        if type(self.lr) not in (int, float) or self.lr <= 0 or not math.isfinite(self.lr):
            raise ConfigError("lr must be a finite positive number")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ConfigError("model_id must be non-empty")
        if not isinstance(self.eval_files, list) or any(
            not isinstance(path, (Path, str)) for path in self.eval_files
        ):
            raise ConfigError("eval_files must be a list of paths")
        if type(self.skip_generation_check) is not bool:
            raise ConfigError("skip_generation_check must be a boolean")


@dataclass
class TrainingPlan:
    manifest: dict[str, Any]
    manifest_path: Path
    command: list[str] | None = None


@dataclass
class ExportResult:
    checkpoint_kind: str
    export_format: str
    output_dir: Path
    manifest_path: Path
