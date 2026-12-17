"""Configuration for benchmark runs and their arms."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from nextlab.config import ConfigError

RETRIEVAL_MODES = ("hybrid", "dense", "bm25")
EMBEDDERS = ("fastembed", "hashing")
RERANKERS = ("none", "cross_encoder", "fastembed")
PROMPT_STYLES = ("qwen", "compact", "json", "natural")
BACKENDS = ("openai", "hf", "auto")
ANSWER_MODES = ("rag", "closed_book")


def validate_arm_name(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name.strip()
        or name in {".", ".."}
        or any(char in name for char in "/\\|")
        or not name.isprintable()
    ):
        raise ConfigError(f"Invalid arm name {name!r}. Use a name that can appear in a filename and table.")


def _validate_arm_names(names: list[str]) -> None:
    for name in names:
        validate_arm_name(name)
    if len(set(names)) != len(names):
        raise ConfigError("Arm names must be unique")


def select_baseline(names: list[str], baseline: str | None) -> str:
    if not names:
        raise ConfigError("At least one arm is required")
    _validate_arm_names(names)
    if baseline is None:
        return names[0]
    if baseline not in names:
        raise ConfigError(f"Unknown baseline arm {baseline!r}")
    return baseline


def _validate_int(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ConfigError(f"{name} must be an integer of at least {minimum}")


def _validate_choices(config: object, **choices: tuple[str, ...]) -> None:
    for name, options in choices.items():
        if getattr(config, name) not in options:
            raise ConfigError(f"{name} must be one of {', '.join(options)}")


def _validate_paths(config: object, *names: str, required: tuple[str, ...] = ()) -> None:
    for name in names:
        value = getattr(config, name)
        if value is None and name not in required:
            continue
        if not isinstance(value, (str, Path)):
            raise ConfigError(f"{name} must be a path")
        setattr(config, name, Path(value).expanduser())


def _validate_strings(config: object, *names: str) -> None:
    for name in names:
        value = getattr(config, name)
        if value is not None and (
            not isinstance(value, str) or (name != "api_key" and not value.strip())
        ):
            raise ConfigError(f"{name} must be a string")


def _validate_retrieval_arm(config: RetrievalArmConfig | AnswerArmConfig) -> None:
    validate_arm_name(config.name)
    _validate_choices(config, retrieval_mode=RETRIEVAL_MODES, reranker=RERANKERS)
    _validate_int("top_k", config.top_k, 1)
    if config.top_k > 50:
        raise ConfigError("top_k must be at most 50")
    _validate_paths(config, "rag_dir", "dataset_dir")
    _validate_strings(config, "rerank_model")


@dataclass
class RetrievalArmConfig:
    name: str
    retrieval_mode: str = "hybrid"
    reranker: str = "none"
    rerank_model: str | None = None
    top_k: int = 10
    candidate_limit: int = 50
    rerank_limit: int = 50
    max_per_doc: int = 0
    rag_dir: Path | None = None
    dataset_dir: Path | None = None
    embedder: str = "fastembed"
    embedding_model: str | None = None
    embedding_dim: int = 384

    def __post_init__(self) -> None:
        _validate_retrieval_arm(self)
        _validate_choices(self, embedder=EMBEDDERS)
        _validate_int("candidate_limit", self.candidate_limit, self.top_k)
        _validate_int("rerank_limit", self.rerank_limit, 1)
        _validate_int("max_per_doc", self.max_per_doc, 0)
        _validate_int("embedding_dim", self.embedding_dim, 1)
        _validate_strings(self, "embedding_model")


@dataclass
class AnswerArmConfig:
    name: str
    mode: str = "rag"
    retrieval_mode: str = "hybrid"
    reranker: str = "none"
    rerank_model: str | None = None
    top_k: int = 5
    prompt_style: str = "qwen"
    clean: bool = True
    backend: str = "openai"
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    model_path: Path | None = None
    rag_dir: Path | None = None
    dataset_dir: Path | None = None
    predictions_file: Path | None = None

    def __post_init__(self) -> None:
        _validate_retrieval_arm(self)
        _validate_choices(self, mode=ANSWER_MODES, prompt_style=PROMPT_STYLES, backend=BACKENDS)
        if type(self.clean) is not bool:
            raise ConfigError("clean must be a boolean")
        _validate_paths(self, "model_path", "predictions_file")
        _validate_strings(self, "base_url", "model", "api_key")


@dataclass
class EvalConfig:
    questions_path: Path
    split: str | None = None
    output_dir: Path = Path("eval-runs/latest")
    baseline_arm: str | None = None
    bootstrap_reps: int = 2000
    seed: int = 0
    retrieval_arms: list[RetrievalArmConfig] = field(default_factory=list)
    answer_arms: list[AnswerArmConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_paths(self, "questions_path", "output_dir", required=("questions_path", "output_dir"))
        _validate_strings(self, "split")
        if self.baseline_arm is not None:
            validate_arm_name(self.baseline_arm)
        _validate_int("bootstrap_reps", self.bootstrap_reps, 1)
        if type(self.seed) is not int:
            raise ConfigError("seed must be an integer")
        for arms, arm_type in ((self.retrieval_arms, RetrievalArmConfig), (self.answer_arms, AnswerArmConfig)):
            if not isinstance(arms, list) or not all(isinstance(arm, arm_type) for arm in arms):
                raise ConfigError(f"Expected a list of {arm_type.__name__} objects")
            _validate_arm_names([arm.name for arm in arms])
