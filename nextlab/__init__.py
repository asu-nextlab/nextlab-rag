"""Next Lab data, retrieval, training, and evaluation pipelines."""

from importlib import import_module

from .config import ConfigError

__version__ = "0.2.0"
__all__ = ["__version__", "ConfigError", "DataPipeline", "RagPipeline", "TrainingPipeline", "EvaluationPipeline"]

_PIPELINES = {
    "DataPipeline": ".data.pipeline",
    "RagPipeline": ".rag.pipeline",
    "TrainingPipeline": ".training.pipeline",
    "EvaluationPipeline": ".evaluation.pipeline",
}


def __getattr__(name: str):
    if name not in _PIPELINES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_PIPELINES[name], __name__), name)
