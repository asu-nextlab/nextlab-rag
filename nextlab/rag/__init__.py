"""Build indexes and query them with swappable RAG components."""

from importlib import import_module

__all__ = ["RagConfig", "RagPipeline"]


def __getattr__(name: str):
    if name == "RagConfig":
        return import_module(".interfaces", __name__).RagConfig
    if name == "RagPipeline":
        return import_module(".pipeline", __name__).RagPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
