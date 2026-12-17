"""Small, persistent Qdrant RAG prototype for the active Next Lab export."""

from .answering import ABSTENTION_TEXT, ask, validate_citations
from .chat import (
    ChatResponse,
    ChatTurn,
    LocalHFChatBackend,
    NextLabAssistant,
    OpenAIChatBackend,
    RouteDecision,
    build_backend,
    decide_route,
)
from .indexing import EMBEDDING_MODEL, index_corpus, search_corpus, split_passages, update_index

__all__ = [
    "ABSTENTION_TEXT",
    "ChatResponse",
    "ChatTurn",
    "EMBEDDING_MODEL",
    "LocalHFChatBackend",
    "NextLabAssistant",
    "OpenAIChatBackend",
    "RouteDecision",
    "ask",
    "build_backend",
    "decide_route",
    "index_corpus",
    "search_corpus",
    "split_passages",
    "update_index",
    "validate_citations",
]
