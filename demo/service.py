"""Application service for the Next Lab web demo."""

from __future__ import annotations

import queue
import random
import sys
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

from nextlab.config import read_jsonl
from nextlab.rag.interfaces import RETRIEVAL_MODES
from nextlab.rag.pipeline import RagPipeline
from nextlab_rag.chat import (
    DEFAULT_RERANK_MODEL,
    VALID_MODES,
    VALID_RAG_STYLES,
    ChatResponse,
    NextLabAssistant,
)

REPO = Path(__file__).resolve().parents[1]

MODE_OPTIONS: list[dict[str, str]] = [
    {"value": "auto", "label": "Auto"},
    {"value": "rag", "label": "Next Lab RAG"},
    {"value": "chat", "label": "General chat"},
]

RAG_STYLE_OPTIONS: list[dict[str, str]] = [
    {"value": "natural", "label": "Conversational"},
    {"value": "terse", "label": "Terse"},
]

RETRIEVAL_MODE_OPTIONS: list[dict[str, str]] = [
    {"value": "hybrid", "label": "Hybrid"},
    {"value": "dense", "label": "Dense"},
    {"value": "bm25", "label": "BM25"},
]

CURATED_SUGGESTIONS: list[dict[str, str]] = [
    {"question": "What is Next Lab at ASU and who leads it?", "category": "Next Lab"},
    {"question": "How can students get involved in Next Lab?", "category": "Next Lab"},
    {"question": "What hourly wage do Zoom Fellows receive?", "category": "Next Lab"},
    {"question": "Write a 3-line bash loop to list .jsonl files", "category": "General"},
]

BANK_PATHS: dict[str, tuple[str, str]] = {
    "Dev questions (v3)": ("eval/questions.v3.jsonl", "dev"),
    "Fresh evaluation (v3)": ("eval/fresh.v3.jsonl", "fresh"),
}

_STREAM_QUEUE_SIZE = 256
_QUEUE_PUT_TIMEOUT = 1.0
_QUEUE_STALL_LIMIT = 5.0
_END_OF_STREAM = object()


def load_question_banks(root: Path = REPO) -> dict[str, list[str]]:
    """Load local evaluation question banks when present on disk."""
    banks: dict[str, list[str]] = {}
    for name, (rel_path, split) in BANK_PATHS.items():
        try:
            rows = read_jsonl(root / rel_path)
        except (OSError, ValueError):
            continue
        questions = [
            row["question"].strip()
            for row in rows
            if row.get("split") == split
            and isinstance(row.get("question"), str)
            and row["question"].strip()
        ]
        if questions:
            banks[name] = questions
    return banks


def sample_eval_questions(
    banks: dict[str, list[str]],
    *,
    count: int = 4,
    rng: random.Random | None = None,
) -> list[dict[str, str]]:
    """Return a compact, balanced sample of evaluation questions."""
    if not banks or count <= 0:
        return []
    picker = rng if rng is not None else random.Random()
    pool: list[dict[str, str]] = []
    for bank_name, questions in banks.items():
        short_label = "Fresh eval" if "fresh" in bank_name.casefold() else "Dev eval"
        for question in questions:
            pool.append({"question": question, "category": short_label})
    if len(pool) <= count:
        picker.shuffle(pool)
        return pool
    return picker.sample(pool, count)


def _safe_web_url(url: str) -> str | None:
    candidate = str(url or "").strip()
    if not candidate:
        return None
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return candidate
    return None


def serialize_source(source: dict[str, Any], cited_ids: set[str]) -> dict[str, Any]:
    source_id = str(source.get("id") or "")
    title = str(source.get("title") or "Untitled source").strip() or "Untitled source"
    score = source.get("rerank_score")
    if score is None:
        score = source.get("score")
    numeric_score: float | None
    try:
        numeric_score = round(float(score), 3) if score is not None else None
    except (TypeError, ValueError):
        numeric_score = None
    snippet = " ".join(str(source.get("passage_text") or "").split())[:320]
    return {
        "id": source_id,
        "title": title,
        "url": _safe_web_url(str(source.get("canonical_url") or "")),
        "score": numeric_score,
        "snippet": snippet,
        "cited": source_id in cited_ids,
    }


def serialize_response(response: ChatResponse, mode: str) -> dict[str, Any]:
    cited_ids = [str(item) for item in response.cited_ids]
    cited_set = set(cited_ids)
    sources = [serialize_source(source, cited_set) for source in response.sources]
    return {
        "text": response.text,
        "route": response.route,
        "mode": mode,
        "abstained": bool(response.abstained),
        "cited_ids": cited_ids,
        "sources": sources,
        "elapsed_seconds": round(float(response.elapsed_seconds), 2),
        "backend_name": str(response.backend_name),
    }


class DemoService:
    """Thread-safe conversation and suggestion service backed by RagPipeline."""

    def __init__(
        self,
        pipeline: RagPipeline,
        *,
        backend_label: str,
        model_label: str,
        title: str = "Next Lab Assistant",
        retrieval_mode: str = "hybrid",
        rerank: bool = False,
        question_bank_root: Path = REPO,
        max_sessions: int = 64,
    ) -> None:
        self.pipeline = pipeline
        self.backend_label = backend_label
        self.model_label = model_label
        self.title = title
        self.default_retrieval_mode = retrieval_mode
        self.default_rerank = bool(rerank)
        self.question_banks = load_question_banks(question_bank_root)
        self._max_sessions = max(1, int(max_sessions))
        self._sessions: OrderedDict[str, NextLabAssistant] = OrderedDict()
        self._active_sessions: dict[str, int] = {}
        self._sessions_lock = threading.Lock()
        self._generation_lock = threading.Lock()

    def public_config(self) -> dict[str, Any]:
        eval_total = sum(len(items) for items in self.question_banks.values())
        return {
            "title": self.title,
            "model": self.model_label,
            "backend": self.backend_label,
            "rag_dir": str(self.pipeline.rag_dir),
            "rerank_model": DEFAULT_RERANK_MODEL,
            "defaults": {
                "mode": "auto",
                "rag_style": "natural",
                "retrieval_mode": self.default_retrieval_mode,
                "rerank": self.default_rerank,
            },
            "options": {
                "modes": MODE_OPTIONS,
                "rag_styles": RAG_STYLE_OPTIONS,
                "retrieval_modes": RETRIEVAL_MODE_OPTIONS,
            },
            "suggestions": list(CURATED_SUGGESTIONS),
            "eval_questions": sample_eval_questions(self.question_banks, count=4),
            "eval_total": eval_total,
        }

    def get_suggestions(self, *, kind: str = "eval", count: int = 4) -> list[dict[str, str]]:
        bounded = max(1, min(int(count), 8))
        if kind == "curated":
            return list(CURATED_SUGGESTIONS[:bounded])
        if kind == "eval":
            return sample_eval_questions(self.question_banks, count=bounded)
        raise ValueError("kind must be 'curated' or 'eval'")

    def _evict_idle_sessions_locked(self) -> None:
        if len(self._sessions) <= self._max_sessions:
            return
        idle_keys = [
            key for key in self._sessions
            if self._active_sessions.get(key, 0) == 0
        ]
        for key in idle_keys:
            if len(self._sessions) <= self._max_sessions:
                break
            self._sessions.pop(key, None)

    def _acquire_session(
        self,
        session_id: str | None,
        *,
        mode: str,
        rag_style: str,
        rerank: bool,
    ) -> tuple[str, NextLabAssistant]:
        sid = (session_id or "").strip()
        if not sid or len(sid) > 128:
            sid = uuid.uuid4().hex
        with self._sessions_lock:
            assistant = self._sessions.get(sid)
            if assistant is None:
                assistant = self.pipeline.create_assistant(
                    mode=mode,
                    rag_style=rag_style,
                    rerank=rerank,
                )
                self._sessions[sid] = assistant
            else:
                self._sessions.move_to_end(sid)
            self._active_sessions[sid] = self._active_sessions.get(sid, 0) + 1
            self._evict_idle_sessions_locked()
            return sid, assistant

    def _release_session(self, session_id: str) -> None:
        with self._sessions_lock:
            remaining = self._active_sessions.get(session_id, 0) - 1
            if remaining <= 0:
                self._active_sessions.pop(session_id, None)
            else:
                self._active_sessions[session_id] = remaining
            self._evict_idle_sessions_locked()

    def get_session(self, session_id: str) -> NextLabAssistant | None:
        with self._sessions_lock:
            return self._sessions.get(session_id)

    def reset_session(self, session_id: str | None) -> dict[str, Any]:
        sid = (session_id or "").strip()
        removed = False
        if sid:
            with self._sessions_lock:
                removed = self._sessions.pop(sid, None) is not None
        return {"reset": True, "cleared_existing": removed}

    @staticmethod
    def _enqueue(
        out_queue: queue.Queue[Any],
        item: Any,
        cancel_event: threading.Event,
    ) -> bool:
        waited = 0.0
        while not cancel_event.is_set():
            try:
                out_queue.put(item, timeout=_QUEUE_PUT_TIMEOUT)
                return True
            except queue.Full:
                waited += _QUEUE_PUT_TIMEOUT
                if waited >= _QUEUE_STALL_LIMIT:
                    cancel_event.set()
                    return False
        return False

    @staticmethod
    def _drain_queue(out_queue: queue.Queue[Any]) -> None:
        while True:
            try:
                out_queue.get_nowait()
            except queue.Empty:
                return

    def stream_turn(
        self,
        session_id: str | None,
        message: str,
        *,
        mode: str = "auto",
        rag_style: str = "natural",
        retrieval_mode: str | None = None,
        rerank: bool | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        text = (message or "").strip()
        if not text:
            raise ValueError("Message must not be empty.")
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {', '.join(VALID_MODES)}")
        if rag_style not in VALID_RAG_STYLES:
            raise ValueError(f"rag_style must be one of {', '.join(VALID_RAG_STYLES)}")
        active_retrieval = self.default_retrieval_mode if retrieval_mode is None else retrieval_mode
        if active_retrieval not in RETRIEVAL_MODES:
            raise ValueError(f"retrieval_mode must be one of {', '.join(RETRIEVAL_MODES)}")
        use_rerank = self.default_rerank if rerank is None else bool(rerank)

        sid, assistant = self._acquire_session(
            session_id,
            mode=mode,
            rag_style=rag_style,
            rerank=use_rerank,
        )
        out_queue: queue.Queue[Any] = queue.Queue(maxsize=_STREAM_QUEUE_SIZE)
        cancel_event = threading.Event()

        def produce() -> None:
            try:
                with self._generation_lock:
                    if cancel_event.is_set():
                        return
                    assistant.retrieval_mode = active_retrieval
                    response: ChatResponse | None = None
                    streamed_parts: list[str] = []
                    assistant_stream = assistant.stream_turn(
                        text,
                        mode=mode,
                        rag_style=rag_style,
                        rerank=use_rerank,
                    )
                    try:
                        for delta, candidate in assistant_stream:
                            if cancel_event.is_set():
                                break
                            if delta:
                                streamed_parts.append(delta)
                                if not self._enqueue(out_queue, ("delta", {"text": delta}), cancel_event):
                                    break
                            if candidate is not None:
                                response = candidate
                    except Exception as exc:
                        print(f"Demo turn failed: {exc}", file=sys.stderr, flush=True)
                        self._enqueue(
                            out_queue,
                            (
                                "error",
                                {"message": "The assistant could not answer. Check the demo log for details."},
                            ),
                            cancel_event,
                        )
                        return
                    finally:
                        close_stream = getattr(assistant_stream, "close", None)
                        if callable(close_stream):
                            try:
                                close_stream()
                            except Exception:
                                pass

                if cancel_event.is_set():
                    return

                if response is not None:
                    payload = serialize_response(response, mode)
                    payload["session_id"] = sid
                    self._enqueue(out_queue, ("done", payload), cancel_event)
                    return

                self._enqueue(
                    out_queue,
                    (
                        "done",
                        {
                            "session_id": sid,
                            "text": "".join(streamed_parts) or "I could not produce an answer for that turn.",
                            "route": "chat",
                            "mode": mode,
                            "abstained": False,
                            "cited_ids": [],
                            "sources": [],
                            "elapsed_seconds": 0.0,
                            "backend_name": self.backend_label,
                        },
                    ),
                    cancel_event,
                )
            finally:
                self._release_session(sid)
                try:
                    out_queue.put_nowait(_END_OF_STREAM)
                except queue.Full:
                    pass

        worker = threading.Thread(target=produce, daemon=True)
        worker.start()

        try:
            yield "start", {"session_id": sid}
            while True:
                item = out_queue.get()
                if item is _END_OF_STREAM:
                    break
                yield item
        finally:
            cancel_event.set()
            self._drain_queue(out_queue)
