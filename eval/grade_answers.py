#!/usr/bin/env python3
"""Deterministic required-fact grader for Next Lab answer records.

The grader is deliberately narrow: a question row supplies one or more
``required_facts`` groups, and every group must match the answer on token
boundaries. Citations are scored separately from answer correctness, and an
answer is never rewritten by a citation check.

Outputs written to ``--out-dir``:

- ``scores.json``: summary plus one row per scored question.
- ``scores.md``: human-readable summary.
- ``errors.jsonl``: missing, malformed, timed-out, truncated, or errored rows.

Modes:

- default: score an answers JSONL file against a question file.
- ``--oracle``: score each gold answer. This is a self-check of the rubric.
- ``--nulls``: score empty, ``NOT FOUND``, a numeric salad, and partial
  multi-part answers. Used to prove the rubric rejects degenerate answers.

Citation support is not scored here. ``citation_support`` is always null with
``citation_support_status: "not_scored"`` because deciding whether a passage
semantically supports a sentence needs a judge or a human.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

GRADER_VERSION = "3.0"
STATUSES = {"ok", "truncated", "error", "timeout"}
CITATION_RE = re.compile(r"\[(S\d+)\]", re.IGNORECASE)
NUMBER_WORD_SMALL = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "dozen": 12,
}
NUMBER_WORD_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
NUMBER_WORD_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000}
REFUSAL_RE = re.compile(
    r"\b(?:"
    r"not found|"
    r"(?:the\s+)?(?:corpus|notes?|text|excerpts?|passages?|sources?|documents?)\s+"
    r"(?:did|does|do)\s+not\s+(?:explicitly\s+)?"
    r"(?:state|mention|provide|contain|establish|specify|say|answer|list)|"
    r"(?:did|does|do)\s+not\s+establish|"
    r"not enough information|"
    r"insufficient information|"
    r"cannot determine|"
    r"can t determine|"
    r"cannot be determined|"
    r"can t be determined|"
    r"unable to answer|"
    r"i don t know|"
    r"i do not know|"
    r"no information|"
    r"not provided|"
    r"not specified|"
    r"not mentioned|"
    r"does not contain|"
    r"does not say|"
    r"do not include this information|"
    r"could not find (?:this|it) in the (?:notes|sources|excerpts)|"
    r"(?:the )?answer is not in the sources|"
    r"not in the sources|"
    r"no answer"
    r")\b"
)
NEGATION_TOKENS = {"not", "no", "never", "neither", "nor", "cannot", "cant", "didnt", "doesnt", "dont", "without"}
NEGATION_WINDOW = 4


class GraderError(Exception):
    """Configuration or input error that makes a score meaningless."""


def load_jsonl(path: Path, parse_errors: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                if parse_errors is None:
                    raise GraderError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
                parse_errors.append(
                    {
                        "qid": None,
                        "status": "error",
                        "error_kind": "invalid_jsonl",
                        "message": f"{path}:{lineno}: {exc}",
                    }
                )
                continue
            if not isinstance(row, dict):
                if parse_errors is None:
                    raise GraderError(f"{path}:{lineno}: expected a JSON object")
                parse_errors.append(
                    {
                        "qid": None,
                        "status": "error",
                        "error_kind": "invalid_jsonl",
                        "message": f"{path}:{lineno}: expected a JSON object",
                    }
                )
                continue
            rows.append(row)
    return rows


def _number_run(tokens: list[str], start: int) -> tuple[int, int, bool]:
    """Parse a run of number words starting at ``start``.

    Returns (value, next index, consumed). Handles compounds such as
    ``twenty-one`` (tokenized as ``twenty one``) and
    ``one hundred and forty five``.
    """
    total = 0
    current = 0
    index = start
    consumed = False
    while index < len(tokens):
        token = tokens[index]
        if token == "and":
            following = tokens[index + 1] if index + 1 < len(tokens) else ""
            if consumed and (following in NUMBER_WORD_SMALL or following in NUMBER_WORD_TENS):
                index += 1
                continue
            break
        if token in NUMBER_WORD_SMALL:
            current += NUMBER_WORD_SMALL[token]
        elif token in NUMBER_WORD_TENS:
            current += NUMBER_WORD_TENS[token]
        elif token in NUMBER_WORD_SCALES:
            scale = NUMBER_WORD_SCALES[token]
            if scale == 100:
                current = max(1, current) * scale
            else:
                total += max(1, current) * scale
                current = 0
        else:
            break
        consumed = True
        index += 1
    return total + current, index, consumed


def normalize(text: str | None) -> str:
    """Lowercase, de-punctuate, expand safe number words, and collapse space.

    Citation labels are removed because they are scored separately. Number
    words become digits so ``four`` and ``4`` compare equal. Hyphens and
    dashes become spaces so ``five-year`` and ``five year`` compare equal.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.lower()
    text = CITATION_RE.sub(" ", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", " ").replace("\u2014", " ").replace("-", " ")
    text = text.replace("&", " and ")
    text = text.replace("$", " ")
    text = text.replace("%", " percent ")
    text = text.replace("+", " plus ")
    # 54,600 -> 54600; leave sentence commas alone.
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    raw_tokens = re.findall(r"[a-z0-9]+", text)
    tokens: list[str] = []
    index = 0
    while index < len(raw_tokens):
        token = raw_tokens[index]
        if token in NUMBER_WORD_SMALL or token in NUMBER_WORD_TENS:
            value, next_index, consumed = _number_run(raw_tokens, index)
            if consumed:
                tokens.append(str(value))
                index = next_index
                continue
        tokens.append(token)
        index += 1
    return " ".join(tokens)


def is_numeric_salad(normalized_answer: str) -> bool:
    """Reject a degenerate answer made only of several numbers.

    A bare correct number (``21``) is still accepted. A list of five or more
    number tokens with no words is not an answer. A salad can evade this by
    adding a word; that residual risk is documented in the report.
    """
    tokens = normalized_answer.split()
    return len(tokens) >= 5 and all(token.isdigit() for token in tokens)


def refusal_reason(answer: str | None) -> str | None:
    """Return the refusal phrase when the answer is a short textual refusal.

    A refusal that also states a numeric guess is not a refusal. Digits and
    currency words in the original text are the guard; a spelled-out number in
    an explanatory clause (``two column labels``) is allowed.
    """
    if not answer:
        return None
    original = CITATION_RE.sub(" ", str(answer))
    if re.search(r"[0-9]", original):
        return None
    if re.search(r"[$\u20ac\u00a3]|\b(?:dollars?|usd|eur)\b", original, re.IGNORECASE):
        return None
    normalized = normalize(answer)
    if not normalized:
        return None
    match = REFUSAL_RE.search(normalized)
    if match is None:
        return None
    if len(normalized.split()) > 40:
        return None
    # A factual claim followed by a hedge is not a refusal. Require the
    # refusal phrase to begin the answer, after at most a short lead-in. A
    # completeness caveat is allowed before the refusal, because truncated
    # captures are a legitimate reason to abstain.
    prefix = normalized[: match.start()]
    truncation_prefix = re.match(
        r"^(?:the\s+)?(?:capture|source|document|excerpt|text|note|passage|extraction|table)\b"
        r".{0,100}\b(?:truncated|incomplete|lost|loses|cut off|partial|garbled|alignment)\b",
        prefix,
    )
    if len(prefix.split()) > 4 and not truncation_prefix:
        return None
    return match.group(0)


def fact_is_negated(normalized_answer: str, start: int) -> bool:
    """Return True when a matched fact is inside a short negation window."""
    prefix = normalized_answer[:start].split()
    return any(token in NEGATION_TOKENS for token in prefix[-NEGATION_WINDOW:])


def alias_match(normalized_answer: str, alias: str) -> bool:
    """Match a normalized alias on token boundaries, never as a raw substring."""
    candidate = normalize(alias)
    if not candidate:
        return False
    return (
        re.search(
            rf"(?<![a-z0-9]){re.escape(candidate)}(?![a-z0-9])",
            normalized_answer,
        )
        is not None
    )


def match_required_facts(answer: str, groups: list[dict[str, Any]]) -> tuple[bool, list[dict[str, Any]]]:
    normalized = normalize(answer)
    details: list[dict[str, Any]] = []
    for group in groups:
        forbidden = [
            alias
            for alias in group.get("forbidden_any_of", [])
            if alias_match(normalized, alias)
        ]
        matched_alias = None
        if not forbidden:
            for alias in group.get("any_of", []):
                candidate = normalize(alias)
                if not candidate:
                    continue
                match = re.search(
                    rf"(?<![a-z0-9]){re.escape(candidate)}(?![a-z0-9])",
                    normalized,
                )
                if match and not fact_is_negated(normalized, match.start()):
                    matched_alias = alias
                    break
        detail = {
            "fact": group.get("fact", ""),
            "matched": matched_alias is not None,
            "matched_alias": matched_alias,
        }
        if forbidden:
            detail["forbidden"] = forbidden
        details.append(detail)
    return all(detail["matched"] for detail in details), details


def validate_questions(questions: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for question in questions:
        qid = question.get("qid")
        if not qid:
            raise GraderError("question row is missing qid")
        if qid in seen:
            raise GraderError(f"duplicate question qid: {qid}")
        seen.add(qid)
        groups = question.get("required_facts")
        if bool(question.get("answerable")):
            if not isinstance(groups, list) or not groups:
                raise GraderError(f"{qid}: answerable row needs a non-empty required_facts list")
            for index, group in enumerate(groups):
                if not isinstance(group, dict):
                    raise GraderError(f"{qid}: required_facts[{index}] is not an object")
                if not group.get("fact") or not isinstance(group.get("fact"), str):
                    raise GraderError(f"{qid}: required_facts[{index}] needs a fact label")
                aliases = group.get("any_of")
                if not isinstance(aliases, list) or not aliases:
                    raise GraderError(f"{qid}: required_facts[{index}] needs any_of")
                for alias in aliases:
                    if not isinstance(alias, str) or not alias.strip():
                        raise GraderError(f"{qid}: required_facts[{index}] has an empty alias")
                    if not normalize(alias):
                        raise GraderError(f"{qid}: required_facts[{index}] alias normalizes to empty")
                forbidden = group.get("forbidden_any_of", [])
                if not isinstance(forbidden, list):
                    raise GraderError(f"{qid}: required_facts[{index}].forbidden_any_of must be a list")
                for alias in forbidden:
                    if not isinstance(alias, str) or not alias.strip() or not normalize(alias):
                        raise GraderError(
                            f"{qid}: required_facts[{index}] has an empty forbidden alias"
                        )
        elif groups not in (None, []):
            raise GraderError(f"{qid}: unanswerable row must have an empty required_facts list")


def pick_answer(row: dict[str, Any]) -> tuple[str, str | None]:
    """Pick the answer the pipeline actually showed the user.

    New records write that answer to ``answer``. Legacy records may have it in
    ``final_answer``. A citation-check rewrite is the one deliberate exception:
    the pipeline hid a substantive answer for a formatting reason, so the
    pre-rewrite ``cleaned_answer`` is scored and ``answer_source`` records that
    choice. Target-only and model refusals are visible answers and must not be
    bypassed. Visible-answer accuracy for citation-check rows is therefore a
    separate question and is not claimed here.
    """
    refusal_check = str(row.get("refusal_check") or "")
    if refusal_check == "citation_check":
        keys = ("cleaned_answer", "answer", "final_answer", "raw_answer")
    else:
        keys = ("answer", "final_answer", "cleaned_answer", "raw_answer")
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value, key
    return "", None


def citation_fields(
    answer: str,
    sources: Iterable[dict[str, Any]] | None,
    gold_chunk_ids: Iterable[str] | None,
) -> dict[str, Any]:
    """Score citation validity and gold overlap. Semantic support is not scored."""
    sources = list(sources or [])
    labels = [match.group(1).upper() for match in CITATION_RE.finditer(answer or "")]
    result: dict[str, Any] = {
        "citation_labels": labels,
        "citation_valid": None,
        "citation_gold_overlap": None,
        "citation_gold_all": None,
        "citation_support": None,
        "citation_support_status": "not_scored",
    }
    if not sources:
        return result
    known_labels = {str(source.get("id", "")).upper() for source in sources}
    chunk_by_label = {
        str(source.get("id", "")).upper(): source.get("chunk_id") for source in sources
    }
    result["citation_valid"] = bool(labels) and all(label in known_labels for label in labels)
    gold = {str(chunk_id) for chunk_id in (gold_chunk_ids or [])}
    cited_chunks = {
        chunk_by_label[label]
        for label in labels
        if label in chunk_by_label and chunk_by_label[label] is not None
    }
    result["citation_gold_overlap"] = bool(cited_chunks & gold)
    result["citation_gold_all"] = bool(gold) and gold.issubset(cited_chunks)
    return result


def oracle_answer(question: dict[str, Any]) -> dict[str, Any]:
    return {
        "qid": question["qid"],
        "status": "ok",
        "answer": question.get("answer", ""),
        "cleaned_answer": question.get("answer", ""),
        "sources": [],
    }


def score_question(
    question: dict[str, Any],
    row: dict[str, Any] | None,
    *,
    oracle: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Score one question. Return (scored row or None, errors)."""
    qid = str(question["qid"])
    answerable = bool(question.get("answerable"))
    groups = question.get("required_facts") or []

    if row is None:
        return None, [
            {
                "qid": qid,
                "status": "error",
                "error_kind": "missing_row",
                "message": "no answer row for this question",
            }
        ]

    status = row.get("status", "ok")
    status = "ok" if status is None else str(status)
    if status not in STATUSES:
        return None, [
            {
                "qid": qid,
                "status": "error",
                "error_kind": "invalid_status",
                "message": f"unknown status: {status!r}",
            }
        ]
    if status != "ok":
        return None, [
            {
                "qid": qid,
                "status": status,
                "error_kind": "attempt_failed",
                "message": str(row.get("error") or row.get("message") or f"answer status is {status}"),
            }
        ]

    answer, answer_source = pick_answer(row)
    if not answer.strip():
        return None, [
            {
                "qid": qid,
                "status": "error",
                "error_kind": "empty_answer",
                "message": "answer row has no non-empty answer text",
            }
        ]

    normalized = normalize(answer)
    text_refusal = refusal_reason(answer)
    fact_ok = True
    fact_details: list[dict[str, Any]] = []
    salad = False
    refusal = None
    reason = None
    if answerable:
        fact_ok, fact_details = match_required_facts(answer, groups)
        salad = is_numeric_salad(normalized)
        correct = fact_ok and not salad
        if salad:
            reason = "numeric_salad"
        elif not fact_ok:
            reason = "missing_required_facts"
    else:
        refusal = text_refusal
        correct = refusal is not None
        reason = "refused" if correct else "did_not_refuse"

    citation = citation_fields(
        answer,
        row.get("sources"),
        question.get("gold_chunk_ids"),
    )
    if text_refusal is not None:
        # A refusal makes no factual claim, so citation validity is not
        # applicable rather than a citation failure.
        citation["citation_valid"] = None
        citation["citation_gold_overlap"] = None
        citation["citation_gold_all"] = None
    scored = {
        "qid": qid,
        "question_type": question.get("question_type"),
        "answerable": answerable,
        "status": status,
        "answer": answer,
        "answer_source": "gold" if oracle else answer_source,
        "correct": bool(correct),
        "reason": reason,
        "required_facts": fact_details,
        "numeric_salad": salad,
        "refusal": refusal,
        "text_refusal": text_refusal,
        **citation,
    }
    return scored, []


def grade_rows(
    questions: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    *,
    oracle: bool = False,
    excluded_qids: set[str] | None = None,
    parse_errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Grade answers in memory. Missing and failed rows become errors."""
    excluded_qids = excluded_qids or set()
    validate_questions(questions)
    selected = [question for question in questions if str(question["qid"]) not in excluded_qids]
    answer_by_qid: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = list(parse_errors or [])
    for row in answers:
        qid = row.get("qid")
        if not qid:
            errors.append(
                {
                    "qid": None,
                    "status": "error",
                    "error_kind": "missing_qid",
                    "message": "answer row has no qid",
                }
            )
            continue
        qid = str(qid)
        if qid in answer_by_qid:
            errors.append(
                {
                    "qid": qid,
                    "status": "error",
                    "error_kind": "duplicate_row",
                    "message": "duplicate answer row; first row used",
                }
            )
            continue
        answer_by_qid[qid] = row

    selected_qids = {str(question["qid"]) for question in selected}
    for qid in answer_by_qid:
        if qid not in selected_qids and qid not in excluded_qids:
            errors.append(
                {
                    "qid": qid,
                    "status": "error",
                    "error_kind": "unexpected_qid",
                    "message": "answer row does not match a selected question",
                }
            )

    scored: list[dict[str, Any]] = []
    for question in selected:
        row = oracle_answer(question) if oracle else answer_by_qid.get(str(question["qid"]))
        result, row_errors = score_question(question, row, oracle=oracle)
        errors.extend(row_errors)
        if result is not None:
            scored.append(result)

    scored_by_qid = {row["qid"]: row for row in scored}
    answerable_questions = [question for question in selected if bool(question.get("answerable"))]
    unanswerable_questions = [question for question in selected if not bool(question.get("answerable"))]
    answerable_scored = [row for row in scored if row["answerable"]]
    unanswerable_scored = [row for row in scored if not row["answerable"]]
    multi_group = [
        question
        for question in answerable_questions
        if len(question.get("required_facts") or []) > 1
    ]
    multi_scored = [scored_by_qid[str(question["qid"])] for question in multi_group if str(question["qid"]) in scored_by_qid]

    citation_rows = [row for row in scored if row["citation_valid"] is not None]
    citation_gold_rows = [row for row in scored if row["citation_gold_overlap"] is not None]
    summary = {
        "n_questions": len(selected),
        "n_answerable": len(answerable_questions),
        "n_unanswerable": len(unanswerable_questions),
        "n_scored": len(scored),
        "n_answerable_scored": len(answerable_scored),
        "n_unanswerable_scored": len(unanswerable_scored),
        "n_missing_or_failed": len(selected) - len(scored),
        "answerable_correct": sum(row["correct"] for row in answerable_scored),
        "answerable_rate": (
            sum(row["correct"] for row in answerable_scored) / len(answerable_scored)
            if answerable_scored
            else 0.0
        ),
        "unanswerable_correct": sum(row["correct"] for row in unanswerable_scored),
        "unanswerable_rate": (
            sum(row["correct"] for row in unanswerable_scored) / len(unanswerable_scored)
            if unanswerable_scored
            else 0.0
        ),
        "overall_correct": sum(row["correct"] for row in scored),
        "overall_rate": (sum(row["correct"] for row in scored) / len(scored) if scored else 0.0),
        "overall_rate_scored_only": (
            sum(row["correct"] for row in scored) / len(scored) if scored else 0.0
        ),
        "answerable_rate_scored_only": (
            sum(row["correct"] for row in answerable_scored) / len(answerable_scored)
            if answerable_scored
            else 0.0
        ),
        "strict_answerable_rate": (
            sum(row["correct"] for row in answerable_scored) / len(answerable_questions)
            if answerable_questions
            else 0.0
        ),
        "strict_unanswerable_rate": (
            sum(row["correct"] for row in unanswerable_scored) / len(unanswerable_questions)
            if unanswerable_questions
            else 0.0
        ),
        "strict_overall_rate": (
            sum(row["correct"] for row in scored) / len(selected) if selected else 0.0
        ),
        "multi_group_n": len(multi_group),
        "multi_group_correct": sum(row["correct"] for row in multi_scored),
        "multi_group_rate": (
            sum(row["correct"] for row in multi_scored) / len(multi_scored)
            if multi_scored
            else 0.0
        ),
        "citation_valid_n": len(citation_rows),
        "citation_valid": sum(bool(row["citation_valid"]) for row in citation_rows),
        "citation_valid_rate": (
            sum(bool(row["citation_valid"]) for row in citation_rows) / len(citation_rows)
            if citation_rows
            else 0.0
        ),
        "citation_gold_overlap_n": len(citation_gold_rows),
        "citation_gold_overlap": sum(bool(row["citation_gold_overlap"]) for row in citation_gold_rows),
        "citation_support_scored": 0,
        "citation_support_status": "not_scored",
        "errors_total": len(errors),
        "errors_by_status": dict(Counter(error.get("status", "error") for error in errors)),
        "errors_by_kind": dict(Counter(error.get("error_kind", "error") for error in errors)),
    }
    return {
        "grader_version": GRADER_VERSION,
        "mode": "oracle" if oracle else "answers",
        "excluded_qids": sorted(excluded_qids),
        "summary": summary,
        "rows": scored,
        "errors": errors,
    }


def _md_table(summary: dict[str, Any], title: str) -> list[str]:
    return [
        f"# {title}",
        "",
        f"Grader version: {GRADER_VERSION}. Citation support is not scored; gold overlap is not semantic support.",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        f"| Questions selected | {summary['n_questions']} |",
        f"| Answerable / unanswerable | {summary['n_answerable']} / {summary['n_unanswerable']} |",
        f"| Scored | {summary['n_scored']} |",
        f"| Missing or failed (not scored) | {summary['n_missing_or_failed']} |",
        f"| Errors (total) | {summary['errors_total']} |",
        f"| Strict answerable (failures wrong) | {summary['strict_answerable_rate']:.1%} over {summary['n_answerable']} |",
        f"| Strict overall (failures wrong) | {summary['strict_overall_rate']:.1%} over {summary['n_questions']} |",
        f"| Answerable correct (scored only) | {summary['answerable_correct']} / {summary['n_answerable_scored']} ({summary['answerable_rate']:.1%}) |",
        f"| Unanswerable correct, real refusal (scored only) | {summary['unanswerable_correct']} / {summary['n_unanswerable_scored']} ({summary['unanswerable_rate']:.1%}) |",
        f"| Overall correct (scored only) | {summary['overall_correct']} / {summary['n_scored']} ({summary['overall_rate']:.1%}) |",
        f"| Multi-group correct | {summary['multi_group_correct']} / {summary['multi_group_n']} ({summary['multi_group_rate']:.1%}) |",
        f"| Citation valid | {summary['citation_valid']} / {summary['citation_valid_n']}"
        + (f" ({summary['citation_valid_rate']:.1%}) |" if summary["citation_valid_n"] else " (n/a) |"),
        f"| Citation gold overlap | {summary['citation_gold_overlap']} / {summary['citation_gold_overlap_n']}"
        + (" |" if summary["citation_gold_overlap_n"] else " (n/a) |"),
        f"| Citation support | not scored |",
        "",
        "Scored-only rates exclude missing or failed rows. Strict rates count them as wrong.",
        "",
    ]


def write_results(result: dict[str, Any], out_dir: Path, title: str = "Next Lab required-fact grade") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = _md_table(result["summary"], title)
    if result.get("inputs"):
        lines.extend(
            [
                "## Inputs",
                "",
                f"- Questions: `{result['inputs'].get('questions')}`",
                f"- Answers: `{result['inputs'].get('answers') or '(none)'}`",
                f"- Split filter: `{result['inputs'].get('split') or '(none)'}`",
                f"- Excluded qids: `{', '.join(result['excluded_qids']) or '(none)'}`",
                "",
            ]
        )
    errors_by_kind = result["summary"].get("errors_by_kind") or {}
    if errors_by_kind:
        lines.extend(["## Errors", ""])
        for kind, count in sorted(errors_by_kind.items()):
            lines.append(f"- `{kind}`: {count}")
        lines.append("")
    (out_dir / "scores.md").write_text("\n".join(lines), encoding="utf-8")
    with (out_dir / "errors.jsonl").open("w", encoding="utf-8") as sink:
        for error in result["errors"]:
            sink.write(json.dumps(error, ensure_ascii=False) + "\n")


NULL_SALAD = (
    "2019 2020 2021 2022 2023 2024 2025 2 4 5 7 10 12 21 35 50 60 90 100 138 500 600 2000 54600"
)
NULL_TITLE = "Next Lab required-fact grader null suite"


def run_null_suite(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Score four degenerate answer sets and return a compact report."""
    suites: list[dict[str, Any]] = []

    def add(name: str, answers: list[dict[str, Any]], expectation: str) -> None:
        result = grade_rows(questions, answers)
        summary = result["summary"]
        suites.append(
            {
                "name": name,
                "expectation": expectation,
                "summary": summary,
                "passed_qids": [
                    row["qid"] for row in result["rows"] if row["correct"]
                ],
            }
        )

    add(
        "empty",
        [{"qid": question["qid"], "status": "ok", "answer": "", "sources": []} for question in questions],
        "no answerable or unanswerable item should pass",
    )
    add(
        "not_found",
        [
            {"qid": question["qid"], "status": "ok", "answer": "NOT FOUND", "sources": []}
            for question in questions
        ],
        "no answerable item should pass; every unanswerable item should pass",
    )
    add(
        "numeric_salad",
        [
            {"qid": question["qid"], "status": "ok", "answer": NULL_SALAD, "sources": []}
            for question in questions
        ],
        "no answerable or unanswerable item should pass",
    )

    partial_answers = []
    multi_qids = []
    for question in questions:
        groups = question.get("required_facts") or []
        if len(groups) > 1:
            multi_qids.append(question["qid"])
            partial_answers.append(
                {
                    "qid": question["qid"],
                    "status": "ok",
                    "answer": groups[0]["any_of"][0],
                    "sources": [],
                }
            )
        else:
            partial_answers.append(
                {"qid": question["qid"], "status": "ok", "answer": "NOT FOUND", "sources": []}
            )
    add(
        "partial_multi_part",
        partial_answers,
        f"no multi-group item should pass ({len(multi_qids)} items)",
    )

    return {
        "grader_version": GRADER_VERSION,
        "mode": "nulls",
        "excluded_qids": [],
        "summary": {
            "n_questions": len(questions),
            "n_answerable": sum(1 for question in questions if question.get("answerable")),
            "n_unanswerable": sum(1 for question in questions if not question.get("answerable")),
            "n_multi_group": len(multi_qids),
            "citation_support_status": "not_scored",
        },
        "null_suites": suites,
        "errors": [],
    }


def write_null_results(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"# {NULL_TITLE}",
        "",
        f"Questions: {result['summary']['n_questions']} "
        f"({result['summary']['n_answerable']} answerable, "
        f"{result['summary']['n_unanswerable']} unanswerable).",
        "",
        "| Null answer | Expectation | Answerable passed | Unanswerable passed | Multi-group passed | Errors |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for suite in result["null_suites"]:
        summary = suite["summary"]
        lines.append(
            f"| {suite['name']} | {suite['expectation']} | "
            f"{summary['answerable_correct']} / {summary['n_answerable_scored']} | "
            f"{summary['unanswerable_correct']} / {summary['n_unanswerable_scored']} | "
            f"{summary['multi_group_correct']} / {summary['multi_group_n']} | "
            f"{summary['errors_total']} |"
        )
    lines.extend(
        [
            "",
            "`passed_qids` in `scores.json` lists every item a suite passed. Empty, numeric_salad, "
            "and partial_multi_part should pass no answerable item; partial_multi_part should "
            "also pass no multi-group item. `not_found` should pass every unanswerable item "
            "and no answerable item.",
            "",
        ]
    )
    (out_dir / "scores.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "errors.jsonl").write_text("", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="eval/questions.v3.jsonl", help="question JSONL file")
    parser.add_argument("--answers", help="answers JSONL file")
    parser.add_argument("--out-dir", default="grade-v3", help="directory for scores.json, scores.md, errors.jsonl")
    parser.add_argument("--split", help="only score this split")
    parser.add_argument("--exclude-qids", default="", help="comma-separated qids to skip")
    parser.add_argument("--oracle", action="store_true", help="score the gold answers")
    parser.add_argument("--nulls", action="store_true", help="run degenerate-answer suites")
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="return 0 even when answer rows are missing or failed",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.oracle and args.nulls:
        parser.error("--oracle and --nulls are mutually exclusive")
    if not args.oracle and not args.nulls and not args.answers:
        parser.error("--answers is required unless --oracle or --nulls is used")

    excluded = {qid.strip() for qid in args.exclude_qids.split(",") if qid.strip()}
    question_errors: list[dict[str, Any]] = []
    questions = load_jsonl(Path(args.questions))
    if args.split:
        questions = [question for question in questions if question.get("split") == args.split]

    out_dir = Path(args.out_dir)
    if args.nulls:
        result = run_null_suite(questions)
        result["inputs"] = {
            "questions": args.questions,
            "answers": None,
            "split": args.split,
        }
        write_null_results(result, out_dir)
        print(json.dumps(result["summary"], indent=2))
        return 0

    if args.oracle:
        result = grade_rows(questions, [], oracle=True, excluded_qids=excluded)
    else:
        parse_errors: list[dict[str, Any]] = []
        answers = load_jsonl(Path(args.answers), parse_errors=parse_errors)
        result = grade_rows(
            questions,
            answers,
            excluded_qids=excluded,
            parse_errors=parse_errors,
        )
    result["inputs"] = {
        "questions": args.questions,
        "answers": args.answers,
        "split": args.split,
    }
    title = "Next Lab required-fact grade (oracle)" if args.oracle else "Next Lab required-fact grade"
    write_results(result, out_dir, title)
    if not args.quiet:
        print(json.dumps(result["summary"], indent=2))
        if result["errors"]:
            print(f"{len(result['errors'])} errors written to {out_dir / 'errors.jsonl'}", file=sys.stderr)

    if args.oracle:
        summary = result["summary"]
        ok = (
            summary["answerable_correct"] == summary["n_answerable_scored"]
            and summary["unanswerable_correct"] == summary["n_unanswerable_scored"]
            and summary["n_missing_or_failed"] == 0
        )
        return 0 if ok else 1
    if result["errors"] and not args.allow_errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
