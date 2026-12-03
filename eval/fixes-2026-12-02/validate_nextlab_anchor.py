#!/usr/bin/env python3
"""Check that every answerable question visibly names its Next Lab connection.

A row passes when its question text contains one of:

- the literal ``Next Lab`` (``NextLab`` is accepted too), or
- the named project, person, or unit from its own ``nextlab_link``.

``partner:`` links are stricter. A partner question must name Next Lab or a
named Next Lab project or person; naming only the partner is not enough.

Unanswerable rows are skipped because they have no gold evidence to anchor.
Rows that are not answerable but keep a gold chunk (``incomplete_capture``) are
also skipped, matching the other validators' use of the ``answerable`` flag.

Usage:
    python3 eval/fixes-2026-12-02/validate_nextlab_anchor.py

Exit codes:
    0  every answerable row has a visible anchor
    1  one or more rows fail, or an input file is malformed
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = [
    ROOT / "eval/questions.v3.jsonl",
    ROOT / "eval/fresh.v3.jsonl",
    ROOT / "eval/holdout.v4.jsonl",
]
LINK_RE = re.compile(r"^(project|person|unit|partner):(.+)$")
NEXT_LAB_RE = re.compile(r"\bnext\s*lab\b", re.IGNORECASE)


def normalize(text: str) -> str:
    """Casefold, unify ampersands, and reduce punctuation to single spaces."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def load(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def contains_name(text: str, name: str) -> bool:
    """Match a normalized name on token boundaries, not inside a longer token."""
    if not name:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", text) is not None


def named_project_or_person(rows: list[dict]) -> list[str]:
    """Names a partner question may use instead of the literal Next Lab."""
    names: set[str] = set()
    for row in rows:
        link = row.get("nextlab_link") or ""
        match = LINK_RE.match(link)
        if not match:
            continue
        kind, name = match.groups()
        if kind in {"project", "person"}:
            normalized = normalize(name)
            if normalized:
                names.add(normalized)
    return sorted(names, key=lambda value: (-len(value), value))


def anchor_for(row: dict, partner_entities: list[str]) -> tuple[bool, str]:
    question = row.get("question") or ""
    if NEXT_LAB_RE.search(question):
        return True, "literal Next Lab"

    link = row.get("nextlab_link") or ""
    match = LINK_RE.match(link)
    if not match:
        return False, f"missing or malformed nextlab_link {link!r}"
    kind, name = match.groups()
    normalized_question = normalize(question)

    if kind == "partner":
        for entity in partner_entities:
            if contains_name(normalized_question, entity):
                return True, f"named Next Lab project or person {entity!r}"
        return False, f"partner link needs Next Lab or a named project/person, saw {link!r}"

    normalized_name = normalize(name)
    if contains_name(normalized_question, normalized_name):
        return True, f"named {kind} {name!r}"
    return False, f"question does not name {kind} {name!r}"


def main() -> int:
    all_rows: list[dict] = []
    failures: list[str] = []
    checked = 0
    skipped_unanswerable = 0

    try:
        for path in FILES:
            rows = load(path)
            all_rows.extend(rows)
    except ValueError as exc:
        print(f"FAIL: {exc}")
        return 1

    partner_entities = named_project_or_person(all_rows)

    for path in FILES:
        rows = load(path)
        answerable = [row for row in rows if row.get("answerable", False)]
        checked += len(answerable)
        skipped_unanswerable += len(rows) - len(answerable)
        for row in rows:
            if not row.get("answerable", False):
                continue
            passed, reason = anchor_for(row, partner_entities)
            if not passed:
                failures.append(
                    f"{path.name}:{row.get('qid', '<no-qid>')} "
                    f"[{row.get('nextlab_link', '<no-link>')}] {reason}: "
                    f"{row.get('question', '<no-question>')}"
                )

    if failures:
        print(f"FAIL: {len(failures)} of {checked} answerable rows lack a visible Next Lab anchor")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print(f"PASS: {checked} answerable rows have a visible Next Lab anchor")
    print(f"skipped: {skipped_unanswerable} non-answerable rows")
    print("accepted: literal 'Next Lab'; own project/person/unit name; partner rows need Next Lab or a named project/person")
    return 0


if __name__ == "__main__":
    sys.exit(main())
