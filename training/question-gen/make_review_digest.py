#!/usr/bin/env python3
"""List the training questions retained after review and show their evidence."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = HERE / "review-round1.md"
EXCLUDE = HERE / "excluded.txt"


def main() -> None:
    excluded = set(EXCLUDE.read_text().split()) if EXCLUDE.exists() else set()
    by_file = {}
    for letter in "ABCD":
        name = f"drafts-{letter}.jsonl"
        with (HERE / "drafts" / name).open() as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        by_file[name] = [row for row in rows if row["qid"] not in excluded]
    retained = sum(len(rows) for rows in by_file.values())
    unanswerable = sum(not row["answerable"] for rows in by_file.values() for row in rows)
    out = [
        "# Reviewed Next Lab training questions",
        "",
        f"{retained} questions are kept for training and validation, including {unanswerable} with a `NOT FOUND` answer.",
        "",
        "The review prioritized questions about visiting, joining, partnering with, or understanding Next Lab.",
        "It kept dated project details where the source could support a clear answer and removed unrelated trivia, duplicates, and weakly supported claims.",
        "Questions with missing answers ask about things a visitor, student, or partner might reasonably want to know.",
        "",
    ]
    for name, rows in by_file.items():
        out.append(f"## {name} ({len(rows)} questions)")
        out.append("")
        for r in rows:
            qid = r["qid"]
            out.append(f"### {qid} ({r['question_type']}, {r['difficulty']})")
            out.append(f"**Q:** {r['question']}")
            out.append(f"**A:** {r['answer'] if r['answerable'] else 'NOT FOUND'}")
            if r["answerable"]:
                for q in r["support_quotes"]:
                    quote = " ".join(q["quote"].split())
                    quote = quote[:180] + ("…" if len(quote) > 180 else "")
                    out.append(f"- evidence [{q['chunk_id']}]: {quote}")
            else:
                check = r.get("absence_check") or {}
                out.append(f"- {check.get('notes') or check.get('query', '')}")
            if r.get("notes"):
                out.append(f"- note: {r['notes']}")
            out.append("")
    drops = revised_qids_drops()
    out.append(f"## Excluded after question review ({len(excluded)})")
    out.append("")
    out.append(", ".join(sorted(excluded)))
    out.append("")
    out.append(f"## Dropped in the first review ({len(drops)})")
    out.append("")
    out.append(", ".join(sorted(drops)))
    out.append("")
    (HERE / "review-drafts.md").write_text("\n".join(out))
    print(f"wrote {HERE / 'review-drafts.md'}")


def revised_qids_drops() -> list[str]:
    drops = []
    current = None
    for line in REVIEW.read_text().splitlines():
        if line.startswith("## drafts-"):
            current = line.split("drafts-")[1].split(".")[0]
        elif current and line.startswith("- `g") and " DROP." in line:
            drops.append(line.split("`")[1])
    return drops


if __name__ == "__main__":
    main()
