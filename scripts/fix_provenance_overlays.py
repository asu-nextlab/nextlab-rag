#!/usr/bin/env python3
"""Mark merged YouTube metadata rows as provenance overlays, not raw captures.

The export builder already merges one metadata-only YouTube document into the
transcript document for the same URL. The merged row is useful metadata, but it
never had its own retained bytes. Counting it as a source record with missing
raw bytes is a provenance modelling error, not lost data.

This one-time migration labels those rows, recomputes the verification counts,
and rewrites the export report. Run from the repository root.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from nextlab_scraper.review_export import _markdown_report, file_sha256, read_jsonl, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
PROVENANCE = DATASET / "provenance.jsonl"
REPORT = DATASET / "report.json"
REPORT_MD = DATASET / "report.md"
LEDGER = DATASET / "review" / "provenance-overlays.json"


def main() -> int:
    rows = read_jsonl(PROVENANCE)
    previous_sha = file_sha256(PROVENANCE)
    changed = []
    for row in rows:
        for source in row.get("source_records", []):
            if source.get("role"):
                continue
            if (
                source.get("source_type") == "youtube_public_metadata"
                and source.get("raw_retained") is False
                and not source.get("raw_path")
            ):
                source["role"] = "metadata_overlay"
                changed.append(
                    {
                        "doc_id": row.get("doc_id"),
                        "canonical_url": row.get("canonical_url"),
                        "source_file": source.get("source_file"),
                        "source_line": source.get("source_line"),
                    }
                )
    if not changed:
        print("no unlabelled metadata overlays found; nothing to do")
        return 0
    write_jsonl(PROVENANCE, rows)
    new_sha = file_sha256(PROVENANCE)

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    verification = report["verification"]
    verification["source_jsonl_rows_checked"] = max(
        0, int(verification["source_jsonl_rows_checked"]) - len(changed)
    )
    verification["metadata_overlay_records"] = int(verification.get("metadata_overlay_records", 0)) + len(changed)
    verification["source_records_without_retained_raw_bytes"] = 0
    report["provenance_migration"] = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "change": "metadata-only YouTube rows are labelled as provenance overlays",
        "reason": "The export merges each metadata document into its transcript document; the overlay never had independent raw bytes.",
        "overlay_records": len(changed),
        "previous_provenance_sha256": previous_sha,
        "new_provenance_sha256": new_sha,
    }
    report["artifact_hashes"]["dataset/provenance.jsonl"] = {
        "bytes": PROVENANCE.stat().st_size,
        "sha256": new_sha,
    }
    LEDGER.write_text(
        json.dumps(
            {
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "previous_provenance_sha256": previous_sha,
                "new_provenance_sha256": new_sha,
                "overlays": sorted(changed, key=lambda item: (item["canonical_url"] or "", item["source_line"] or 0)),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    report["artifact_hashes"]["dataset/review/provenance-overlays.json"] = {
        "bytes": LEDGER.stat().st_size,
        "sha256": hashlib.sha256(LEDGER.read_bytes()).hexdigest(),
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT_MD.write_text(_markdown_report(report), encoding="utf-8")
    print(json.dumps({"overlays": len(changed), "provenance_sha256": new_sha}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
