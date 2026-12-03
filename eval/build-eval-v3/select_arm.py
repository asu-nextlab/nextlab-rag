#!/usr/bin/env python3
"""Select one variant and arm from a multi-arm prediction JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--arm", choices=("rag", "closed"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.predictions.open(encoding="utf-8")
        if line.strip()
    ]
    selected = [
        row
        for row in rows
        if row.get("variant") == args.variant and row.get("arm") == args.arm
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
        encoding="utf-8",
    )
    print(f"wrote {len(selected)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
