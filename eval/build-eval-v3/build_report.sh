#!/usr/bin/env bash
# Build report.html for a Next Lab build-eval flow.
#
#   ./eval/build-eval-v3/build_report.sh [FLOW_DIR]
#
# The default flow is .claude/hillclimb/nextlab-rag. The report builder comes
# from anthropics/skills at commit 6e83444, pinned below. If node/bun is absent
# or the builder fails, this writes report.md with the same summary numbers.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
DEFAULT_FLOW="$REPO_ROOT/.claude/hillclimb/nextlab-rag"
FLOW="${1:-$DEFAULT_FLOW}"
COMMIT="6e83444ffacecd38b93d1be8381967de84a427f6"
VENDOR="${NEXTLAB_SKILLS_REPO:-$DEFAULT_FLOW/.build-tools/anthropics-skills}"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  echo "usage: $0 [FLOW_DIR]"
  echo "default: $DEFAULT_FLOW"
  exit 0
fi

if [ ! -d "$FLOW" ]; then
  echo "build-report: flow directory not found: $FLOW" >&2
  exit 2
fi

write_fallback() {
  python3 - "$FLOW" <<'PY'
import json
import re
import sys
from pathlib import Path

flow = Path(sys.argv[1]).resolve()
names = [p.name for p in flow.iterdir() if p.is_dir() and re.fullmatch(r"(?:baseline|v\d+)", p.name)]
rank = lambda name: -1 if name == "baseline" else int(name[1:])
variants = sorted(names, key=rank)
if not variants:
    print("fallback: no baseline/ or v<N>/ directory under " + str(flow), file=sys.stderr)
    raise SystemExit(2)


def rows_for(variant):
    path = flow / variant / "results.jsonl"
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def scores(row):
    grade = row.get("grade")
    if isinstance(grade, dict):
        return {k: float(v) for k, v in grade.items() if isinstance(v, (int, float, bool))}
    if isinstance(grade, bool):
        return {"score": float(grade)}
    if isinstance(grade, (int, float)):
        return {"score": float(grade)}
    return {}


state_path = flow / "_state.json"
state = {}
if state_path.exists():
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        state = {}
declared = [m for m in (state.get("metrics") or state.get("criteria") or []) if isinstance(m, dict) and m.get("id")]
primary = next((m["id"] for m in declared if m.get("kind") == "binary"), None)
if primary is None and declared:
    primary = declared[0]["id"]
all_rows = {variant: rows_for(variant) for variant in variants}
if primary is None:
    for rows in all_rows.values():
        for row in rows:
            keys = list(scores(row))
            if keys:
                primary = keys[0]
                break
        if primary:
            break
if primary is None:
    primary = "score"

def mean(values):
    return sum(values) / len(values) if values else None

def fmt(value):
    return "" if value is None else f"{value:.3f}"

variant_lines = []
case_ids = []
seen = set()
for variant in variants:
    rows = all_rows[variant]
    ok = [row for row in rows if row.get("status") in (None, "ok")]
    values = [scores(row).get(primary) for row in ok]
    values = [value for value in values if value is not None]
    errors_path = flow / variant / "errors.jsonl"
    error_count = 0
    if errors_path.exists():
        error_count = sum(1 for line in errors_path.read_text(encoding="utf-8").splitlines() if line.strip())
    truncated = sum(1 for row in rows if row.get("status") == "truncated")
    variant_lines.append(
        f"| {variant} | {len(rows)} | {fmt(mean(values))} | {truncated} | {error_count} |"
    )
    for row in rows:
        qid = str(row.get("prompt_id") or row.get("id") or "")
        if qid and qid not in seen:
            seen.add(qid)
            case_ids.append(qid)

case_lines = []
for qid in case_ids:
    cells = []
    tags = []
    for variant in variants:
        match = next((row for row in all_rows[variant] if str(row.get("prompt_id") or row.get("id") or "") == qid), None)
        if match is None:
            cells.append("")
            continue
        if not tags and isinstance(match.get("tags"), list):
            tags = [str(tag) for tag in match["tags"]]
        values = [scores(match).get(primary)]
        values = [value for value in values if value is not None]
        cell = fmt(mean(values))
        trace = flow / variant / "traces" / f"{qid}_rep0.json"
        if trace.exists():
            cell += f" ([trace]({variant}/traces/{qid}_rep0.json))"
        cells.append(cell)
    case_lines.append("| " + " | ".join([qid, ", ".join(tags)] + cells) + " |")

lines = [
    "# Next Lab RAG build eval",
    "",
    f"Flow: `{flow}`",
    f"Primary metric: `{primary}` (mean over status-ok rows)",
    "",
    "| Variant | Cases | Mean " + primary + " | Truncated | Failed attempts |",
    "| --- | ---: | ---: | ---: | ---: |",
    *variant_lines,
    "",
    "## Cases",
    "",
    "| qid | tags | " + " | ".join(variants) + " |",
    "| --- | --- | " + " | ".join("---:" for _ in variants) + " |",
    *case_lines,
    "",
    "Citation support is not scored. Use a judge or a human for that.",
    "",
]
(flow / "report.md").write_text("\n".join(lines), encoding="utf-8")
print("wrote " + str(flow / "report.md"))
PY
}

RUNNER=""
if command -v node >/dev/null 2>&1; then
  RUNNER="$(command -v node)"
elif command -v bun >/dev/null 2>&1; then
  RUNNER="$(command -v bun)"
fi

if [ -z "$RUNNER" ]; then
  echo "build-report: node and bun are unavailable; writing Markdown fallback" >&2
  write_fallback
  exit 0
fi

if [ ! -d "$VENDOR/.git" ]; then
  mkdir -p "$(dirname "$VENDOR")"
  if ! git clone --quiet https://github.com/anthropics/skills.git "$VENDOR"; then
    echo "build-report: could not clone anthropics/skills; writing Markdown fallback" >&2
    write_fallback
    exit 0
  fi
fi

if ! git -C "$VENDOR" cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
  git -C "$VENDOR" fetch --quiet origin "$COMMIT" || true
fi

if ! git -C "$VENDOR" checkout --quiet "$COMMIT"; then
  echo "build-report: could not check out $COMMIT; writing Markdown fallback" >&2
  write_fallback
  exit 0
fi

BUILDER="$VENDOR/skills/claude-api/shared/evals/report/build-report.mjs"
if [ ! -f "$BUILDER" ]; then
  BUILDER="$VENDOR/skills/claude-api/shared/evals/report/build-report-lite.mjs"
fi

if [ ! -f "$BUILDER" ]; then
  echo "build-report: report builder not found at $COMMIT; writing Markdown fallback" >&2
  write_fallback
  exit 0
fi

if "$RUNNER" "$BUILDER" "$FLOW"; then
  echo "wrote $FLOW/report.html"
  exit 0
fi

echo "build-report: builder failed; writing Markdown fallback" >&2
write_fallback
