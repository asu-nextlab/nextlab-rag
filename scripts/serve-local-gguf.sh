#!/usr/bin/env bash
# Serve the frozen Next Lab 51/70 champion as Q8_0 GGUF on the RTX 3050 Ti.
# Flags are sized for 4 GB VRAM: all layers on GPU, one slot, 8k context.
set -euo pipefail

HOST=${HOST:-127.0.0.1}
PORT=${PORT:-${NEXTLAB_LLAMA_PORT:-8081}}
CTX_SIZE=${CTX_SIZE:-8192}
ALIAS=${NEXTLAB_RAG_MODEL:-nextlab-qwen35-0.8b-w4-51}
REASONING=${NEXTLAB_REASONING:-off}

LAB_RUNTIME="$HOME/3050ti-lab/runtime"

if [[ -n "${NEXTLAB_GGUF_PATH:-}" ]]; then
    GGUF=$NEXTLAB_GGUF_PATH
else
    GGUF="$HOME/.local/share/nextlab-models/nextlab-qwen35-0.8b-w4-51/nextlab-qwen35-0.8b-w4-51-Q8_0.gguf"
fi

usage() {
    cat <<EOF
Usage: scripts/serve-local-gguf.sh [--check] [--help]

Serve the Next Lab Q8_0 GGUF with llama-server for the local assistant.

Options:
  --check   Validate the llama-server binary and GGUF file, print the resolved
            command and endpoint, then exit without starting the server.
  --help    Show this message and exit.

Environment:
  LLAMA_SERVER_BIN    llama-server binary to use (default: the newest PrismML build in
                      ~/3050ti-lab/runtime, then llama-server on PATH)
  NEXTLAB_GGUF_PATH   GGUF file to serve (default: the exported 51/70 Q8_0 file)
  HOST                Listen address (default: 127.0.0.1)
  PORT                Listen port (default: NEXTLAB_LLAMA_PORT or 8081)
  CTX_SIZE            Context size (default: 8192)
  NEXTLAB_RAG_MODEL   Model alias reported by the server
  NEXTLAB_REASONING   Reasoning mode, on or off (default: off)

The OpenAI-compatible endpoint is http://$HOST:$PORT/v1.
EOF
}

mode=run
for arg in "$@"; do
    case "$arg" in
        --help|-h)
            usage
            exit 0
            ;;
        --check)
            mode=check
            ;;
        *)
            printf 'Unknown argument: %s\n\n' "$arg" >&2
            usage >&2
            exit 2
            ;;
    esac
done

BIN=${LLAMA_SERVER_BIN:-}
if [[ -z "$BIN" ]]; then
    IFS= read -r -d '' BIN < <(
        shopt -s nullglob
        for candidate in "$LAB_RUNTIME"/llama-prism-*/llama-server; do
            if [[ -f "$candidate" && -x "$candidate" ]]; then
                printf '%s\0' "$candidate"
            fi
        done | LC_ALL=C sort -zVr
    ) || BIN=$(command -v llama-server || true)
fi

if [[ -z "$BIN" ]]; then
    printf 'llama-server not found. Set LLAMA_SERVER_BIN or install llama-server on PATH.\n' >&2
    exit 1
fi

if [[ ! -x "$BIN" ]]; then
    printf 'llama-server is not executable: %s\n' "$BIN" >&2
    exit 1
fi

if [[ ! -f "$GGUF" ]]; then
    printf 'GGUF file not found: %s\n' "$GGUF" >&2
    printf 'Export it first or set NEXTLAB_GGUF_PATH.\n' >&2
    exit 1
fi

cmd=(
    "$BIN"
    --model "$GGUF"
    --alias "$ALIAS"
    --host "$HOST"
    --port "$PORT"
    --n-gpu-layers 999
    --split-mode none
    --ctx-size "$CTX_SIZE"
    --parallel 1
    --flash-attn on
    --jinja
    --reasoning "$REASONING"
    --no-mmproj
    --fit off
    --batch-size 2048
    --ubatch-size 512
    --cache-prompt
)

if [[ "$BIN" == "$LAB_RUNTIME/"* ]]; then
    bin_dir=$(dirname "$BIN")
    lib_path="/usr/lib/wsl/lib:$LAB_RUNTIME/cuda-libs:$bin_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    run=(env "LD_LIBRARY_PATH=$lib_path" "${cmd[@]}")
else
    run=("${cmd[@]}")
fi

printf 'Endpoint: http://%s:%s/v1\n' "$HOST" "$PORT"
printf 'Model:    %s\n' "$GGUF"
printf 'Alias:    %s\n' "$ALIAS"
printf 'Command: '
printf ' %q' "${run[@]}"
printf '\n'

if [[ "$mode" == "check" ]]; then
    printf 'Check passed. Server not started.\n'
    exit 0
fi

printf '\nStarting llama-server. Stop with Ctrl-C.\n\n'
exec "${run[@]}"
