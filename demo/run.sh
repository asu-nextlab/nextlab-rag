#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

if [[ -n "${NEXTLAB_DEMO_PYTHON:-}" ]]; then
    python=$NEXTLAB_DEMO_PYTHON
elif [[ -x training/.venv-train/bin/python ]]; then
    python=training/.venv-train/bin/python
elif [[ -x .venv/bin/python ]]; then
    python=.venv/bin/python
else
    python=python3
fi

for arg in "$@"; do
    case "$arg" in
        --help|-h|--resolve-config)
            exec "$python" demo/app.py "$@"
            ;;
        --)
            break
            ;;
    esac
done

config=$("$python" demo/app.py --resolve-config "$@")
launch=$("$python" -c '
import json
import sys

config = json.load(sys.stdin)
print(int(config["needs_llama_auto"]), config["llama_port"])
print(config["model"], end="")
' <<< "$config")
read -r needs_llama_auto llama_port <<< "${launch%%$'\n'*}"
model=${launch#*$'\n'}

if [[ "$needs_llama_auto" == 0 ]] || ! command -v curl >/dev/null 2>&1; then
    exec "$python" demo/app.py "$@"
fi

local_url="http://127.0.0.1:${llama_port}"

healthy() {
    local status
    status=$(curl -fsS --max-time 1 --output /dev/null --write-out '%{http_code}' \
        "$local_url/health" 2>/dev/null) && [[ "$status" == 200 ]]
}

if healthy; then
    export NEXTLAB_RAG_BASE_URL="$local_url/v1"
    printf 'Using local llama-server at %s\n' "$NEXTLAB_RAG_BASE_URL"
    exec "$python" demo/app.py "$@"
fi
if ! PORT="$llama_port" NEXTLAB_RAG_MODEL="$model" scripts/serve-local-gguf.sh --check >/dev/null 2>&1; then
    exec "$python" demo/app.py "$@"
fi

log=$(mktemp "${TMPDIR:-/tmp}/nextlab-llama-${llama_port}.XXXXXX.log")
llama_pid= app_pid=

cleanup() {
    trap '' INT TERM
    local -a pids=()
    local attempt pid alive
    for pid in "$app_pid" "$llama_pid"; do
        if [[ -n "$pid" ]]; then
            pids+=("$pid")
        fi
    done
    if ((${#pids[@]} == 0)); then
        return
    fi
    kill -TERM "${pids[@]}" 2>/dev/null || true
    for ((attempt = 0; attempt < 30; attempt++)); do
        alive=0
        for pid in "${pids[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then
                alive=1
                break
            fi
        done
        ((alive == 0)) && break
        sleep 0.1
    done
    kill -KILL "${pids[@]}" 2>/dev/null || true
    wait "${pids[@]}" 2>/dev/null || true
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

PORT="$llama_port" NEXTLAB_RAG_MODEL="$model" scripts/serve-local-gguf.sh >"$log" 2>&1 &
llama_pid=$!
deadline=$((SECONDS + 25))
while ((SECONDS < deadline)) && kill -0 "$llama_pid" 2>/dev/null; do
    if healthy && ((SECONDS < deadline)) && kill -0 "$llama_pid" 2>/dev/null; then
        export NEXTLAB_RAG_BASE_URL="$local_url/v1"
        printf 'Started local llama-server at %s (PID %s)\n' "$NEXTLAB_RAG_BASE_URL" "$llama_pid"
        # Waiting on a background child lets Bash handle signals during the demo.
        "$python" demo/app.py "$@" &
        app_pid=$!
        app_status=0
        wait "$app_pid" || app_status=$?
        app_pid=
        exit "$app_status"
    fi
    sleep 0.2
done

printf 'llama-server did not become healthy at %s. Falling back to local HF. See %s.\n' "$local_url" "$log" >&2
tail -n 20 "$log" >&2 || true
cleanup
trap - EXIT INT TERM
export NEXTLAB_SKIP_LLAMA_PROBE=1
exec "$python" demo/app.py "$@"
