#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Non-commercial and educational use only; no production use; no patent grant. See LICENSE-PTLF.
#
# scripts/ptlf-run.sh -- Guarded PTLF launcher that enforces optimal defaults
#   and rejects random non-optimal switches and runtime environment overrides.
#
# Usage:
#   scripts/ptlf-run.sh [--build] [--allow-override] [--dry-run] <tool> [args...]
#
# Examples:
#   scripts/ptlf-run.sh --build llama-cli -m model-PTLF16.gguf -t 8 -p "Hello"
#   scripts/ptlf-run.sh llama-perplexity -m model-PTLF16.gguf -f wiki.test.raw -t 8
#   PTLF_BPW=3 scripts/ptlf-run.sh --allow-override llama-cli -m model-PTLF16.gguf -t 8

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${PTLF_BUILD_DIR:-$ROOT_DIR/build}"
BUILD_BIN="$BUILD_DIR/bin"

DO_BUILD=0
ALLOW_OVERRIDE=0
DRY_RUN=0

usage() {
    cat >&2 <<'EOF'
Usage: scripts/ptlf-run.sh [--build] [--allow-override] [--dry-run] <tool> [args...]

Enforces optimal PTLF runtime settings (PTLF_BPW=7, PTLF_DIFFUSION=8,
PTLF_ORACLE_REFRESH=1, PTLF_ORACLE_KFRAC_Q8=16, PTLF_TG_STAGED=0) and blocks
non-optimal runtime switches unless --allow-override is passed explicitly.

Options:
  --build           Configure (if needed) and build ggml-base, llama, and <tool> first
  --allow-override  Allow intentional non-optimal overrides (logged explicitly)
  --dry-run         Validate options and print resolved binary + env without running

Supported tools:
  llama-cli, llama-server, llama-perplexity, llama-bench, llama-completion,
  llama-diffusion-cli, llama-embedding, ptlf-train, ptlf-convert, test-ptlf-lemmas
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --build)          DO_BUILD=1; shift ;;
        --allow-override) ALLOW_OVERRIDE=1; shift ;;
        --dry-run)        DRY_RUN=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        --)               shift; break ;;
        -*)
            echo "[ptlf-run] ERROR: unknown wrapper option '$1'" >&2
            usage
            exit 2
            ;;
        *) break ;;
    esac
done

if [ $# -lt 1 ]; then
    usage
    exit 2
fi

TOOL="$1"
shift

case "$TOOL" in
    llama-cli|llama-server|llama-perplexity|llama-bench|llama-completion|llama-diffusion-cli)
        OPT_BPW="7"
        OPT_DIFFUSION="8"
        OPT_ORACLE_REFRESH="1"
        OPT_ORACLE_KFRAC_Q8="16"
        OPT_TG_STAGED="0"
        TOOL_KIND="causal"
        ;;
    llama-embedding)
        OPT_BPW="7"
        OPT_DIFFUSION="0"
        OPT_ORACLE_REFRESH="0"
        OPT_ORACLE_KFRAC_Q8="16"
        OPT_TG_STAGED="0"
        TOOL_KIND="non_causal"
        ;;
    ptlf-train)
        OPT_BPW="0"
        OPT_DIFFUSION="0"
        OPT_ORACLE_REFRESH="0"
        OPT_ORACLE_KFRAC_Q8="16"
        OPT_TG_STAGED="0"
        TOOL_KIND="train"
        ;;
    ptlf-convert|test-ptlf-lemmas)
        OPT_BPW=""
        OPT_DIFFUSION=""
        OPT_ORACLE_REFRESH=""
        OPT_ORACLE_KFRAC_Q8=""
        OPT_TG_STAGED=""
        TOOL_KIND="convert"
        ;;
    *)
        echo "[ptlf-run] ERROR: unsupported tool '$TOOL'" >&2
        usage
        exit 2
        ;;
esac

VIOLATIONS=()
OVERRIDES=()

record_issue() {
    local msg="$1"
    if [ "$ALLOW_OVERRIDE" -eq 1 ]; then
        OVERRIDES+=("$msg")
    else
        VIOLATIONS+=("$msg")
    fi
}

# 1. Reject unknown PTLF_* environment variables (catches typos and random env switches)
while IFS='=' read -r k _; do
    case "$k" in
        PTLF_BPW|PTLF_DIFFUSION|PTLF_ORACLE_REFRESH|PTLF_ORACLE_KFRAC_Q8|PTLF_TG_STAGED|PTLF_CUDA|PTLF_BUILD_DIR)
            ;;
        PTLF_*)
            record_issue "unknown env var $k"
            ;;
    esac
done < <(env)

# 2. Validate and resolve optimal PTLF_* environment variables
check_env() {
    local var="$1"
    local opt="$2"
    [ -z "$opt" ] && return 0
    local cur="${!var-}"
    if [ -z "$cur" ]; then
        export "$var=$opt"
    elif [ "$cur" != "$opt" ]; then
        record_issue "$var=$cur (optimal=$opt)"
    fi
}

check_env PTLF_BPW             "$OPT_BPW"
check_env PTLF_DIFFUSION       "$OPT_DIFFUSION"
check_env PTLF_ORACLE_REFRESH  "$OPT_ORACLE_REFRESH"
check_env PTLF_ORACLE_KFRAC_Q8 "$OPT_ORACLE_KFRAC_Q8"
check_env PTLF_TG_STAGED       "$OPT_TG_STAGED"

# 3. Validate CLI runtime flags against non-optimal switches
ARGS=("$@")
i=0
n=${#ARGS[@]}
while [ $i -lt $n ]; do
    arg="${ARGS[$i]}"
    next=""
    if [ $((i + 1)) -lt $n ]; then
        next="${ARGS[$((i + 1))]}"
    fi
    case "$arg" in
        --no-mmap)
            record_issue "flag --no-mmap degrades weight paging and RSS release"
            ;;
        --mlock)
            record_issue "flag --mlock conflicts with PTLF weight RSS release (madvise)"
            ;;
        --no-flash-attn|--flash-attn=off|--flash-attn=0)
            record_issue "flag $arg disables optimal attention path"
            ;;
        -fa|--flash-attn)
            if [ "$next" = "off" ] || [ "$next" = "0" ]; then
                record_issue "flag $arg $next disables optimal attention path"
            fi
            ;;
        -ctk|--cache-type-k|-ctv|--cache-type-v|--cache-type-k=*|--cache-type-v=*)
            record_issue "flag $arg is non-optimal (PTLF manages its own radix KV cache)"
            ;;
        -nkvo|--no-kv-offload|-kvu|--kv-unified|--no-op-offload)
            record_issue "flag $arg is non-optimal for PTLF runtime"
            ;;
        --numa|--numa=*)
            record_issue "flag $arg overrides default thread/memory placement"
            ;;
        -ngl|--gpu-layers|--n-gpu-layers)
            if [ "${PTLF_CUDA:-0}" != "1" ] && [ -n "$next" ] && [ "$next" != "0" ]; then
                record_issue "flag $arg $next set while PTLF_CUDA!=1"
            fi
            ;;
        --gpu-layers=*|--n-gpu-layers=*)
            val="${arg#*=}"
            if [ "${PTLF_CUDA:-0}" != "1" ] && [ "$val" != "0" ]; then
                record_issue "flag $arg set while PTLF_CUDA!=1"
            fi
            ;;
        -ub|--ubatch-size)
            if [ "$TOOL" = "llama-perplexity" ] && [ -n "$next" ] && [ "$next" -lt 512 ] 2>/dev/null; then
                record_issue "flag $arg $next (< 512) splits perplexity batches sub-optimally"
            fi
            ;;
    esac
    i=$((i + 1))
done

if [ ${#VIOLATIONS[@]} -gt 0 ]; then
    echo "[ptlf-run] BLOCKED: non-optimal runtime option(s) detected for $TOOL:" >&2
    for v in "${VIOLATIONS[@]}"; do
        echo "  - $v" >&2
    done
    echo "[ptlf-run] Remove the non-optimal switch(es), or pass --allow-override for explicit diagnostics." >&2
    exit 2
fi

if [ ${#OVERRIDES[@]} -gt 0 ]; then
    for o in "${OVERRIDES[@]}"; do
        echo "[ptlf-run] OVERRIDDEN: $o" >&2
    done
fi

if [ "$DO_BUILD" -eq 1 ]; then
    if [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
        cmake -S "$ROOT_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release >&2
    fi
    if [ "$TOOL" = "test-ptlf-lemmas" ]; then
        cmake --build "$BUILD_DIR" --target ggml-base "$TOOL" -j >&2
    else
        cmake --build "$BUILD_DIR" --target ggml-base llama "$TOOL" -j >&2
    fi
fi

BIN="$BUILD_BIN/$TOOL"
if [ ! -x "$BIN" ]; then
    if command -v "$TOOL" >/dev/null 2>&1; then
        BIN="$(command -v "$TOOL")"
    else
        echo "[ptlf-run] ERROR: binary not found at $BIN (re-run with --build or: cmake --build build --target $TOOL -j)" >&2
        exit 127
    fi
fi

if [ "$DRY_RUN" -eq 1 ]; then
    echo "[ptlf-run] dry-run ok: status=$([ ${#OVERRIDES[@]} -gt 0 ] && echo OVERRIDDEN || echo optimal) bin=$BIN"
    if [ "$TOOL_KIND" != "convert" ]; then
        echo "[ptlf-run] env: PTLF_BPW=${PTLF_BPW:-} PTLF_DIFFUSION=${PTLF_DIFFUSION:-} PTLF_ORACLE_REFRESH=${PTLF_ORACLE_REFRESH:-} PTLF_ORACLE_KFRAC_Q8=${PTLF_ORACLE_KFRAC_Q8:-} PTLF_TG_STAGED=${PTLF_TG_STAGED:-}"
    fi
    exit 0
fi

exec "$BIN" "${ARGS[@]}"
