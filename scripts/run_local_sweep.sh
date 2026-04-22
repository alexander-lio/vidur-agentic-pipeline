#!/usr/bin/env bash
#
# Run all remaining baseline sweep combos locally in batched parallel groups.
# Groups same-model combos together so sklearn cache is shared.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs"

mkdir -p "$LOG_DIR"

# Activate venv
if [ -f "$PROJECT_ROOT/vidur/.venv/bin/activate" ]; then
    source "$PROJECT_ROOT/vidur/.venv/bin/activate"
fi

run_batch() {
    local label="$1"
    shift
    local indices=("$@")

    echo ""
    echo "================================================================"
    echo "  BATCH: $label (indices: ${indices[*]})"
    echo "  $(date)"
    echo "================================================================"

    local pids=()
    for idx in "${indices[@]}"; do
        echo "  Launching index $idx..."
        env JOB_COMPLETION_INDEX="$idx" \
            bash "$PROJECT_ROOT/scripts/run_baseline_sweep.sh" \
            > "$LOG_DIR/sweep_${idx}.log" 2>&1 &
        pids+=($!)
    done

    # Wait for all processes in this batch
    local failed=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            ((failed++)) || true
        fi
    done

    echo "  Batch '$label' complete. Failures: $failed"
    echo "  Completed runs so far: $(find "$PROJECT_ROOT/reports/baseline" -name "request_metrics.csv" 2>/dev/null | wc -l | tr -d ' ')/216"
}

echo "Starting local baseline sweep at $(date)"
echo "CPU cores: $(sysctl -n hw.logicalcpu 2>/dev/null || nproc)"

# Batch 1: llama3-8b vllm+orca (cache warm from index 0)
# Index 1 already done, index 2 partially done — rerun both (idempotent skip)
run_batch "llama3-8b (vllm+orca)" 1 2

# Batch 2: llama3-70b (all 3 schedulers)
run_batch "llama3-70b" 3 4 5

# Batch 3: llama2-7b (all 3 schedulers)
run_batch "llama2-7b" 6 7 8

# Batch 4: llama2-70b (all 3 schedulers)
run_batch "llama2-70b" 9 10 11

# Batch 5: codellama-34b (all 3 schedulers)
run_batch "codellama-34b" 12 13 14

# Batch 6: phi-2 (all 3 schedulers — fastest)
run_batch "phi-2" 15 16 17

# Batch 7: internlm-20b (all 3 schedulers)
run_batch "internlm-20b" 18 19 20

# Batch 8: qwen-72b (all 3 schedulers)
run_batch "qwen-72b" 21 22 23

echo ""
echo "================================================================"
echo "  ALL BATCHES COMPLETE at $(date)"
echo "  Total completed runs: $(find "$PROJECT_ROOT/reports/baseline" -name "request_metrics.csv" 2>/dev/null | wc -l | tr -d ' ')/216"
echo "================================================================"
