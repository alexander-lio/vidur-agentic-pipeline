#!/usr/bin/env bash
#
# Experiment 3: Scheduler Comparison (3-Agent Chain at 80% Saturation)
#
# Compares vLLM, Sarathi, and Orca schedulers running the same 3-agent
# pipeline at a load near 80% of the saturation point found in Experiment 2.
#
# Usage:
#   cd vidur-agentic-pipeline
#   bash scripts/run_exp3_scheduler_comparison.sh [SATURATION_QPS]
#
# SATURATION_QPS defaults to 5.0 if not provided. Update based on Exp 2 results.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VIDUR_DIR="$PROJECT_ROOT/vidur"
REPORT_DIR="$PROJECT_ROOT/reports/exp3_scheduler_cmp"

# 80% of saturation QPS from Experiment 2 (override via CLI arg)
SATURATION_QPS="${1:-5.0}"
TARGET_QPS=$(python3 -c "print(round(float('$SATURATION_QPS') * 0.8, 1))")

MODEL="meta-llama/Meta-Llama-3-8B"
DEVICE="a100"
NUM_PIPELINES=512
TOPOLOGY="chain"

export WANDB_MODE=disabled

SCHEDULERS="sarathi vllm orca"

mkdir -p "$REPORT_DIR"

echo "============================================"
echo "  Experiment 3: Scheduler Comparison"
echo "  Model: $MODEL on $DEVICE"
echo "  Pipeline QPS: $TARGET_QPS (80% of saturation=$SATURATION_QPS)"
echo "  Topology: $TOPOLOGY"
echo "  Schedulers: $SCHEDULERS"
echo "============================================"

if [ -f "$VIDUR_DIR/.venv/bin/activate" ]; then
    source "$VIDUR_DIR/.venv/bin/activate"
fi

# Run from project root with both project root and vidur submodule on PYTHONPATH
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$VIDUR_DIR${PYTHONPATH:+:$PYTHONPATH}"

run_scheduler() {
    local SCHED_NAME="$1"
    local SCHED_FLAGS="$2"
    local RUN_DIR="$REPORT_DIR/sim_${SCHED_NAME}"

    echo ""
    echo "----------------------------------------------"
    echo "  Running scheduler: $SCHED_NAME at QPS=$TARGET_QPS"
    echo "  Output: $RUN_DIR"
    echo "----------------------------------------------"

    # shellcheck disable=SC2086
    python -m src.agentic.run_simulation \
        --replica_config_model_name "$MODEL" \
        --replica_config_device "$DEVICE" \
        --cluster_config_num_replicas 1 \
        --replica_config_tensor_parallel_size 1 \
        --replica_config_num_pipeline_stages 1 \
        --request_generator_config_type synthetic \
        --synthetic_request_generator_config_num_requests 64 \
        --interval_generator_config_type poisson \
        --poisson_request_interval_generator_config_qps 1 \
        --length_generator_config_type fixed \
        $SCHED_FLAGS \
        --random_forrest_execution_time_predictor_config_prediction_max_batch_size 512 \
        --metrics_config_output_dir "$RUN_DIR" \
        --agentic_num_pipelines "$NUM_PIPELINES" \
        --agentic_qps "$TARGET_QPS" \
        --agentic_topology "$TOPOLOGY" \
        2>&1 | tee "$RUN_DIR.log"

    echo "  Scheduler $SCHED_NAME complete."
}

run_scheduler "sarathi" "--replica_scheduler_config_type sarathi --sarathi_scheduler_config_batch_size_cap 512 --sarathi_scheduler_config_chunk_size 512"
run_scheduler "vllm" "--replica_scheduler_config_type vllm --vllm_scheduler_config_batch_size_cap 512 --vllm_scheduler_config_max_tokens_in_batch 4096"
run_scheduler "orca" "--replica_scheduler_config_type orca --orca_scheduler_config_batch_size_cap 512"

echo ""
echo "============================================"
echo "  All scheduler comparison runs finished."
echo "============================================"

python scripts/plot_exp3_comparison.py --report-dir "$REPORT_DIR"

echo "Done. Results in $REPORT_DIR/"
