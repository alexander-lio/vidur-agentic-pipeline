#!/usr/bin/env bash
#
# Experiment 1: Baseline QPS Sweep
#
# Runs Vidur with independent single-agent requests across a range of QPS values.
# No code changes to Vidur required.
#
# Usage:
#   cd vidur-agentic-pipeline
#   bash scripts/run_exp1_qps_sweep.sh
#
# Prerequisites:
#   - Python 3.10 venv at vidur/.venv/ with Vidur installed
#   - Or: Vidur's conda/mamba env activated
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VIDUR_DIR="$PROJECT_ROOT/vidur"
REPORT_DIR="$PROJECT_ROOT/reports/exp1_baseline"

# QPS values to sweep
QPS_VALUES=(0.5 1 2 3 5 8 10 15 20)

# Simulation parameters
MODEL="meta-llama/Meta-Llama-3-8B"
DEVICE="a100"
SCHEDULER="sarathi"
BATCH_SIZE_CAP=512
CHUNK_SIZE=512
NUM_REQUESTS=512
TRACE_FILE="data/processed_traces/splitwise_conv.csv"

# Disable wandb
export WANDB_MODE=disabled

mkdir -p "$REPORT_DIR"

echo "============================================"
echo "  Experiment 1: Baseline QPS Sweep"
echo "  Model: $MODEL on $DEVICE"
echo "  Scheduler: $SCHEDULER (batch_cap=$BATCH_SIZE_CAP, chunk=$CHUNK_SIZE)"
echo "  Requests per run: $NUM_REQUESTS"
echo "  QPS values: ${QPS_VALUES[*]}"
echo "============================================"

# Activate venv if it exists
if [ -f "$VIDUR_DIR/.venv/bin/activate" ]; then
    source "$VIDUR_DIR/.venv/bin/activate"
    echo "Activated venv at $VIDUR_DIR/.venv/"
fi

cd "$VIDUR_DIR"

for QPS in "${QPS_VALUES[@]}"; do
    RUN_DIR="$REPORT_DIR/sim_qps_${QPS}"
    echo ""
    echo "----------------------------------------------"
    echo "  Running QPS = $QPS"
    echo "  Output: $RUN_DIR"
    echo "----------------------------------------------"

    python -m vidur.main \
        --replica_config_model_name "$MODEL" \
        --replica_config_device "$DEVICE" \
        --cluster_config_num_replicas 1 \
        --replica_config_tensor_parallel_size 1 \
        --replica_config_num_pipeline_stages 1 \
        --request_generator_config_type synthetic \
        --synthetic_request_generator_config_num_requests "$NUM_REQUESTS" \
        --interval_generator_config_type poisson \
        --poisson_request_interval_generator_config_qps "$QPS" \
        --length_generator_config_type trace \
        --trace_request_length_generator_config_trace_file "$TRACE_FILE" \
        --replica_scheduler_config_type "$SCHEDULER" \
        --sarathi_scheduler_config_batch_size_cap "$BATCH_SIZE_CAP" \
        --sarathi_scheduler_config_chunk_size "$CHUNK_SIZE" \
        --metrics_config_output_dir "$RUN_DIR" \
        2>&1 | tee "$RUN_DIR.log"

    echo "  QPS=$QPS complete."
done

echo ""
echo "============================================"
echo "  All QPS sweep runs finished."
echo "  Aggregating results..."
echo "============================================"

cd "$PROJECT_ROOT"
python scripts/aggregate_exp1.py \
    --report-dir "$REPORT_DIR" \
    --qps-values ${QPS_VALUES[@]}

echo "Done. Results in $REPORT_DIR/"
