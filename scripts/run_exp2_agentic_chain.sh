#!/usr/bin/env bash
#
# Experiment 2: 3-Agent Chain QPS Sweep
#
# Runs the agentic pipeline simulation (Planner -> Retriever -> Responder)
# across a range of pipeline-level QPS values.
#
# Usage:
#   cd vidur-agentic-pipeline
#   bash scripts/run_exp2_agentic_chain.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VIDUR_DIR="$PROJECT_ROOT/vidur"
REPORT_DIR="$PROJECT_ROOT/reports/exp2_agentic_chain"

# Pipeline arrival QPS values — these are pipeline-level, not request-level.
# Each pipeline spawns 3 requests, so effective request QPS is ~3x.
QPS_VALUES=(0.5 1 2 3 5 8 10 15 20)

# Simulation parameters
MODEL="meta-llama/Meta-Llama-3-8B"
DEVICE="a100"
SCHEDULER="sarathi"
BATCH_SIZE_CAP=512
CHUNK_SIZE=512
NUM_PIPELINES=512
TOPOLOGY="chain"

export WANDB_MODE=disabled

mkdir -p "$REPORT_DIR"

echo "============================================"
echo "  Experiment 2: 3-Agent Chain QPS Sweep"
echo "  Model: $MODEL on $DEVICE"
echo "  Scheduler: $SCHEDULER (batch_cap=$BATCH_SIZE_CAP, chunk=$CHUNK_SIZE)"
echo "  Topology: $TOPOLOGY"
echo "  Pipelines per run: $NUM_PIPELINES"
echo "  Pipeline QPS values: ${QPS_VALUES[*]}"
echo "============================================"

if [ -f "$VIDUR_DIR/.venv/bin/activate" ]; then
    source "$VIDUR_DIR/.venv/bin/activate"
fi

# Run from project root with both project root and vidur submodule on PYTHONPATH
# so that 'src.agentic.*' and 'vidur.*' are both importable.
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$VIDUR_DIR${PYTHONPATH:+:$PYTHONPATH}"

for QPS in "${QPS_VALUES[@]}"; do
    RUN_DIR="$REPORT_DIR/sim_qps_${QPS}"
    echo ""
    echo "----------------------------------------------"
    echo "  Running Pipeline QPS = $QPS"
    echo "  Output: $RUN_DIR"
    echo "----------------------------------------------"

    # We pass Vidur's standard config flags plus our agentic flags.
    # The agentic runner overrides the request generator internally
    # (AgenticSimulator skips default request generation).
    # We still need --request_generator_config_type synthetic with a
    # dummy config to satisfy Vidur's config dataclass construction.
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
        --replica_scheduler_config_type "$SCHEDULER" \
        --sarathi_scheduler_config_batch_size_cap "$BATCH_SIZE_CAP" \
        --sarathi_scheduler_config_chunk_size "$CHUNK_SIZE" \
        --random_forrest_execution_time_predictor_config_prediction_max_batch_size 512 \
        --metrics_config_output_dir "$RUN_DIR" \
        --agentic_num_pipelines "$NUM_PIPELINES" \
        --agentic_qps "$QPS" \
        --agentic_topology "$TOPOLOGY" \
        2>&1 | tee "$RUN_DIR.log"

    echo "  Pipeline QPS=$QPS complete."
done

echo ""
echo "============================================"
echo "  All agentic chain sweep runs finished."
echo "  Aggregating results..."
echo "============================================"

python scripts/aggregate_exp2.py \
    --report-dir "$REPORT_DIR" \
    --qps-values ${QPS_VALUES[@]} \
    --agents-per-pipeline 3

echo "Done. Results in $REPORT_DIR/"
