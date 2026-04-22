#!/usr/bin/env bash
#
# Experiment 4: Priority Scheduler QPS Sweep
#
# Same setup as Experiment 2 (3-agent chain) but with the pipeline-stage-aware
# priority scheduler enabled. Requests at later stages (Responder > Retriever
# > Planner) are scheduled first.
#
# Usage:
#   cd vidur-agentic-pipeline
#   bash scripts/run_exp4_priority.sh
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VIDUR_DIR="$PROJECT_ROOT/vidur"
REPORT_DIR="$PROJECT_ROOT/reports/exp4_priority"

QPS_VALUES=(0.5 1 2 3 5 8 10 15 20)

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
echo "  Experiment 4: Priority Scheduler QPS Sweep"
echo "  Model: $MODEL on $DEVICE"
echo "  Scheduler: $SCHEDULER + pipeline-stage priority"
echo "  Topology: $TOPOLOGY"
echo "  Pipelines per run: $NUM_PIPELINES"
echo "  Pipeline QPS values: ${QPS_VALUES[*]}"
echo "============================================"

if [ -f "$VIDUR_DIR/.venv/bin/activate" ]; then
    source "$VIDUR_DIR/.venv/bin/activate"
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$VIDUR_DIR${PYTHONPATH:+:$PYTHONPATH}"

for QPS in "${QPS_VALUES[@]}"; do
    RUN_DIR="$REPORT_DIR/sim_qps_${QPS}"
    echo ""
    echo "----------------------------------------------"
    echo "  Running Pipeline QPS = $QPS (priority scheduler)"
    echo "  Output: $RUN_DIR"
    echo "----------------------------------------------"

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
        --agentic_priority_scheduler \
        2>&1 | tee "$RUN_DIR.log"

    echo "  Pipeline QPS=$QPS complete."
done

echo ""
echo "============================================"
echo "  All priority scheduler sweep runs finished."
echo "  Aggregating results..."
echo "============================================"

python scripts/aggregate_exp4.py \
    --report-dir "$REPORT_DIR" \
    --qps-values ${QPS_VALUES[@]} \
    --agents-per-pipeline 3

echo "Done. Results in $REPORT_DIR/"
