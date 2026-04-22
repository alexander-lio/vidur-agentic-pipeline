#!/usr/bin/env bash
#
# Baseline QPS Sweep: All Models x All Schedulers
#
# Designed for Kubernetes Indexed Job: JOB_COMPLETION_INDEX (0-23) selects
# which (model, scheduler) pair this pod runs. Each pod sweeps 9 QPS values
# sequentially, so 24 pods cover the full 8×3 grid in parallel.
#
# Local usage (single combo):
#   JOB_COMPLETION_INDEX=0 bash scripts/run_baseline_sweep.sh
#
set -euo pipefail

# ── Model × Scheduler grid (8 models × 3 schedulers = 24 combos) ──────────
MODELS=(
  "meta-llama/Meta-Llama-3-8B"
  "meta-llama/Meta-Llama-3-70B"
  "meta-llama/Llama-2-7b-hf"
  "meta-llama/Llama-2-70b-hf"
  "codellama/CodeLlama-34b-Instruct-hf"
  "microsoft/phi-2"
  "internlm/internlm-20b"
  "Qwen/Qwen-72B"
)

SHORT_NAMES=(
  "llama3-8b"
  "llama3-70b"
  "llama2-7b"
  "llama2-70b"
  "codellama-34b"
  "phi-2"
  "internlm-20b"
  "qwen-72b"
)

SCHEDULERS=("sarathi" "vllm" "orca")

QPS_VALUES=(0.5 1 2 3 5 8 10 15 20)

# ── Derive (model, scheduler) from JOB_COMPLETION_INDEX ────────────────────
INDEX="${JOB_COMPLETION_INDEX:-0}"
NUM_SCHEDULERS=${#SCHEDULERS[@]}
MODEL_IDX=$(( INDEX / NUM_SCHEDULERS ))
SCHED_IDX=$(( INDEX % NUM_SCHEDULERS ))

if (( MODEL_IDX >= ${#MODELS[@]} )); then
  echo "ERROR: JOB_COMPLETION_INDEX=$INDEX exceeds grid size (max $((${#MODELS[@]} * NUM_SCHEDULERS - 1)))" >&2
  exit 1
fi

MODEL="${MODELS[$MODEL_IDX]}"
MODEL_SHORT="${SHORT_NAMES[$MODEL_IDX]}"
SCHEDULER="${SCHEDULERS[$SCHED_IDX]}"

# ── Tensor parallel size based on model size ─────────────────────────────
case "$MODEL" in
  *72B*|*72b*)
    TP_SIZE=4
    ;;
  *70B*|*70b*)
    TP_SIZE=2
    ;;
  *)
    TP_SIZE=1
    ;;
esac

# ── Scheduler-specific flags ───────────────────────────────────────────────
case "$SCHEDULER" in
  sarathi)
    SCHED_FLAGS="--replica_scheduler_config_type sarathi \
      --sarathi_scheduler_config_batch_size_cap 512 \
      --sarathi_scheduler_config_chunk_size 512"
    ;;
  vllm)
    # For 70B+ models, reduce max_tokens_in_batch to fit in KV cache budget
    if [[ "$TP_SIZE" -ge 2 ]]; then
      VLLM_MAX_TOKENS=2048
    else
      VLLM_MAX_TOKENS=4096
    fi
    SCHED_FLAGS="--replica_scheduler_config_type vllm \
      --vllm_scheduler_config_batch_size_cap 512 \
      --vllm_scheduler_config_max_tokens_in_batch ${VLLM_MAX_TOKENS}"
    ;;
  orca)
    SCHED_FLAGS="--replica_scheduler_config_type orca \
      --orca_scheduler_config_batch_size_cap 512"
    ;;
  *)
    echo "ERROR: Unknown scheduler $SCHEDULER" >&2
    exit 1
    ;;
esac

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VIDUR_DIR="$PROJECT_ROOT/vidur"

# Use /data mount if available (Kubernetes PVC), otherwise project root
if [ -d "/data" ]; then
  DATA_ROOT="/data"
else
  DATA_ROOT="$PROJECT_ROOT"
fi
REPORT_DIR="$DATA_ROOT/reports/baseline/${MODEL_SHORT}/${SCHEDULER}"

# Cache dir — per model×scheduler to avoid cross-pod pkl corruption
CACHE_DIR="$DATA_ROOT/cache/${MODEL_SHORT}/${SCHEDULER}"

DEVICE="a100"
NUM_REQUESTS=512
TRACE_FILE="data/processed_traces/splitwise_conv.csv"

export WANDB_MODE=disabled

mkdir -p "$REPORT_DIR"
mkdir -p "$CACHE_DIR"

echo "============================================"
echo "  Baseline Sweep: Index=$INDEX"
echo "  Model: $MODEL ($MODEL_SHORT)"
echo "  Scheduler: $SCHEDULER"
echo "  Device: $DEVICE"
echo "  QPS values: ${QPS_VALUES[*]}"
echo "  Report dir: $REPORT_DIR"
echo "  Cache dir: $CACHE_DIR"
echo "============================================"

# Activate venv if running locally
if [ -f "$VIDUR_DIR/.venv/bin/activate" ]; then
  source "$VIDUR_DIR/.venv/bin/activate"
fi

# Must cd into vidur/ — Vidur resolves data paths relative to its own root
cd "$VIDUR_DIR"

for QPS in "${QPS_VALUES[@]}"; do
  RUN_DIR="$REPORT_DIR/sim_qps_${QPS}"
  LOG_FILE="$REPORT_DIR/sim_qps_${QPS}.log"

  # ── Idempotent skip: if a completed run exists, don't re-run ───────────
  # Requires BOTH request_metrics.csv AND a non-empty plots/ directory
  ALREADY_DONE=false
  if [ -d "$RUN_DIR" ]; then
    for subdir in "$RUN_DIR"/*/; do
      if [ -f "${subdir}request_metrics.csv" ] && \
         [ -d "${subdir}plots" ] && \
         ls "${subdir}plots"/*.json "${subdir}plots"/*.csv >/dev/null 2>&1; then
        ALREADY_DONE=true
        break
      fi
    done
  fi

  if [ "$ALREADY_DONE" = true ]; then
    echo ""
    echo "  SKIP QPS=$QPS — results already exist in $RUN_DIR"
    continue
  fi

  mkdir -p "$RUN_DIR"

  echo ""
  echo "----------------------------------------------"
  echo "  Running QPS=$QPS  ($MODEL_SHORT / $SCHEDULER)"
  echo "  Output: $RUN_DIR"
  echo "----------------------------------------------"

  python -m vidur.main \
    --replica_config_model_name "$MODEL" \
    --replica_config_device "$DEVICE" \
    --cluster_config_num_replicas 1 \
    --replica_config_tensor_parallel_size "$TP_SIZE" \
    --replica_config_num_pipeline_stages 1 \
    --request_generator_config_type synthetic \
    --synthetic_request_generator_config_num_requests "$NUM_REQUESTS" \
    --interval_generator_config_type poisson \
    --poisson_request_interval_generator_config_qps "$QPS" \
    --length_generator_config_type trace \
    --trace_request_length_generator_config_trace_file "$TRACE_FILE" \
    --random_forrest_execution_time_predictor_config_prediction_max_batch_size 512 \
    --metrics_config_output_dir "$RUN_DIR" \
    --metrics_config_cache_dir "$CACHE_DIR" \
    $SCHED_FLAGS \
    2>&1 | tee "$LOG_FILE"

  echo "  QPS=$QPS complete."
done

echo ""
echo "============================================"
echo "  All QPS runs done for $MODEL_SHORT / $SCHEDULER"
echo "  Aggregating results..."
echo "============================================"

cd "$PROJECT_ROOT"
python scripts/aggregate_exp1.py \
  --report-dir "$REPORT_DIR" \
  --qps-values ${QPS_VALUES[@]}

echo "Done. Results in $REPORT_DIR/"
