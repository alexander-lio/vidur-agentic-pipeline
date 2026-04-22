#!/usr/bin/env bash
#
# Expanded QPS Sweep: Multiple workloads + scheduler knob variants
#
# Modes (set via SWEEP_MODE env var):
#   "workload"    — 8 models × 3 schedulers, select trace via TRACE_NAME (default)
#   "chunk_size"  — 4 models × 3 Sarathi chunk sizes, scheduler=sarathi
#   "vllm_tokens" — 4 models × 3 vLLM max_tokens values, scheduler=vllm
#
# Env vars:
#   JOB_COMPLETION_INDEX — selects (model, scheduler/knob) combo
#   TRACE_NAME           — "conv" | "code" | "arxiv" (default: conv)
#   SWEEP_MODE           — "workload" | "chunk_size" | "vllm_tokens" (default: workload)
#
set -euo pipefail

# ── Model grid ────────────────────────────────────────────────────────────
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

# Representative models for knob sweeps (indices into MODELS array)
KNOB_MODEL_INDICES=(0 1 4 6)  # llama3-8b, llama3-70b, codellama-34b, internlm-20b

# Knob values
CHUNK_SIZES=(256 512 1024)
VLLM_TOKEN_VALUES=(1024 2048 4096)

# ── Trace file mapping ───────────────────────────────────────────────────
TRACE_NAME="${TRACE_NAME:-conv}"
case "$TRACE_NAME" in
  conv)
    TRACE_FILE="data/processed_traces/splitwise_conv.csv"
    ;;
  code)
    TRACE_FILE="data/processed_traces/splitwise_code.csv"
    ;;
  arxiv)
    TRACE_FILE="data/processed_traces/arxiv_summarization_stats_llama2_tokenizer_filtered_v2.csv"
    ;;
  *)
    echo "ERROR: Unknown TRACE_NAME=$TRACE_NAME (expected conv|code|arxiv)" >&2
    exit 1
    ;;
esac

# ── Sweep mode ───────────────────────────────────────────────────────────
SWEEP_MODE="${SWEEP_MODE:-workload}"
INDEX="${JOB_COMPLETION_INDEX:-0}"

case "$SWEEP_MODE" in
  workload)
    # 8 models × 3 schedulers = 24 combos
    NUM_SCHEDULERS=${#SCHEDULERS[@]}
    MODEL_IDX=$(( INDEX / NUM_SCHEDULERS ))
    SCHED_IDX=$(( INDEX % NUM_SCHEDULERS ))
    if (( MODEL_IDX >= ${#MODELS[@]} )); then
      echo "ERROR: INDEX=$INDEX exceeds workload grid (max $((${#MODELS[@]} * NUM_SCHEDULERS - 1)))" >&2
      exit 1
    fi
    MODEL="${MODELS[$MODEL_IDX]}"
    MODEL_SHORT="${SHORT_NAMES[$MODEL_IDX]}"
    SCHEDULER="${SCHEDULERS[$SCHED_IDX]}"
    CHUNK_SIZE_OVERRIDE=""
    VLLM_MAX_TOKENS_OVERRIDE=""
    ;;

  chunk_size)
    # 4 models × 3 chunk sizes = 12 combos, scheduler=sarathi
    NUM_CHUNKS=${#CHUNK_SIZES[@]}
    KNOB_IDX=$(( INDEX / NUM_CHUNKS ))
    CHUNK_IDX=$(( INDEX % NUM_CHUNKS ))
    if (( KNOB_IDX >= ${#KNOB_MODEL_INDICES[@]} )); then
      echo "ERROR: INDEX=$INDEX exceeds chunk_size grid (max $((${#KNOB_MODEL_INDICES[@]} * NUM_CHUNKS - 1)))" >&2
      exit 1
    fi
    REAL_MODEL_IDX="${KNOB_MODEL_INDICES[$KNOB_IDX]}"
    MODEL="${MODELS[$REAL_MODEL_IDX]}"
    MODEL_SHORT="${SHORT_NAMES[$REAL_MODEL_IDX]}"
    SCHEDULER="sarathi"
    CHUNK_SIZE_OVERRIDE="${CHUNK_SIZES[$CHUNK_IDX]}"
    VLLM_MAX_TOKENS_OVERRIDE=""
    ;;

  vllm_tokens)
    # 4 models × 3 token values = 12 combos, scheduler=vllm
    NUM_TOKEN_VALS=${#VLLM_TOKEN_VALUES[@]}
    KNOB_IDX=$(( INDEX / NUM_TOKEN_VALS ))
    TOKEN_IDX=$(( INDEX % NUM_TOKEN_VALS ))
    if (( KNOB_IDX >= ${#KNOB_MODEL_INDICES[@]} )); then
      echo "ERROR: INDEX=$INDEX exceeds vllm_tokens grid (max $((${#KNOB_MODEL_INDICES[@]} * NUM_TOKEN_VALS - 1)))" >&2
      exit 1
    fi
    REAL_MODEL_IDX="${KNOB_MODEL_INDICES[$KNOB_IDX]}"
    MODEL="${MODELS[$REAL_MODEL_IDX]}"
    MODEL_SHORT="${SHORT_NAMES[$REAL_MODEL_IDX]}"
    SCHEDULER="vllm"
    CHUNK_SIZE_OVERRIDE=""
    VLLM_MAX_TOKENS_OVERRIDE="${VLLM_TOKEN_VALUES[$TOKEN_IDX]}"
    ;;

  *)
    echo "ERROR: Unknown SWEEP_MODE=$SWEEP_MODE" >&2
    exit 1
    ;;
esac

# ── Tensor parallel size ─────────────────────────────────────────────────
case "$MODEL" in
  *72B*|*72b*) TP_SIZE=4 ;;
  *70B*|*70b*) TP_SIZE=2 ;;
  *)           TP_SIZE=1 ;;
esac

# ── Scheduler flags ──────────────────────────────────────────────────────
case "$SCHEDULER" in
  sarathi)
    CHUNK="${CHUNK_SIZE_OVERRIDE:-512}"
    SCHED_FLAGS="--replica_scheduler_config_type sarathi \
      --sarathi_scheduler_config_batch_size_cap 512 \
      --sarathi_scheduler_config_chunk_size ${CHUNK}"
    ;;
  vllm)
    if [ -n "${VLLM_MAX_TOKENS_OVERRIDE:-}" ]; then
      VLLM_MAX_TOKENS="$VLLM_MAX_TOKENS_OVERRIDE"
    elif [[ "$TP_SIZE" -ge 2 ]]; then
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

# ── Report directory ─────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VIDUR_DIR="$PROJECT_ROOT/vidur"

if [ -d "/data" ]; then
  DATA_ROOT="/data"
else
  DATA_ROOT="$PROJECT_ROOT"
fi

# Build scheduler suffix for knob variants
SCHED_LABEL="$SCHEDULER"
if [ -n "${CHUNK_SIZE_OVERRIDE:-}" ]; then
  SCHED_LABEL="sarathi_chunk${CHUNK_SIZE_OVERRIDE}"
fi
if [ -n "${VLLM_MAX_TOKENS_OVERRIDE:-}" ]; then
  SCHED_LABEL="vllm_tokens${VLLM_MAX_TOKENS_OVERRIDE}"
fi

REPORT_DIR="$DATA_ROOT/reports/expanded/${TRACE_NAME}/${MODEL_SHORT}/${SCHED_LABEL}"
CACHE_DIR="$DATA_ROOT/cache/${MODEL_SHORT}/${SCHED_LABEL}"

DEVICE="a100"
NUM_REQUESTS=512

export WANDB_MODE=disabled

mkdir -p "$REPORT_DIR"
mkdir -p "$CACHE_DIR"

echo "============================================"
echo "  Expanded Sweep: Index=$INDEX  Mode=$SWEEP_MODE"
echo "  Model: $MODEL ($MODEL_SHORT)"
echo "  Scheduler: $SCHEDULER  Label: $SCHED_LABEL"
echo "  Trace: $TRACE_NAME → $TRACE_FILE"
echo "  Device: $DEVICE  TP: $TP_SIZE"
echo "  QPS values: ${QPS_VALUES[*]}"
echo "  Report dir: $REPORT_DIR"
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

  # ── Idempotent skip ──────────────────────────────────────────────────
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
  echo "  Running QPS=$QPS  ($MODEL_SHORT / $SCHED_LABEL / $TRACE_NAME)"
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
echo "  All QPS runs done for $MODEL_SHORT / $SCHED_LABEL / $TRACE_NAME"
echo "============================================"

cd "$PROJECT_ROOT"
python scripts/aggregate_exp1.py \
  --report-dir "$REPORT_DIR" \
  --qps-values ${QPS_VALUES[@]}

echo "Done. Results in $REPORT_DIR/"
