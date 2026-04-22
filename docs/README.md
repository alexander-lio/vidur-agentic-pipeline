# Vidur Agentic Pipeline — Project Documentation

## Research Goal

Evaluate how well queueing-theoretic models predict end-to-end latency in structured
LLM pipelines, and use those models to improve resource allocation. The system profiles
existing LLM schedulers (Sarathi, vLLM, Orca) across models, workloads, and
configuration knobs using Vidur (Microsoft's discrete-event LLM inference simulator),
then builds a data-driven scheduling orchestration layer.

---

## What Has Been Accomplished

### Phase 1 — Baseline Sweep (COMPLETE)
Profiled 8 LLM models × 3 schedulers × 9 QPS values = **216 simulations** on the
`splitwise_conv` workload (conversational AI trace). All results are in
`reports/baseline/sweep_summary.csv`.

### Phase 2 — Expanded Workload Sweep (COMPLETE)
Repeated the full grid across 2 additional workload types (`splitwise_code` and
`arxiv_summarization`) = **648 additional simulations**. Results in
`reports/expanded/cross_workload_comparison.csv`.

### Phase 3 — Statistical Analysis (COMPLETE)
Derived saturation curves, Pareto frontiers, GPU efficiency, scaling laws, and
decision rules from the sweep data. Results in `reports/analysis/`.

### Phase 4 — Orchestration Layer (COMPLETE)
Built a working Python orchestration module (`src/orchestration/`) that selects the
optimal scheduler given model, QPS, and latency SLA. 23/23 tests passing.

---

## Profiling Configuration

### Models Profiled
| Short Name     | Full Model Name                              | Parameters | TP Size |
|----------------|----------------------------------------------|------------|---------|
| llama3-8b      | meta-llama/Meta-Llama-3-8B                   | 8B         | 1       |
| llama3-70b     | meta-llama/Meta-Llama-3-70B                  | 70B        | 2       |
| llama2-7b      | meta-llama/Llama-2-7b-hf                     | 7B         | 1       |
| llama2-70b     | meta-llama/Llama-2-70b-hf                    | 70B        | 2       |
| codellama-34b  | codellama/CodeLlama-34b-Instruct-hf          | 34B        | 1       |
| phi-2          | microsoft/phi-2                              | 2.7B       | 1       |
| internlm-20b   | internlm/internlm-20b                        | 20B        | 1       |
| qwen-72b       | Qwen/Qwen-72B                                | 72B        | 4       |

### Hardware Simulated
- Device: NVIDIA A100 80GB (single GPU per replica for ≤34B models)
- Tensor parallel: TP=2 for 70B models, TP=4 for 72B models
- Pipeline stages: 1 (no pipeline parallelism)
- Replicas: 1

### Schedulers
| Scheduler | Key Config | Description |
|-----------|-----------|-------------|
| Sarathi   | chunk_size=512, batch_size_cap=512 | Chunked prefill — interleaves prefill/decode |
| vLLM      | max_tokens_in_batch=4096 (2048 for 70B+), batch_size_cap=512 | Continuous batching with token budget |
| Orca      | batch_size_cap=512 | Iteration-level scheduling, no token cap |

### Workload Traces
| Trace Name | File | Mean Prefill | Mean Decode | Represents |
|-----------|------|-------------|-------------|-----------|
| conv      | splitwise_conv.csv      | ~374 tokens  | ~44 tokens  | Conversational AI (ChatGPT-style) |
| code      | splitwise_code.csv      | ~4,808 tokens| ~10 tokens  | Code generation (large prompt, tiny output) |
| arxiv     | arxiv_summarization_stats_llama2_tokenizer_filtered_v2.csv | ~3,772 tokens | ~54 tokens | Document summarization |

### QPS Values Swept
`0.5, 1, 2, 3, 5, 8, 10, 15, 20` requests/second

### Requests Per Simulation
512 (baseline sweep) — gives stable p50 but thin p99 tail estimates.

### Sklearn Prediction Max Batch Size
512 — limits the execution time lookup table. Orca crashes above this at high QPS
due to unbounded token batching (known Vidur limitation).

---

## Key Results

### Headline: Sarathi wins on throughput everywhere
Sarathi achieves 27–100% higher peak throughput than vLLM and 2–3x higher than Orca
across all 8 models. vLLM wins p99 latency at low load (QPS < saturation/2).

### Saturation QPS by model size
```
sat_qps ≈ 8.0 × params_B^(-0.34)   R²=0.82
```
Saturation degrades as model_size^0.34 (not linearly). Sarathi's chunked prefill
partially absorbs the size penalty.

### Workload type changes which scheduler wins
- **Conversational**: Sarathi +41% throughput over vLLM for llama3-8b
- **Code generation**: Gap widens — Sarathi +69% over vLLM for llama3-8b
- **Summarization**: Sarathi is the only viable scheduler — vLLM fails on all 70B+,
  Orca crashes on all but phi-2. 3,772-token prefills overwhelm both.

### Orca is unstable at scale
Strong batch-latency correlation (r=0.54) — Orca's unbounded batching directly
inflates its tail latency. Crashes with KeyError at high QPS on small models due to
token count exceeding sklearn prediction table range.

### vLLM 70B anomaly
Near-flat p99 (~27–29s) across all QPS for 70B+ models. vLLM caps concurrency early,
sacrificing throughput for latency stability. A legitimate trade-off for latency-SLA
workloads.

### Scheduling decision rules (from `src/analysis/scheduler_selector.py`)
```
if qps < 0.5 × saturation_qps[model][sarathi]:  → vLLM   (lowest p99 at low load)
elif model_size_B >= 34:                          → Sarathi (only stable at scale)
elif qps >= saturation_qps[model][sarathi]:       → Sarathi (highest throughput ceiling)
else:                                             → depends on p99 SLA target
```

---

## Repository Structure

### What Should Exist (Keep)

```
vidur-agentic-pipeline/
│
├── src/                          ← YOUR CODE (keep everything)
│   ├── agentic/                  ← Multi-stage pipeline simulation
│   │   ├── pipeline.py           ← AgentNode + AgenticPipeline DAG structures
│   │   ├── request_generator.py  ← Injects pipeline requests into Vidur
│   │   ├── batch_end_event_patch.py ← Monkey-patches Vidur event loop for chaining
│   │   └── run_simulation.py     ← Entry point for agentic pipeline simulations
│   ├── queueing/                 ← Queueing theory models
│   │   ├── model.py              ← Jackson network / M/G/1 analytical model
│   │   ├── validate.py           ← Compares queueing predictions vs simulation
│   │   └── priority_scheduler_patch.py ← Pipeline-aware priority scheduler
│   ├── analysis/                 ← Statistical analysis utilities
│   │   ├── scheduler_selector.py ← Rule-based scheduler selection function
│   │   └── run_all.py            ← Runs all analysis scripts
│   └── orchestration/            ← Scheduling orchestration layer
│       ├── models/sweep_data.py  ← Loads + indexes sweep_summary.csv
│       ├── scheduler_selector.py ← Interpolation-based selector
│       ├── workload_profiler.py  ← Classifies workload type from request stream
│       ├── sla_monitor.py        ← Tracks live p99, detects SLA violations
│       └── orchestrator.py       ← Main class tying everything together
│
├── scripts/                      ← Simulation + aggregation scripts (keep everything)
│   ├── run_baseline_sweep.sh     ← Baseline 8×3×9 sweep (Kubernetes indexed job)
│   ├── run_expanded_sweep.sh     ← Expanded sweep with workload + knob variants
│   ├── aggregate_sweep.py        ← Aggregates baseline results → sweep_summary.csv
│   ├── aggregate_expanded_sweep.py ← Aggregates expanded results
│   ├── aggregate_exp1.py         ← Per-combo aggregation (latency/throughput curves)
│   ├── flatten_reports.py        ← Flattens timestamped dirs → clean qps_*/ structure
│   └── [exp2-4 scripts]          ← Earlier experiment scripts
│
├── k8s/                          ← Kubernetes deployment (keep everything)
│   ├── Dockerfile                ← Builds simulation image (clones vidur at build time)
│   ├── baseline-job.yaml         ← 24-pod baseline sweep job
│   ├── expanded-job-code.yaml    ← Code gen workload sweep
│   ├── expanded-job-arxiv.yaml   ← Arxiv summarization sweep
│   ├── expanded-job-conv.yaml    ← Conv workload re-sweep (for consistency)
│   ├── chunk-size-sweep-job.yaml ← Sarathi chunk_size knob sweep
│   ├── vllm-tokens-sweep-job.yaml ← vLLM max_tokens knob sweep
│   ├── pvc-reports-archive.yaml  ← 200Gi PVC definition (vidur-reports-archive)
│   └── pvc.yaml                  ← Original baseline data PVC
│
├── reports/                      ← ALL SIMULATION RESULTS (keep everything)
│   ├── baseline/                 ← Conv workload, 216 runs
│   │   ├── sweep_summary.csv     ← MASTER DATA: 216 rows, all metrics
│   │   ├── saturation_qps.png    ← Cross-model saturation comparison
│   │   ├── throughput_grid.png   ← Throughput curves all models
│   │   ├── latency_heatmap.png   ← p50/p99 heatmap
│   │   └── {model}/{scheduler}/  ← Per-combo data
│   │       ├── exp1_summary.csv  ← 9-row QPS summary
│   │       ├── exp1_latency_vs_qps.png
│   │       ├── exp1_ttft_vs_qps.png
│   │       └── qps_{X}/          ← Per-QPS raw outputs
│   │           ├── request_metrics.csv  ← 512 rows, one per simulated request
│   │           ├── batch_size.png/csv
│   │           ├── request_e2e_time.png/csv
│   │           ├── replica_1_stage_1_busy_time_percent.json
│   │           ├── replica_1_stage_1_mfu.json
│   │           └── [24 more Vidur-generated files]
│   ├── expanded/                 ← Multi-workload sweep, 648 runs
│   │   ├── cross_workload_comparison.csv ← 648 rows (adds "trace" column)
│   │   ├── workload_scheduler_heatmap.png
│   │   ├── chunk_size_impact.png
│   │   ├── vllm_tokens_impact.png
│   │   └── {conv|code|arxiv}/{model}/{scheduler}/  ← Same structure as baseline
│   └── analysis/                 ← Statistical analysis outputs
│       ├── saturation_table.csv
│       ├── pareto_frontier_{model}.png  ← 8 plots
│       ├── pareto_summary.csv
│       ├── gpu_efficiency_heatmap.png
│       ├── model_scaling_law.png
│       ├── scheduler_decision_boundary.png
│       ├── statistical_summary.md       ← Written findings
│       └── orchestration_demo.ipynb     ← End-to-end demo notebook
│
├── tests/                        ← Tests (keep)
│   ├── test_orchestration.py     ← 23 tests, all passing
│   ├── test_pipeline.py
│   ├── test_batch_end_patch.py
│   └── test_request_generator.py
│
├── docs/                         ← Documentation (keep)
│   ├── README.md                 ← THIS FILE
│   ├── PVC.md                    ← Kubernetes PVC access guide
│   └── agentic_vidur_plan.md     ← Original research plan
│
└── vidur/                        ← Microsoft Vidur submodule
    └── [DO NOT MODIFY]           ← See "What to Delete" section below
```

### What Can Be Deleted

| Path | Size | Why safe to delete |
|------|------|-------------------|
| `vidur/` | ~1.9GB | Public GitHub repo, re-cloned by Dockerfile at build time. Delete after confirming no more local simulation runs needed. |
| `cache/` | ~9GB | sklearn prediction tables. Already deleted locally. Future k8s jobs rebuild automatically. **Do not restore.** |
| `logs/sweep_*.log` | ~50MB | Raw stdout from sweep runs. Results are in reports/. Safe to delete. |
| `reports/exp1_baseline/` | varies | Old experiment 1 results superseded by `reports/baseline/` |
| `reports/exp2_agentic_chain/` | varies | Old experiment 2 results |
| `reports/exp3_scheduler_cmp/` | varies | Old experiment 3 results |
| `reports/exp4_priority/` | varies | Old experiment 4 results |
| `reports/final_comparison/` | varies | Old intermediate results |
| `reports/queueing_validation/` | varies | Old queueing model validation |
| `.planning/` | small | GSD workflow files. Already gitignored. Safe to delete. |
| `scripts/rerun_for_plots.sh` | tiny | Temporary script for plot regeneration. No longer needed. |
| `scripts/__pycache__/` | small | Python bytecode. Auto-regenerated. |
| `src/**/__pycache__/` | small | Python bytecode. Auto-regenerated. |

### What Must Never Be Deleted
- `reports/baseline/sweep_summary.csv` — master research dataset
- `reports/expanded/cross_workload_comparison.csv` — expanded dataset
- `reports/analysis/` — all analysis outputs
- All of `src/` — your research code
- All of `k8s/` — deployment configs
- `vidur/data/` — profiling CSVs needed for simulations (inside submodule)

---

## Knobs Profiled

### Fully Swept (have data)
| Knob | Values | # Combinations |
|------|--------|----------------|
| Model | 8 models (2.7B–72B) | 8 |
| Scheduler | sarathi, vllm, orca | 3 |
| QPS | 0.5, 1, 2, 3, 5, 8, 10, 15, 20 | 9 |
| Workload type | conv, code, arxiv | 3 |
| Sarathi chunk_size | 256, 512, 1024 | 3 |
| vLLM max_tokens_in_batch | 1024, 2048, 4096 | 3 |

### Not Yet Swept (future work)
| Knob | Why not done |
|------|-------------|
| num_replicas | Requires multi-replica profiling data |
| device (h100, a40) | Only A100 profiling CSVs in Vidur |
| num_pipeline_stages | Low research priority for current scope |
| num_requests | Fixed at 512; should increase to 1000+ for better p99 estimates |
| prefill_scale_factor | Would simulate longer/shorter prompts synthetically |

---

## Metrics Collected Per Run

Every simulation produces a `request_metrics.csv` (512 rows, one per request) and
a `plots/` directory. The aggregated per-QPS metrics are:

| Metric | Column | Description |
|--------|--------|-------------|
| p50 latency | `e2e_p50` | Median end-to-end time (arrival → last token) |
| p99 latency | `e2e_p99` | 99th percentile end-to-end time |
| Throughput | `throughput_rps` | Completed requests per second |
| TTFT p50 | `ttft_p50` | Median time to first token |
| TTFT p99 | `ttft_p99` | 99th percentile time to first token |
| GPU duty cycle | `gpu_busy_pct` | % of simulation time GPU was executing |
| Mean batch size | `mean_batch_size` | Average requests per GPU batch |

Additional per-run Vidur outputs (in `qps_{X}/plots/`):
- `batch_size.csv/png` — CDF of batch sizes
- `batch_execution_time.csv/png` — GPU execution time distribution
- `request_scheduling_delay.csv/png` — Time spent waiting in queue
- `request_model_execution_time.csv/png` — Time spent on GPU per request
- `prefill_e2e_time.csv/png` — Prefill latency distribution
- `replica_1_stage_1_busy_time_percent.json` — GPU utilization scalar
- `replica_1_stage_1_mfu.json` — Model FLOP utilization
- `replica_1_memory_usage.json` — KV cache memory over time
- `request_arrival_time_series.csv/png` — Arrival rate over time
- `request_completion_time_series.csv/png` — Completion rate over time
