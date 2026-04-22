# Statistical Analysis Summary

## 1. Saturation QPS

The saturation point is where throughput plateaus or p99 exceeds 2x baseline.

| Model | Scheduler | Saturation QPS | Max Throughput | Detection |
|-------|-----------|---------------|----------------|-----------|
| codellama-34b | orca | 1.0 | 0.8155 rps | p99_blowup |
| codellama-34b | sarathi | 2.0 | 1.5023 rps | p99_blowup |
| codellama-34b | vllm | 2.0 | 1.3684 rps | p99_blowup |
| internlm-20b | orca | 1.0 | 0.7472 rps | p99_blowup |
| internlm-20b | sarathi | 2.0 | 1.3954 rps | p99_blowup |
| internlm-20b | vllm | 2.0 | 1.3271 rps | p99_blowup |
| llama2-70b | orca | 1.0 | 0.7121 rps | p99_blowup |
| llama2-70b | sarathi | 2.0 | 1.2942 rps | p99_blowup |
| llama2-70b | vllm | 8.0 | 0.6308 rps | throughput_plateau |
| llama2-7b | orca | 2.0 | 2.3688 rps | throughput_plateau |
| llama2-7b | sarathi | 5.0 | 5.0074 rps | p99_blowup |
| llama2-7b | vllm | 3.0 | 4.6913 rps | p99_blowup |
| llama3-70b | orca | 1.0 | 0.6778 rps | p99_blowup |
| llama3-70b | sarathi | 2.0 | 1.2598 rps | p99_blowup |
| llama3-70b | vllm | 8.0 | 0.6025 rps | throughput_plateau |
| llama3-8b | orca | 5.0 | 2.4302 rps | throughput_plateau |
| llama3-8b | sarathi | 5.0 | 6.2675 rps | p99_blowup |
| llama3-8b | vllm | 5.0 | 4.9282 rps | p99_blowup |
| phi-2 | orca | 10.0 | 3.1106 rps | throughput_plateau |
| phi-2 | sarathi | 5.0 | 7.4976 rps | p99_blowup |
| phi-2 | vllm | 5.0 | 7.0962 rps | p99_blowup |
| qwen-72b | orca | 2.0 | 0.8405 rps | p99_blowup |
| qwen-72b | sarathi | 2.0 | 1.3561 rps | p99_blowup |
| qwen-72b | vllm | 10.0 | 0.7112 rps | throughput_plateau |

## 2. Pareto Frontier

See `pareto_frontier_{model}.png` plots and `pareto_summary.csv`.

Key finding: Sarathi dominates throughput at medium-to-high load for all models. vLLM achieves competitive or lower p99 at low load for 70B+ models.


## 3. GPU Efficiency

Efficiency = throughput / (gpu_busy_pct / 100). See `gpu_efficiency_heatmap.png`.

Since most combos run at ~100% GPU busy, efficiency roughly equals throughput. Small models (phi-2, llama2-7b) show differentiation where GPU isn't fully saturated.


## 4. Batch Size vs Latency

See `batch_latency_correlation.csv` and `batch_vs_latency_scatter.png`.


## 5. Scheduling Decision Rules

The selector function is implemented in `src/analysis/scheduler_selector.py`.

Algorithm:

1. For each scheduler, interpolate predicted p99 and throughput at target QPS

2. Filter to schedulers meeting the p99 SLA

3. Among feasible schedulers, pick lowest predicted p99

4. Confidence is 'high' if QPS < saturation point, 'low' otherwise


### Recommendation Matrix (p99 SLA = 30s)

| Model | Low (1 QPS) | Medium (5 QPS) | High (15 QPS) |
|-------|-------------|----------------|---------------|
| codellama-34b | sarathi (47.5s) | orca (200.0s) | orca (223.8s) |
| internlm-20b | sarathi (30.3s) | orca (62.7s) | orca (164.8s) |
| llama2-70b | vllm (27.4s) | vllm (27.4s) | vllm (27.5s) |
| llama2-7b | sarathi (7.4s) | orca (2.2s) | orca (0.8s) |
| llama3-70b | vllm (28.8s) | vllm (28.7s) | vllm (28.8s) |
| llama3-8b | orca (5.2s) | orca (2.3s) | orca (2.3s) |
| phi-2 | sarathi (3.7s) | orca (1.3s) | orca (0.4s) |
| qwen-72b | orca (8.3s) | vllm (24.3s) | vllm (24.4s) |

## 6. Model Size Scaling Law

Power law fit (Sarathi): `saturation_qps = 8.0 × params_B^(-0.34)`

- α = 0.34 (theoretical linear scaling would give α ≈ 1.0)

- R² = 0.815

See `model_scaling_law.png`.


## 7. Gap Analysis

What we still don't know:

- **Workload diversity**: All data is from `splitwise_conv` (conversational). Code-gen and summarization workloads have very different prefill/decode ratios and may shift scheduler rankings. (WS2 is generating this data.)

- **Knob sensitivity**: We used default Sarathi chunk_size=512 and vLLM max_tokens_in_batch. Tuning these may improve or change Pareto frontiers. (WS2 includes knob sweeps.)

- **Multi-stage pipeline effects**: Single-model analysis doesn't capture inter-stage dependencies (output tokens → next stage prefill). The orchestration layer (WS4) needs pipeline-aware scheduling.

- **Dynamic workload**: All measurements are at steady-state QPS. Real agentic workloads have bursty, time-varying arrival rates.

- **GPU memory contention**: Sweep data assumes dedicated GPU per model. Multi-tenant scenarios may shift efficiency rankings.
