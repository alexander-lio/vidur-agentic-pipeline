# Vidur Terminology

## Request
One complete LLM inference job. The atomic unit everything is built around.
- `num_prefill_tokens` — number of tokens in the input prompt (the "read" phase)
- `num_decode_tokens` — number of tokens the model generates (the "write" phase, one token at a time)
- `arrived_at` — simulated timestamp (seconds) when the request enters the queue
- Prefill is a single parallel GPU operation; decode is sequential, one step per token

## QPS (Queries Per Second)
How many requests arrive per second on average. Arrivals follow a **Poisson process**
— inter-arrival gaps are exponentially distributed, so requests are bursty even at a
fixed average rate. At QPS=2 the average gap is 0.5s, but individual gaps vary widely.

## Batch
The set of requests the scheduler groups together for a single GPU kernel execution.
- Larger batches = better GPU utilization but higher per-request latency
- Sarathi caps batches by *token count* (chunk_size); vLLM caps by max_tokens_in_batch;
  Orca has no cap (unbounded, which causes instability at high QPS)
- `mean_batch_size` in the metrics = average number of requests per GPU step

## Token
The basic unit of text (roughly 0.75 English words). There are two token phases:
- **Prefill**: all input tokens processed in one parallel GPU pass → fast
- **Decode**: one output token generated per GPU step → slow, proportional to decode length

## Prefill/Decode Ratio (pd_ratio)
`num_prefill_tokens / num_decode_tokens`. Determines workload character:
- ~8–10  → conversational (chat)
- ~480   → code generation (huge prompt, tiny output)
- ~70    → summarization (large document, medium summary)

## Workload
Defined by a trace file (token distribution) and arrival pattern (QPS).
The trace file gives the joint distribution of (prefill_tokens, decode_tokens) per request.
- `splitwise_conv.csv`     — conversational AI, mean prefill=374, mean decode=44 tokens
- `splitwise_code.csv`     — code generation, mean prefill=4808, mean decode=10 tokens
- `arxiv_summarization...` — paper summarization, mean prefill=3772, mean decode=54 tokens

## Scheduler
The component that decides which requests to batch and when to run them on the GPU.
Three schedulers are profiled:
- **Sarathi** — chunked prefill: breaks large prefills into fixed-size chunks (chunk_size),
  interleaves prefill and decode in the same batch. Best throughput overall.
- **vLLM**    — continuous batching with a token budget (max_tokens_in_batch). Stable
  p99 at low load; throughput ceiling lower than Sarathi.
- **Orca**    — iteration-level scheduling, no token cap. Unstable at high QPS due to
  unbounded batch growth.

## Saturation QPS
The QPS at which throughput stops increasing and latency starts growing unboundedly.
Approximated as the QPS where p99 latency exceeds 2× its low-load value.
Formula from sweep data: `sat_qps ≈ 8.0 × model_size_B^(-0.34)`.

## Agentic Pipeline
A directed acyclic graph (DAG) of LLM calls where the output of one stage becomes
the input of the next. Modeled as `AgentNode` objects linked by parent/child edges.
- **Linear chain**: Planner → Retriever → Responder (each waits for the previous)
- **Diamond (fan-out/fan-in)**: Root → {Branch A, Branch B} → Sink
  The sink only fires when ALL parents complete (fan-in synchronization).

## Monkey Patch
Runtime modification of Vidur's `BatchEndEvent.handle_event()` without changing Vidur's
source code. When a request completes, the patched code checks the request-to-node
registry and injects the next agent's request as a `RequestArrivalEvent` into Vidur's
event queue. This is how multi-stage pipeline sequencing is implemented.

## Tensor Parallel Size (TP)
How many GPUs the model is split across in simulation. Used when the model is too large
to fit on one GPU. In the sweep: TP=1 for ≤34B models, TP=2 for 70B, TP=4 for 72B.

## TTFT (Time To First Token)
Time from request arrival to the first generated output token. Dominated by prefill
latency and queue wait time. Directly felt by users as response lag.

## E2E Latency
Total time from request arrival to the last generated token. Equal to TTFT plus
decode time (num_decode_tokens × per-step decode latency).

## GPU Duty Cycle (gpu_busy_pct)
Fraction of simulation wall time the GPU was actively executing a kernel. Low values
indicate the scheduler is leaving the GPU idle between batches.
