"""
Queueing-theoretic model of a 3-stage LLM pipeline on a shared GPU.

Two models:
  1. Jackson network: treats each pipeline stage as an independent M/M/1 queue.
     Ignores the shared-GPU reality — each stage has its own "virtual server" with
     service rate μ_i derived from A100 profiling data.
  2. M/G/1 single-server: all three stages share a single FIFO server (the GPU).
     Arrival rate = 3λ (each pipeline injects one request per stage).
     Service time distribution is a 3-point mixture of the per-stage service times.
     Uses the Pollaczek–Khinchine mean-value formula.

Both models use *isolated* (batch-size-1) service times from Vidur's profiling CSVs.
This deliberately ignores GPU batching so the validation can quantify how much
batching improves over the queueing-theoretic prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


NUM_LAYERS = 32  # Llama-3-8B transformer layers

# Pipeline stages: (name, prefill_tokens, decode_tokens)
STAGES = [
    ("Planner", 500, 200),
    ("Retriever", 800, 100),
    ("Responder", 1200, 500),
]

# Default path to Vidur profiling data (relative to project root)
_DEFAULT_PROFILING_DIR = Path("vidur/data/profiling/compute/a100/meta-llama/Meta-Llama-3-8B")


@dataclass
class StageParams:
    name: str
    prefill_tokens: int
    decode_tokens: int
    service_time_s: float  # seconds, isolated (batch-size-1)
    mu: float              # service rate = 1 / service_time


def _load_mlp(profiling_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(profiling_dir / "mlp.csv")
    return df[df["num_tensor_parallel_workers"] == 1].copy()


def _load_attention(profiling_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(profiling_dir / "attention.csv")
    return df[df["num_tensor_parallel_workers"] == 1].copy()


def _nearest_row(df: pd.DataFrame, col: str, target: int) -> pd.Series:
    idx = (df[col] - target).abs().idxmin()
    return df.loc[idx]


def _mlp_median_cols() -> list[str]:
    """Column names for the per-layer kernel medians in the MLP CSV."""
    return [
        "time_stats.input_layernorm.median",
        "time_stats.attn_pre_proj.median",
        "time_stats.attn_rope.median",
        "time_stats.attn_post_proj.median",
        "time_stats.post_attention_layernorm.median",
        "time_stats.mlp_up_proj.median",
        "time_stats.mlp_act.median",
        "time_stats.mlp_down_proj.median",
        "time_stats.add.median",
    ]


def compute_service_time_ms(
    mlp_df: pd.DataFrame,
    attn_df: pd.DataFrame,
    prefill_tokens: int,
    decode_tokens: int,
) -> float:
    """Compute total service time in milliseconds for one request (batch-size-1).

    Service time = prefill_forward_pass + decode_tokens × per_step_decode_time.
    Each forward pass = emb (once) + NUM_LAYERS × (MLP kernels + attention kernel).
    """
    per_layer_cols = _mlp_median_cols()

    # --- Prefill forward pass ---
    pf_mlp = _nearest_row(mlp_df, "num_tokens", prefill_tokens)
    pf_per_layer_ms = sum(pf_mlp[c] for c in per_layer_cols)
    pf_emb_ms = pf_mlp["time_stats.emb.median"]

    # Attention prefill kernel (batch_size=1, kv_cache_size=0, is_prefill=True)
    pf_attn_df = attn_df[(attn_df["is_prefill"] == True) & (attn_df["batch_size"] == 1)
                         & (attn_df["kv_cache_size"] == 0)]
    if len(pf_attn_df) == 0:
        pf_attn_df = attn_df[(attn_df["is_prefill"] == True) & (attn_df["batch_size"] == 1)]
    pf_attn = _nearest_row(pf_attn_df, "prefill_chunk_size", prefill_tokens)
    pf_attn_per_layer_ms = (pf_attn["time_stats.attn_prefill.median"]
                            + pf_attn["time_stats.attn_kv_cache_save.median"])

    prefill_ms = pf_emb_ms + NUM_LAYERS * (pf_per_layer_ms + pf_attn_per_layer_ms)

    # --- Decode steps ---
    dc_mlp = _nearest_row(mlp_df, "num_tokens", 1)
    dc_per_layer_ms = sum(dc_mlp[c] for c in per_layer_cols)
    dc_emb_ms = dc_mlp["time_stats.emb.median"]

    # Attention decode: use average kv_cache_size over decode steps
    # KV cache starts at prefill_tokens and grows to prefill_tokens + decode_tokens
    avg_kv = prefill_tokens + decode_tokens // 2
    dc_attn_df = attn_df[(attn_df["is_prefill"] == False) & (attn_df["batch_size"] == 1)]
    dc_attn = _nearest_row(dc_attn_df, "kv_cache_size", avg_kv)
    dc_attn_per_layer_ms = (dc_attn["time_stats.attn_decode.median"]
                            + dc_attn["time_stats.attn_kv_cache_save.median"])

    per_step_ms = dc_emb_ms + NUM_LAYERS * (dc_per_layer_ms + dc_attn_per_layer_ms)
    decode_ms = decode_tokens * per_step_ms

    return prefill_ms + decode_ms


class PipelineQueueModel:
    """Queueing model for a 3-stage LLM pipeline on a single GPU."""

    def __init__(self, profiling_dir: str | Path | None = None):
        if profiling_dir is None:
            profiling_dir = _DEFAULT_PROFILING_DIR
        profiling_dir = Path(profiling_dir)

        mlp_df = _load_mlp(profiling_dir)
        attn_df = _load_attention(profiling_dir)

        self.stages: list[StageParams] = []
        for name, pf_tok, dc_tok in STAGES:
            svc_ms = compute_service_time_ms(mlp_df, attn_df, pf_tok, dc_tok)
            svc_s = svc_ms / 1000.0
            self.stages.append(StageParams(
                name=name,
                prefill_tokens=pf_tok,
                decode_tokens=dc_tok,
                service_time_s=svc_s,
                mu=1.0 / svc_s,
            ))

        # Pre-compute M/G/1 moments (service time is a 3-point mixture)
        svc = [s.service_time_s for s in self.stages]
        self._E_S = np.mean(svc)
        self._E_S2 = np.mean([s ** 2 for s in svc])
        self._sum_S = sum(svc)

    # ------------------------------------------------------------------
    # Jackson network (independent M/M/1 per stage)
    # ------------------------------------------------------------------

    def jackson_predict(self, lam: float) -> dict:
        """Predict per-stage and total latency using the Jackson network model.

        Returns dict with per-stage utilization ρ_i, sojourn W_i, queue length L_i,
        and total pipeline latency W_jackson = ΣW_i.
        Returns inf for unstable queues (ρ_i ≥ 1).
        """
        result: dict = {}
        W_total = 0.0
        for i, s in enumerate(self.stages, 1):
            rho = lam / s.mu
            if rho >= 1:
                W_i = float("inf")
                L_i = float("inf")
            else:
                W_i = 1.0 / (s.mu - lam)  # mean sojourn time (M/M/1)
                L_i = rho / (1.0 - rho)
            result[f"rho_{i}"] = rho
            result[f"W{i}"] = W_i
            result[f"L{i}"] = L_i
            W_total += W_i
        result["W_jackson"] = W_total
        return result

    # ------------------------------------------------------------------
    # M/G/1 single-server (shared GPU)
    # ------------------------------------------------------------------

    def mg1_predict(self, lam: float) -> dict:
        """Predict pipeline latency using the M/G/1 single-server model.

        The GPU is a single FIFO server with arrival rate Λ = 3λ.
        Service time distribution is a uniform mixture of the 3 stage service times.
        Uses Pollaczek–Khinchine mean-value formula for Wq.
        Pipeline latency = 3×Wq + ΣS_i  (three sequential requests each waiting Wq).
        """
        big_lam = 3.0 * lam  # total request arrival rate
        rho = big_lam * self._E_S

        if rho >= 1:
            return {"rho_total": rho, "Wq": float("inf"), "W_mg1": float("inf")}

        # Pollaczek-Khinchine: Wq = λ·E[S²] / (2·(1-ρ))
        Wq = (big_lam * self._E_S2) / (2.0 * (1.0 - rho))

        # Pipeline latency: each of 3 requests waits Wq then gets served S_i
        W_mg1 = 3.0 * Wq + self._sum_S

        return {"rho_total": rho, "Wq": Wq, "W_mg1": W_mg1}

    # ------------------------------------------------------------------
    # Combined predictions over a QPS range
    # ------------------------------------------------------------------

    def predict_range(self, qps_values: list[float] | np.ndarray) -> pd.DataFrame:
        """Predict metrics for a range of pipeline QPS values.

        Returns DataFrame with columns:
          qps, rho_1, rho_2, rho_3, W1, W2, W3, W_jackson, W_mg1, throughput_predicted
        """
        rows = []
        for lam in qps_values:
            j = self.jackson_predict(lam)
            m = self.mg1_predict(lam)
            rows.append({
                "qps": lam,
                "rho_1": j["rho_1"],
                "rho_2": j["rho_2"],
                "rho_3": j["rho_3"],
                "W1": j["W1"],
                "W2": j["W2"],
                "W3": j["W3"],
                "W_jackson": j["W_jackson"],
                "W_mg1": m["W_mg1"],
                "rho_mg1": m["rho_total"],
                "throughput_predicted": min(s.mu for s in self.stages),
            })
        return pd.DataFrame(rows)

    def bottleneck_stage(self) -> str:
        """Return the name of the bottleneck stage (lowest μ)."""
        return min(self.stages, key=lambda s: s.mu).name

    def saturation_qps(self) -> float:
        """Pipeline QPS at which the bottleneck stage reaches ρ=1 (Jackson)."""
        return min(s.mu for s in self.stages)

    def saturation_qps_mg1(self) -> float:
        """Pipeline QPS at which the M/G/1 server reaches ρ=1."""
        # ρ = 3λ·E[S] = 1  ⟹  λ = 1/(3·E[S])
        return 1.0 / (3.0 * self._E_S)

    def summary(self) -> str:
        lines = ["Pipeline Queueing Model Summary", "=" * 40]
        for s in self.stages:
            lines.append(
                f"  {s.name}: prefill={s.prefill_tokens}, decode={s.decode_tokens}, "
                f"service_time={s.service_time_s:.4f}s, μ={s.mu:.4f} req/s"
            )
        lines.append(f"  E[S] = {self._E_S:.4f}s  E[S²] = {self._E_S2:.4f}s²")
        lines.append(f"  Bottleneck: {self.bottleneck_stage()}")
        lines.append(f"  Saturation (Jackson): {self.saturation_qps():.4f} pipeline QPS")
        lines.append(f"  Saturation (M/G/1):   {self.saturation_qps_mg1():.4f} pipeline QPS")
        return "\n".join(lines)


if __name__ == "__main__":
    model = PipelineQueueModel()
    print(model.summary())
    print()

    qps_values = [0.01, 0.05, 0.1, 0.15, 0.18, 0.5, 1.0, 2.0, 5.0]
    df = model.predict_range(qps_values)
    print(df.to_string(index=False))
