"""Load and index sweep_summary.csv for fast lookups."""

from __future__ import annotations

import pandas as pd


class SweepData:
    """Indexed view of sweep results for (model, scheduler, qps) queries."""

    def __init__(self, csv_path: str) -> None:
        self.df = pd.read_csv(csv_path)
        # Build a lookup index keyed by (model, scheduler)
        self._groups: dict[tuple[str, str], pd.DataFrame] = {}
        for (model, sched), grp in self.df.groupby(["model", "scheduler"]):
            self._groups[(model, sched)] = grp.sort_values("qps").reset_index(
                drop=True
            )

    @property
    def models(self) -> list[str]:
        return sorted(self.df["model"].unique())

    @property
    def schedulers(self) -> list[str]:
        return sorted(self.df["scheduler"].unique())

    def get_series(self, model: str, scheduler: str) -> pd.DataFrame | None:
        """Return the QPS-sorted rows for a (model, scheduler) pair."""
        return self._groups.get((model, scheduler))

    def get_qps_values(self, model: str, scheduler: str) -> list[float]:
        series = self.get_series(model, scheduler)
        if series is None:
            return []
        return series["qps"].tolist()

    def get_metric(
        self, model: str, scheduler: str, metric: str
    ) -> tuple[list[float], list[float]]:
        """Return (qps_list, metric_list) for a (model, scheduler) pair."""
        series = self.get_series(model, scheduler)
        if series is None:
            return [], []
        return series["qps"].tolist(), series[metric].tolist()
