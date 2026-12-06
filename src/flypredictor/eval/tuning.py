"""Hyperparameter search on the development folds (pre-registration section 7; D-21, D-26).

For one model class and one task (event x horizon x feature set):

1. every configuration of the design (``models.grids``) is run through ``harness.run_dev``;
   configurations that share a population and l1_ratio are fitted as one warm-started path;
2. each configuration is scored by its **pooled out-of-fold log loss** on the recalibrated
   predictions (the pre-registered tuning objective);
3. the configuration with the lowest log loss is selected. Ties (equal to 1e-9) go to the
   stronger penalty, then the smaller population.

Jobs run in parallel with joblib (one job = one path group x task). The selected
configuration is written to ``results/dev/selected/`` (not ``config/``, which is frozen by the
``prereg-v1`` tag and checked by the lockbox).
"""

from __future__ import annotations

import json
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..paths import Paths
from . import metrics as M
from .harness import DevData, run_dev

POP_ORDER = {"P3": 0, "P2": 1, "P1": 2}


def _job(make_model: Callable, data: DevData, event: str, k: int, population: str, config_ids: list[int]) -> pd.DataFrame:
    return run_dev(make_model, data, event, k, population=population, config_ids=config_ids)


def run_design(design: pd.DataFrame, groups: list[pd.DataFrame], factory: Callable[[pd.DataFrame], Callable],
               data: DevData, event: str, k: int, n_jobs: int = -1, verbose: int = 0) -> pd.DataFrame:
    """Out-of-fold predictions for every configuration in ``design`` (long, with config_id)."""
    jobs = [delayed(_job)(factory(g), data, event, k, g["population"].iloc[0], g["config_id"].tolist()) for g in groups]
    parts = Parallel(n_jobs=n_jobs, verbose=verbose)(jobs)
    preds = pd.concat(parts, ignore_index=True)
    if set(preds["config_id"]) != set(design["config_id"]):
        raise RuntimeError("some configurations produced no predictions")
    return preds


def score_configs(preds: pd.DataFrame, design: pd.DataFrame) -> pd.DataFrame:
    """Pooled out-of-fold metrics per configuration, sorted best first (lowest log loss)."""
    rows = []
    for cid, g in preds.groupby("config_id"):
        y, p = g["y"].to_numpy(int), g["p"].to_numpy()
        rows.append({"config_id": cid, "rows": len(g), "positives": int(y.sum()),
                     "log_loss": M.log_loss(y, p), "brier": M.brier(y, p),
                     "ap_ratio": M.ap_ratio(y, p), "roc_auc": M.roc_auc(y, p),
                     "log_loss_raw": M.log_loss(y, g["p_raw"].to_numpy())})
    sc = design.merge(pd.DataFrame(rows), on="config_id", how="left")
    sc["_pop"] = sc["population"].map(POP_ORDER)
    sc["_ll"] = sc["log_loss"].round(9)
    sc = sc.sort_values(["_ll", "alpha", "_pop"], ascending=[True, False, True]).drop(columns=["_pop", "_ll"])
    return sc.reset_index(drop=True)


def selected_name(model: str, feature_set: str, event: str, k: int) -> str:
    return f"{model}__{feature_set}__{event}__k{k}"


def save_selection(paths: Paths, model: str, feature_set: str, event: str, k: int, scores: pd.DataFrame,
                   **meta: Any) -> Path:
    """Write the full search table (CSV) and the chosen configuration (JSON)."""
    name = selected_name(model, feature_set, event, k)
    tdir, sdir = paths.results / "dev" / "tuning", paths.results / "dev" / "selected"
    tdir.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(tdir / f"{name}.csv", index=False)
    best = scores.iloc[0].to_dict()
    best = {k_: (v.item() if hasattr(v, "item") else v) for k_, v in best.items()}
    record = {"model": model, "feature_set": feature_set, "event": event, "k": int(k), "selected": best,
              "n_configs": int(len(scores)), "objective": "pooled out-of-fold log loss (recalibrated)",
              "time": time.strftime("%Y-%m-%d %H:%M:%S"), **meta}
    f = sdir / f"{name}.json"
    f.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return f


def load_selection(paths: Paths, model: str, feature_set: str, event: str, k: int) -> dict[str, Any]:
    f = paths.results / "dev" / "selected" / f"{selected_name(model, feature_set, event, k)}.json"
    return json.loads(f.read_text(encoding="utf-8"))
