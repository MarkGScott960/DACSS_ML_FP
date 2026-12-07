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
    if "params" in sc:
        sc["params"] = sc["params"].map(lambda d: d if isinstance(d, str) else json.dumps(d, default=str))
    sc["_pop"] = sc["population"].map(POP_ORDER)
    sc["_ll"] = sc["log_loss"].round(9)
    if "alpha" in sc:
        sc = sc.sort_values(["_ll", "alpha", "_pop"], ascending=[True, False, True])
    else:                                             # random designs: ties -> smaller population, then draw order
        sc = sc.sort_values(["_ll", "_pop", "config_id"], ascending=[True, True, True])
    return sc.drop(columns=["_pop", "_ll"]).reset_index(drop=True)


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


def selected_params(record: dict[str, Any]) -> dict[str, Any]:
    """Hyperparameters of a saved selection (random-search classes store them as JSON)."""
    sel = record["selected"]
    if "params" in sel and isinstance(sel["params"], str):
        return json.loads(sel["params"])
    return {k: sel[k] for k in ("alpha", "l1_ratio") if k in sel}


def is_selected(paths: Paths, model: str, feature_set: str, event: str, k: int) -> bool:
    return (paths.results / "dev" / "selected" / f"{selected_name(model, feature_set, event, k)}.json").is_file()


def tune_task(model: str, feature_set: str, event: str, k: int, data: DevData, columns: list[str],
              paths: Paths, n_jobs: int = -1, verbose: int = 0, save_all: bool = False,
              model_threads: int = 1) -> pd.DataFrame:
    """Search one model class on one task, save the table, the selection and the selected predictions.

    Works for every class in ``models.registry.TUNED`` (linear classes share warm-started paths;
    random-search classes run one job per configuration). With ``save_all`` the out-of-fold
    predictions of every configuration are kept too (used by the stacked ensemble's diagnostics).
    """
    from ..models import grids
    from ..models.registry import design_for, factory_for
    from .harness import pred_name, save_preds

    design = design_for(model, data.cfg, event)
    groups = grids.path_groups(design) if "alpha" in design else grids.single_groups(design)
    # Never start more workers than there are jobs: joblib gives each worker cpu_count // n_workers threads for
    # the numerical libraries, so a linear class with 3 path groups gets 3 well-threaded workers instead of
    # 3 single-threaded ones (spline ridge on P1 was otherwise ~5x slower than in the Check-in 4 notebook).
    import os
    cores = os.cpu_count() or 1
    want = cores if n_jobs is None or n_jobs < 0 else int(n_jobs)
    n_workers = max(1, min(want, len(groups)))
    preds = run_design(design, groups, factory_for(model, data.cfg, columns, model_threads), data, event, k,
                       n_jobs=n_workers, verbose=verbose)
    scores = score_configs(preds, design)
    best = scores.iloc[0]
    save_selection(paths, model, feature_set, event, k, scores, n_features=len(columns))
    meta = {"params": best["params"]} if "params" in best else {"alpha": best["alpha"], "l1_ratio": best["l1_ratio"]}
    save_preds(preds[preds["config_id"] == best["config_id"]], paths,
               pred_name(model, feature_set, event, k, best["population"]), **meta)
    if save_all:
        save_preds(preds, paths, pred_name(model, feature_set, event, k, "ALL"))
    return scores
