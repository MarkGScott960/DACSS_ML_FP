"""One place that knows how to build every model class in the lineup.

Used by the tuning loop (``eval.tuning.tune_task``), the locked test (``eval.locked``), the
drop-group refits, the leakage gate and the post-lock analyses, so that every stage fits a
class in exactly the same way.

    LINEAR     ridge (H1 primary), lasso, enet, spline_ridge       glum, warm-started paths
    TREES      rf, lgbm, lgbm_additive, xgb, catboost, ebm         models.trees.TreeModel
    NEURAL     gru                                                  models.gru.GRUModel (5-seed average when final)
    E4         kitchen_sink                                         LightGBM on every V-Dem indicator
    BASELINES  persistence, edi_momentum                            untuned
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

import pandas as pd

from . import grids
from .baselines import EDIMomentum, PersistenceBaseline
from .linear import PenalizedLogit, make_penalized
from .trees import KINDS as TREES, TreeModel, make_tree

LINEAR = ("ridge", "lasso", "enet", "spline_ridge")
NEURAL = ("gru",)
TUNED = LINEAR + TREES + NEURAL + ("kitchen_sink",)
BASELINES = ("persistence", "edi_momentum")
LABEL = {"persistence": "Persistence", "edi_momentum": "EDI momentum", "ridge": "Ridge", "lasso": "Lasso",
         "enet": "Elastic net", "spline_ridge": "Spline ridge", "rf": "Random forest", "lgbm": "LightGBM",
         "lgbm_additive": "LightGBM (depth 1)", "xgb": "XGBoost", "catboost": "CatBoost", "ebm": "EBM",
         "gru": "GRU", "kitchen_sink": "Kitchen-sink LightGBM", "stack": "Stacked ensemble"}

# Shared by the GRU factory: the full feature panel (set by the caller once per session).
_PANEL: dict[str, pd.DataFrame] = {}


def set_panel(feats: pd.DataFrame) -> None:
    """Give the GRU access to every country-year's features (needed to build histories)."""
    _PANEL["feats"] = feats


def populations_for(cfg: dict[str, Any], event: str) -> tuple[str, ...]:
    tp = cfg.get("training_population", {}) or {}
    if tp.get("enabled") and event in set(tp.get("applies_to_events", [])):
        return grids.POPULATIONS
    return (tp.get("breakdown_population", "P3"),)


def design_for(model: str, cfg: dict[str, Any], event: str) -> pd.DataFrame:
    pops = populations_for(cfg, event)
    if model in LINEAR:
        return grids.linear_design(model, pops)
    kind = "lgbm" if model == "kitchen_sink" else model
    d = grids.random_design(kind, pops)
    d["model"] = model
    return d


def _tree_kind(model: str) -> str:
    return "lgbm" if model == "kitchen_sink" else model


def factory_for(model: str, cfg: dict[str, Any], columns: list[str], threads: int = 1) -> Callable[[pd.DataFrame], Callable]:
    """Tuning factory: path group (rows of a design) -> picklable no-argument model constructor."""
    if model in LINEAR:
        return lambda g: partial(make_penalized, cfg, columns, g["alpha"].to_numpy(), float(g["l1_ratio"].iloc[0]),
                                 g["population"].iloc[0] != "P3", model == "spline_ridge")
    if model in NEURAL:
        from .gru import make_gru
        panel = _PANEL["feats"]
        seed = int(cfg["seeds"]["neural"][0])
        return lambda g: partial(make_gru, cfg, columns, g["params"].iloc[0], panel, seed, "cpu", threads)
    return lambda g: partial(make_tree, _tree_kind(model), columns, g["params"].iloc[0], threads)


def make_selected(model: str, cfg: dict[str, Any], columns: list[str], selected: dict[str, Any],
                  n_jobs: int = 1, seeds: list[int] | None = None, device: str = "auto",
                  persistence_cuts=None) -> Callable[[], Any]:
    """No-argument constructor for one fixed configuration (a saved selection's ``selected`` dict).

    ``seeds`` (GRU only): fit once per seed and average the probabilities; default = the five
    neural seeds in the config.
    """
    if model == "persistence":
        return lambda: PersistenceBaseline(persistence_cuts, float(cfg["evaluation"]["persistence_smoothing"]))
    if model == "edi_momentum":
        return lambda: EDIMomentum()
    pop = selected.get("population", "P3")
    if model in LINEAR:
        return lambda: PenalizedLogit(cfg, columns, [float(selected["alpha"])], float(selected["l1_ratio"]),
                                      interactions=pop != "P3", splines=model == "spline_ridge")
    import json
    params = selected["params"]
    params = json.loads(params) if isinstance(params, str) else dict(params)
    if model in NEURAL:
        from .gru import GRUModel, SeedAverage
        panel = _PANEL["feats"]
        sd = list(seeds) if seeds is not None else [int(s) for s in cfg["seeds"]["neural"]]
        return lambda: SeedAverage(lambda s: GRUModel(cfg, columns, params, panel, seed=s, device=device,
                                                      threads=n_jobs), sd)
    return lambda: TreeModel(_tree_kind(model), columns, params, n_jobs=n_jobs)
