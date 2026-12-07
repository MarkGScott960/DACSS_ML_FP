"""Hyperparameter designs for the development tuning (pre-registration section 7; decisions D-21, D-26).

Budget: every model class gets the same number of configurations per task (event x horizon x
feature set): **39**, the largest multiple of 3 within the pre-registered 40, so that the three
training populations get equal shares where they apply.

* Declaration family (populations P1-P3 apply, D-24): 13 penalty settings x 3 populations.
  - ridge   13 alphas (l1_ratio = 0)
  - lasso   13 alphas (l1_ratio = 1)
  - enet    13-point Latin-hypercube design over (alpha, l1_ratio): every alpha level once and
            every l1_ratio level (0.05 .. 0.95) once, paired by a fixed random permutation
* Breakdown (P3 only): 39 penalty settings, same rules on a 39-level alpha grid.

Alpha is glum's penalty (mean deviance / 2 + alpha * penalty); alpha = 1 / (C * n_rows) in
scikit-learn terms. Spacing is always 4 steps per decade.

Alpha ranges per class (decision D-27):
* lasso, enet  10^-1 .. 10^-4: from "nothing selected" (lasso keeps no feature at 10^-1) to
               nearly unpenalised. Fixed before any tuning run (D-26).
* ridge        10^0.5 .. 10^-2.5. The first run used the lasso range; ridge chose its strongest
               value (10^-1) in 5 of 16 tasks with log loss still falling at that edge, because an
               L2 penalty shrinks far less than an L1 penalty at the same alpha. The range was
               shifted by 6 steps (budget unchanged) under the edge rule below.

Edge rule (D-27): after a search, a class whose selected alpha sits at either end of its grid
in any task has its range shifted (same number of points, same spacing) away from that edge and
is searched again. ``edge_selections`` reports the cases; notebook 11 checks it after every run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ALPHA_RANGE = {                       # (strongest, weakest) penalty, log10 scale; D-26, D-27
    "ridge": (0.5, -2.5),
    "lasso": (-1.0, -4.0),
    "enet": (-1.0, -4.0),
    "spline_ridge": (0.5, -2.5),      # same range as ridge (D-29)
}
SEED = 20261019
POPULATIONS = ("P1", "P2", "P3")


def alpha_grid(n: int, model: str = "lasso") -> np.ndarray:
    hi, lo = ALPHA_RANGE[model]
    return np.logspace(hi, lo, n)


def linear_design(model: str, populations: tuple[str, ...]) -> pd.DataFrame:
    """Configurations for one linear model class: columns config_id, model, population, alpha, l1_ratio."""
    n = 39 // len(populations)
    if n * len(populations) != 39:
        raise ValueError("the budget of 39 must divide evenly over the populations")
    a = alpha_grid(n, model)
    if model in ("ridge", "spline_ridge"):
        pts = [(x, 0.0) for x in a]
    elif model == "lasso":
        pts = [(x, 1.0) for x in a]
    elif model == "enet":
        l1 = np.linspace(0.05, 0.95, n)
        perm = np.random.default_rng(SEED + n).permutation(n)
        pts = [(a[i], float(l1[perm[i]])) for i in range(n)]
    else:
        raise ValueError(model)
    rows = [{"model": model, "population": p, "alpha": x, "l1_ratio": r} for p in populations for x, r in pts]
    d = pd.DataFrame(rows)
    d.insert(0, "config_id", range(len(d)))
    return d


def path_groups(design: pd.DataFrame) -> list[pd.DataFrame]:
    """Configurations that can share one warm-started path fit: same population and l1_ratio."""
    return [g for _, g in design.groupby(["population", "l1_ratio"], sort=False)]


def edge_selections(scores: pd.DataFrame) -> bool:
    """True if the selected configuration (row 0 of a ``tuning.score_configs`` table) sits at an end
    of its class's alpha grid (decision D-27, edge rule)."""
    best = scores.iloc[0]
    a = scores["alpha"]
    return bool(np.isclose(best["alpha"], a.max()) or np.isclose(best["alpha"], a.min()))


# ---------------------------------------------------------------------------
# Nonlinear classes (decision D-29; same spaces and seeds as the Check-in 4 notebook)
# ---------------------------------------------------------------------------
# Random search: 13 seeded draws per class crossed with P1/P2/P3 (declarations), or 39 draws on
# P3 (breakdowns). The first 13 of the 39 breakdown draws are the declaration draws.

RANDOM_SEED = 20261009
SEED_OFFSET = {"rf": 1, "lgbm": 2, "lgbm_additive": 2, "xgb": 3, "catboost": 4, "ebm": 5, "gru": 6, "kitchen_sink": 7}


def _loguni(rng, lo, hi):
    return float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))


def draw_params(kind: str, rng: np.random.Generator) -> dict:
    """One random configuration for a nonlinear class."""
    if kind == "rf":
        return {"min_samples_leaf": int(rng.choice([3, 5, 10, 20, 40, 80])),
                "max_features": ["sqrt", 0.2, 0.33, 0.5][rng.integers(4)],
                "max_depth": [None, 4, 8, 12][rng.integers(4)],
                "max_samples": [None, 0.5, 0.8][rng.integers(3)]}
    if kind in ("lgbm", "lgbm_additive", "kitchen_sink"):
        p = {"n_estimators": int(rng.choice([100, 200, 400, 700, 1000])), "learning_rate": _loguni(rng, 0.005, 0.1),
             "num_leaves": int(rng.choice([4, 8, 16, 31])), "max_depth": int(rng.choice([-1, 2, 3, 4, 6])),
             "min_child_samples": int(rng.choice([10, 20, 50, 100, 200])), "subsample": float(rng.uniform(0.5, 1.0)),
             "colsample_bytree": float(rng.uniform(0.3, 1.0)), "reg_lambda": _loguni(rng, 1e-3, 30),
             "reg_alpha": _loguni(rng, 1e-3, 3)}
        if kind == "lgbm_additive":
            p.update(max_depth=1, num_leaves=2)
        return p
    if kind == "xgb":
        return {"n_estimators": int(rng.choice([100, 200, 400, 700, 1000])), "learning_rate": _loguni(rng, 0.005, 0.1),
                "max_depth": int(rng.choice([1, 2, 3, 4, 6])), "min_child_weight": _loguni(rng, 0.05, 10),
                "subsample": float(rng.uniform(0.5, 1.0)), "colsample_bytree": float(rng.uniform(0.3, 1.0)),
                "reg_lambda": _loguni(rng, 1e-2, 30), "reg_alpha": _loguni(rng, 1e-3, 3), "gamma": _loguni(rng, 1e-3, 1)}
    if kind == "catboost":
        return {"iterations": int(rng.choice([200, 400, 700, 1000])), "learning_rate": _loguni(rng, 0.01, 0.1),
                "depth": int(rng.choice([2, 3, 4, 5, 6])), "l2_leaf_reg": _loguni(rng, 1, 50),
                "random_strength": _loguni(rng, 0.1, 10), "subsample": float(rng.uniform(0.5, 1.0))}
    if kind == "ebm":
        return {"interactions": int(rng.choice([0, 0, 3, 5, 10])), "max_bins": int(rng.choice([32, 64, 128, 256])),
                "learning_rate": _loguni(rng, 0.005, 0.05), "max_rounds": int(rng.choice([1000, 2500, 5000])),
                "min_samples_leaf": int(rng.choice([2, 4, 8, 16])), "max_leaves": int(rng.choice([2, 3]))}
    if kind == "gru":
        return {"hidden": int(rng.choice([8, 16, 32, 64])), "layers": int(rng.choice([1, 1, 2])),
                "dropout": float(rng.choice([0.0, 0.1, 0.25, 0.4])), "lr": _loguni(rng, 3e-4, 1e-2),
                "weight_decay": _loguni(rng, 1e-6, 1e-2), "epochs": int(rng.choice([10, 20, 40, 60])),
                "batch_size": int(rng.choice([64, 128, 256])), "window": int(rng.choice([3, 5, 8, 10]))}
    raise ValueError(kind)


def random_design(kind: str, populations: tuple[str, ...]) -> pd.DataFrame:
    """Configurations for one nonlinear class: columns config_id, model, population, draw, params (dict)."""
    n = 39 // len(populations)
    if n * len(populations) != 39:
        raise ValueError("the budget of 39 must divide evenly over the populations")
    rng = np.random.default_rng(RANDOM_SEED + SEED_OFFSET[kind])
    draws = [draw_params(kind, rng) for _ in range(n)]
    rows = [{"model": kind, "population": p, "draw": i, "params": d} for p in populations for i, d in enumerate(draws)]
    d = pd.DataFrame(rows)
    d.insert(0, "config_id", range(len(d)))
    return d


def single_groups(design: pd.DataFrame) -> list[pd.DataFrame]:
    """One job per configuration (models that cannot share a path)."""
    return [design.iloc[[i]] for i in range(len(design))]
