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
    if model == "ridge":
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
