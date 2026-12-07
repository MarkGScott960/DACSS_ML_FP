"""Leakage gate (plan 7.3 step 6): run on development folds only, before the code freeze.

Four checks; the gate passes only if all pass. Results go to ``results/dev/leakage_gate.json``,
which the locked-test notebook requires.

1. **Label-permutation placebo.** Training labels are permuted (within each fold's training
   set, preserving the base rate) and the selected configuration is refit and scored against
   the real validation labels, ``reps`` times. Pass (D-38): the placebo **median** PR-AUC / base
   rate is below 2, the real model's ratio exceeds the placebo's 95th percentile, and the
   placebo's mean log loss is worse than the real model's. (D-35 used the placebo *mean*; with
   17 scored events the ratio is heavy-tailed, so the mean is dominated by a few lucky draws.)
2. **Planted leak.** A feature equal to the row's own future label plus noise is added. Pass
   (D-38) if the leaky model's pooled log loss beats the real model's with a paired
   country-clustered 95% interval excluding 0: a real leak would be visible in the scores, so a
   clean result is informative. (D-35 asked for a 3x PR-AUC ratio, a bar whose difficulty
   depends on the noise level chosen for the leak.)
3. **Feature truncation.** Every feature set (clean, full, kitchen sink) is rebuilt on the panel
   truncated at year T; every row <= T must be identical (no feature reads a later year).
4. **Split arithmetic.** For every development fold and every locked origin, the latest training
   origin plus k plus the maturity lag is earlier than the first scored origin (no training
   label window overlaps the scored period).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from . import metrics as M
from .harness import DevData, run_dev
from .splits import dev_folds, event_lag, locked_folds


class PermutedLabels:
    """Wraps a model: fit on permuted labels (placebo)."""

    def __init__(self, make_model: Callable, seed: int):
        self.make_model, self.seed = make_model, seed

    def fit(self, X, y):
        y = np.random.default_rng(self.seed).permutation(np.asarray(y, int))
        self.m_ = self.make_model().fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X)


def placebo(make_model: Callable, data: DevData, event: str, k: int, population: str, reps: int = 20,
            seed: int = 0) -> pd.DataFrame:
    rows = []
    for r in range(reps):
        p = run_dev(lambda r=r: PermutedLabels(make_model, seed + r), data, event, k, population)
        rows.append({"rep": r, "ap_ratio": M.ap_ratio(p.y, p.p), "log_loss": M.log_loss(p.y, p.p),
                     "roc_auc": M.roc_auc(p.y, p.p)})
    return pd.DataFrame(rows)


def planted_leak(make_model_with: Callable[[list[str], dict], Callable], columns: list[str], data: DevData, event: str,
                 k: int, population: str, noise: float = 0.5, seed: int = 0) -> dict[str, float]:
    """Add 'planted_leak' = own label + N(0, noise) to every labelled row of this task; refit; score."""
    lab = data.labels
    task = lab[(lab["event"].isin([event, data.cfg.get("training_population", {}).get("event", "declaration_any")]))
               & (lab["k"] == k)][["country_id", "year", "y"]]
    task = task.groupby(["country_id", "year"], as_index=False)["y"].max()
    rng = np.random.default_rng(seed)
    task["planted_leak"] = task["y"] + rng.normal(0, noise, len(task))
    import copy

    cfg_leak = copy.deepcopy(data.cfg)            # the planted column needs a feature group for preprocessing
    cfg_leak["features"]["groups"]["planted"] = {"set": "clean", "role": "context", "in_edi": False, "vars": ["planted_leak"]}
    feats0 = data.feats
    try:
        data.feats = feats0.merge(task[["country_id", "year", "planted_leak"]], on=["country_id", "year"], how="left")
        p = run_dev(make_model_with(columns + ["planted_leak"], cfg_leak), data, event, k, population)
    finally:
        data.feats = feats0
    return {"ap_ratio": M.ap_ratio(p.y, p.p), "log_loss": M.log_loss(p.y, p.p), "preds": p}


def truncation_check(build: Callable[[pd.DataFrame], pd.DataFrame], panel: pd.DataFrame, years: list[int]) -> dict[int, int]:
    """Number of differing cells in rows <= T when features are built on the panel cut at T."""
    full = build(panel).sort_values(["country_id", "year"]).reset_index(drop=True)
    out = {}
    for T in years:
        cut = build(panel[panel["year"] <= T]).sort_values(["country_id", "year"]).reset_index(drop=True)
        ref = full[full["year"] <= T].reset_index(drop=True)
        cols = [c for c in cut.columns if c in ref.columns]
        a, b = cut[cols].to_numpy(float), ref[cols].to_numpy(float)
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        out[int(T)] = int((~same).sum()) + abs(len(cut) - len(ref))
    return out


def split_arithmetic(cfg: dict[str, Any], events: list[str], horizons: list[int]) -> list[dict[str, Any]]:
    """Every fold whose training label window could reach its scored period (should be empty)."""
    bad = []
    for ev in events:
        lag = event_lag(cfg, ev)
        for k in horizons:
            for f in dev_folds(cfg, k, ev) + locked_folds(cfg, k, ev, "annual") + locked_folds(cfg, k, ev, "frozen"):
                if f.train_last_origin + k + lag >= f.eval_first_origin:
                    bad.append({"event": ev, "k": k, "fold": f.name, "train_last": f.train_last_origin})
    return bad
