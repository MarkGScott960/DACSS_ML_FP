"""Tree ensembles and the Explainable Boosting Machine (decision D-29; ported from the Check-in 4 notebook).

One wrapper, ``TreeModel``, for every nonlinear class in the lineup:

    rf              random forest (scikit-learn), 300 trees
    lgbm            LightGBM, free depth
    lgbm_additive   LightGBM with depth-1 trees (an additive model: the interaction test D3)
    xgb             XGBoost (hist)
    catboost        CatBoost (ordered boosting, symmetric trees, Bernoulli bootstrap)
    ebm             Explainable Boosting Machine (interpret), outer_bags = 4

Inputs are the raw engineered features (no imputation: every class handles missing values
natively) plus two regime-group indicators (electoral autocracy, closed autocracy; decision
D-24). Both indicators are 0 on every scored row, so they only matter when the training
population is P1 or P2. No class reweighting (plan 6.5).

``n_jobs`` is the number of threads inside one fit. The tuning loop runs many fits in
parallel, so it passes ``n_jobs = 1``; a single refit (locked test, risk map) can use more.
The random seed is fixed (``SEED``), matching the Check-in 4 notebook.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

SEED = 20261009
GROUPS_NONDEM = ("electoral_autocracy", "closed_autocracy")
KINDS = ("rf", "lgbm", "lgbm_additive", "xgb", "catboost", "ebm")
REQUIRES = {"rf": "sklearn", "lgbm": "lightgbm", "lgbm_additive": "lightgbm", "xgb": "xgboost",
            "catboost": "catboost", "ebm": "interpret"}


def group_indicators(X: pd.DataFrame) -> np.ndarray:
    if "pop_group" not in X:
        return np.zeros((len(X), len(GROUPS_NONDEM)))
    pg = X["pop_group"].astype(str).to_numpy()
    return np.column_stack([(pg == g).astype(float) for g in GROUPS_NONDEM])


class TreeModel:
    """Common fit / predict_proba interface for the tree ensembles and the EBM."""

    def __init__(self, kind: str, columns: list[str], params: dict[str, Any], n_jobs: int = 1, seed: int = SEED):
        if kind not in KINDS:
            raise ValueError(f"unknown tree model {kind!r}")
        self.kind, self.columns, self.params = kind, list(columns), dict(params)
        self.n_jobs, self.seed = int(n_jobs), int(seed)

    @property
    def input_names(self) -> list[str]:
        return self.columns + ["grp_ea", "grp_ca"]

    def _X(self, X: pd.DataFrame) -> np.ndarray:
        return np.hstack([X[self.columns].to_numpy(float), group_indicators(X)])

    def _make(self):
        p, nj, seed = self.params, self.n_jobs, self.seed
        if self.kind == "rf":
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(n_estimators=300, n_jobs=nj, random_state=seed, **p)
        if self.kind in ("lgbm", "lgbm_additive"):
            import lightgbm as lgb
            return lgb.LGBMClassifier(objective="binary", subsample_freq=1, n_jobs=nj, random_state=seed, verbose=-1, **p)
        if self.kind == "xgb":
            import xgboost as xgb
            return xgb.XGBClassifier(objective="binary:logistic", tree_method="hist", n_jobs=nj, random_state=seed,
                                     verbosity=0, **p)
        if self.kind == "catboost":
            from catboost import CatBoostClassifier
            return CatBoostClassifier(loss_function="Logloss", bootstrap_type="Bernoulli", thread_count=nj,
                                      random_seed=seed, verbose=0, allow_writing_files=False, **p)
        from interpret.glassbox import ExplainableBoostingClassifier
        return ExplainableBoostingClassifier(outer_bags=4, inner_bags=0, n_jobs=nj, random_state=seed,
                                             feature_names=self.input_names, **p)

    def fit(self, X: pd.DataFrame, y) -> "TreeModel":
        A, y = self._X(X), np.asarray(y, int)
        self.m_ = self._make()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.m_.fit(A, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.m_.predict_proba(self._X(X))[:, 1]


def make_tree(kind: str, columns: list[str], params: dict[str, Any], n_jobs: int = 1) -> TreeModel:
    """Module-level factory (picklable for parallel workers)."""
    return TreeModel(kind, columns, params, n_jobs=n_jobs)
