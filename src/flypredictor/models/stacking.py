"""Stacked ensemble (exploratory E5; plan 6.2, item 7).

A logistic meta-learner over the base models' recalibrated predictions, on the logit scale:

    logit P(event) = b0 + sum_m b_m * logit(p_m)

fit on the **development out-of-fold predictions only**. Development scores of the stack itself
come from leave-one-block-out cross-fitting (the meta-learner for block b is fit on the other
six blocks), so they are honest out-of-sample numbers. The meta-learner used on the locked
window is fit once on all seven blocks and is never refit on locked labels.

Implementation choices (open to override): L2 penalty with C = 1 on standardised logits, no
intercept constraints, no non-negativity constraint (weights are reported, so a negative
weight is visible). Base sets keep the clean/full separation: a clean stack only combines
clean-set models, so no EDI information enters it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class StackedEnsemble:
    def __init__(self, base: list[str], C: float = 1.0):
        self.base, self.C = list(base), float(C)

    def fit(self, wide: pd.DataFrame, y) -> "StackedEnsemble":
        Z = _logit(wide[self.base].to_numpy(float))
        self.mu_, sd = Z.mean(0), Z.std(0)
        self.sd_ = np.where(sd > 0, sd, 1.0)
        self.m_ = LogisticRegression(C=self.C, max_iter=5000).fit((Z - self.mu_) / self.sd_, np.asarray(y, int))
        return self

    def predict_proba(self, wide: pd.DataFrame) -> np.ndarray:
        Z = (_logit(wide[self.base].to_numpy(float)) - self.mu_) / self.sd_
        return self.m_.predict_proba(Z)[:, 1]

    @property
    def weights(self) -> pd.Series:
        """Coefficient per base model on the original logit scale, plus the intercept."""
        w = self.m_.coef_[0] / self.sd_
        b0 = self.m_.intercept_[0] - float((self.m_.coef_[0] * self.mu_ / self.sd_).sum())
        return pd.Series(np.r_[b0, w], index=["intercept"] + self.base)

    def to_dict(self) -> dict:
        return {"base": self.base, "C": self.C, "mu": self.mu_.tolist(), "sd": self.sd_.tolist(),
                "coef": self.m_.coef_[0].tolist(), "intercept": float(self.m_.intercept_[0])}

    @classmethod
    def from_dict(cls, d: dict) -> "StackedEnsemble":
        s = cls(d["base"], d["C"])
        s.mu_, s.sd_ = np.asarray(d["mu"]), np.asarray(d["sd"])
        s.m_ = LogisticRegression(C=d["C"])
        s.m_.classes_ = np.array([0, 1])
        s.m_.coef_ = np.asarray(d["coef"])[None, :]
        s.m_.intercept_ = np.array([d["intercept"]])
        return s


def cross_fit(wide: pd.DataFrame, base: list[str], C: float = 1.0) -> np.ndarray:
    """Leave-one-block-out stack predictions on development rows (``wide`` has a ``fold`` column)."""
    out = np.full(len(wide), np.nan)
    for f in wide["fold"].unique():
        te = (wide["fold"] == f).to_numpy()
        tr = ~te
        if wide.loc[tr, "y"].sum() < 2:
            continue
        out[te] = StackedEnsemble(base, C).fit(wide[tr], wide.loc[tr, "y"]).predict_proba(wide[te])
    return out
