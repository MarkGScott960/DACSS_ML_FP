"""Penalised logistic regression (plan 6.2). Ridge is the confirmatory primary model (D-20b); elastic net and lasso are in the lineup.

``ElasticNetLogit`` wraps the training-only ``FeaturePreprocessor`` and scikit-learn's
``LogisticRegression(penalty='elasticnet', solver='saga')``. No class reweighting (plan 6.5).
The hyperparameter grid and the tuning loop come with the model zip; the power simulation
uses fixed values.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from ..data.features import FeaturePreprocessor, column_groups, coverage_rule_groups


class ElasticNetLogit:
    def __init__(self, cfg: dict[str, Any], columns: list[str], C: float = 0.1, l1_ratio: float = 0.5,
                 max_iter: int = 3000, tol: float = 1e-4, seed: int = 0):
        self.cfg, self.columns = cfg, list(columns)
        self.C, self.l1_ratio, self.max_iter, self.tol, self.seed = C, l1_ratio, max_iter, tol, seed

    def fit(self, X: pd.DataFrame, y) -> "ElasticNetLogit":
        self.pre_ = FeaturePreprocessor(self.columns, column_groups(self.cfg), coverage_rule_groups(self.cfg))
        Z = self.pre_.fit_transform(X)
        kw = dict(penalty="elasticnet", C=self.C, solver="saga", l1_ratio=self.l1_ratio,
                  max_iter=self.max_iter, tol=self.tol, random_state=self.seed)
        with warnings.catch_warnings():
            # scikit-learn 1.8 deprecates `penalty` (still honoured); keep it explicit for older versions
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.m_ = LogisticRegression(**kw).fit(Z, np.asarray(y, int))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.m_.predict_proba(self.pre_.transform(X))[:, 1]

    @property
    def coef_(self) -> pd.Series:
        return pd.Series(self.m_.coef_[0], index=self.pre_.output_names)


class RidgeLogit(ElasticNetLogit):
    """L2-penalised logit (lbfgs). Part of the plan-6.2 lineup, and the fast stand-in for the
    elastic net in the power simulation (about 300x faster; checked against it in notebook 04)."""

    def __init__(self, cfg: dict[str, Any], columns: list[str], C: float = 0.05, max_iter: int = 2000, **_: Any):
        super().__init__(cfg, columns, C=C, max_iter=max_iter)

    def fit(self, X: pd.DataFrame, y) -> "RidgeLogit":
        self.pre_ = FeaturePreprocessor(self.columns, column_groups(self.cfg), coverage_rule_groups(self.cfg))
        Z = self.pre_.fit_transform(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.m_ = LogisticRegression(C=self.C, max_iter=self.max_iter).fit(Z, np.asarray(y, int))
        return self


# ---------------------------------------------------------------------------
# Development lineup (notebook 11): ridge, lasso and elastic net on one solver
# ---------------------------------------------------------------------------

GROUPS = ("electoral_autocracy", "closed_autocracy")


class GroupDesign:
    """Training-only preprocessing plus, optionally, regime-group terms (decision D-24).

    Base columns go through ``FeaturePreprocessor`` (median imputation, group missingness
    indicators, standardisation; fit on training rows). With ``interactions=True`` and a training
    set that contains non-democracy rows (P1/P2), each regime group present in training adds a
    0/1 indicator and that indicator times every standardised base column. The interaction
    columns are left on the standardised-feature scale, so the penalty shrinks each group's
    deviations towards the shared (democracy) coefficients: partial pooling.

    Every scored row is a democracy, so the group terms are zero at prediction time and the
    forecast uses the base coefficients only.
    """

    def __init__(self, cfg: dict[str, Any], columns: list[str], interactions: bool = False, splines: bool = False):
        self.cfg, self.columns, self.interactions, self.splines = cfg, list(columns), interactions, splines

    def fit(self, X: pd.DataFrame) -> "GroupDesign":
        self.pre_ = FeaturePreprocessor(self.columns, column_groups(self.cfg), coverage_rule_groups(self.cfg)).fit(X)
        if self.splines:
            # Spline ridge (curvature test D2, decision D-29): every standardised column with more than
            # 10 distinct training values enters as a cubic B-spline basis (6 quantile knots = 4 interior),
            # linear beyond the boundary knots; basis columns are standardised on training rows.
            from sklearn.preprocessing import SplineTransformer

            Z = self.pre_.transform(X)
            self.spl_idx_ = [i for i in range(Z.shape[1]) if len(np.unique(Z[:, i])) > 10]
            self.spl_idx_ = [i for i in self.spl_idx_ if i < len(self.columns)]
            self.spl_ = SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="linear",
                                          include_bias=False).fit(Z[:, self.spl_idx_])
            Bm = self.spl_.transform(Z[:, self.spl_idx_])
            self.bmu_, bsd = Bm.mean(0), Bm.std(0)
            self.bsd_ = np.where(bsd > 0, bsd, 1.0)
        present = set(X["pop_group"].astype(str)) if "pop_group" in X else set()
        self.groups_ = [g for g in GROUPS if g in present] if self.interactions else []
        return self

    def _base(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.pre_.transform(X)
        if self.splines:
            Bm = (self.spl_.transform(Z[:, self.spl_idx_]) - self.bmu_) / self.bsd_
            drop = set(self.spl_idx_)
            Z = np.hstack([Z[:, [i for i in range(Z.shape[1]) if i not in drop]], Bm])
        return Z

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = self._base(X)
        if not self.groups_:
            return Z
        pg = X["pop_group"].astype(str).to_numpy()
        G = np.column_stack([(pg == g).astype(float) for g in self.groups_])
        return np.hstack([Z, G] + [G[:, [j]] * Z for j in range(G.shape[1])])

    @property
    def names(self) -> list[str]:
        base = self.pre_.output_names
        if self.splines:
            drop = set(self.spl_idx_)
            spl = [f"{base[i]}__s{j}" for i in self.spl_idx_ for j in range(self.spl_.n_features_out_ // max(len(self.spl_idx_), 1))]
            base = [c for i, c in enumerate(base) if i not in drop] + spl
        out = list(base) + [f"group__{g}" for g in self.groups_]
        for g in self.groups_:
            out += [f"{g}__x__{c}" for c in base]
        return out


class PenalizedLogit:
    """Penalised logistic regression fit with ``glum`` (decision D-26).

    Objective: mean binomial deviance / 2 + alpha * (l1_ratio * ||b||_1 + (1 - l1_ratio) / 2 * ||b||_2^2),
    intercept unpenalised. ``l1_ratio`` = 0 is ridge, 1 is lasso. Equivalent to scikit-learn's
    ``LogisticRegression(C)`` with alpha = 1 / (C * n_rows) (checked: max |dp| ~ 1e-6).

    ``alphas`` may be a single value or a path. A path is fitted once with warm starts and
    ``predict_proba`` then returns one column per alpha (in the order given).
    """

    def __init__(self, cfg: dict[str, Any], columns: list[str], alphas, l1_ratio: float = 0.0,
                 interactions: bool = False, gradient_tol: float = 1e-5, max_iter: int = 500, splines: bool = False):
        self.cfg, self.columns = cfg, list(columns)
        self.alphas = np.atleast_1d(np.asarray(alphas, float))
        self.l1_ratio, self.interactions, self.splines = float(l1_ratio), interactions, splines
        self.gradient_tol, self.max_iter = gradient_tol, max_iter

    def fit(self, X: pd.DataFrame, y) -> "PenalizedLogit":
        from glum import GeneralizedLinearRegressor

        self.design_ = GroupDesign(self.cfg, self.columns, self.interactions, self.splines).fit(X)
        Z = self.design_.transform(X)
        order = np.argsort(-self.alphas)                  # glum walks the path from strong to weak
        self.order_ = order
        kw = dict(family="binomial", l1_ratio=self.l1_ratio, gradient_tol=self.gradient_tol, max_iter=self.max_iter)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if len(self.alphas) == 1:
                m = GeneralizedLinearRegressor(alpha=float(self.alphas[0]), **kw).fit(Z, np.asarray(y, float))
                self.coef_path_, self.intercept_path_ = m.coef_[None, :], np.array([m.intercept_])
            else:
                m = GeneralizedLinearRegressor(alphas=self.alphas[order], alpha_search=True, **kw).fit(Z, np.asarray(y, float))
                inv = np.argsort(order)
                self.coef_path_ = np.asarray(m.coef_path_)[inv]
                self.intercept_path_ = np.asarray(m.intercept_path_)[inv]
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.design_.transform(X)
        eta = self.intercept_path_[None, :] + Z @ self.coef_path_.T
        p = 1.0 / (1.0 + np.exp(-eta))
        return p[:, 0] if p.shape[1] == 1 else p

    def coef(self, i: int = 0) -> pd.Series:
        return pd.Series(self.coef_path_[i], index=self.design_.names)


def make_penalized(cfg: dict[str, Any], columns: list[str], alphas, l1_ratio: float, interactions: bool,
                   splines: bool = False) -> PenalizedLogit:
    """Module-level factory (picklable for parallel workers)."""
    return PenalizedLogit(cfg, columns, alphas, l1_ratio, interactions, splines=splines)
