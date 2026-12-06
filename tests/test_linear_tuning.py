"""Linear lineup (glum), regime-group design, tuning grids and selection (decisions D-24, D-26)."""

import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

pytest.importorskip("glum")

from flypredictor.eval import harness as H
from flypredictor.eval import tuning as T
from flypredictor.models import grids
from flypredictor.models.linear import GroupDesign, PenalizedLogit

from test_harness import _cfg, _world


def _data(n=600, seed=0, groups=False):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    X["pop_group"] = "democracy"
    if groups:
        X.loc[: n // 3, "pop_group"] = "electoral_autocracy"
    eta = -2 + 1.2 * X["a"] - 0.8 * X["b"]
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
    return X, y


@pytest.fixture
def lcfg(base_cfg):
    c = copy.deepcopy(base_cfg)
    c["features"]["groups"] = {"g1": {"set": "clean", "role": "leading", "in_edi": False, "vars": ["a", "b"]}}
    return c


def test_ridge_matches_sklearn(lcfg):
    X, y = _data()
    alpha = 0.01
    m = PenalizedLogit(lcfg, ["a", "b"], alpha, l1_ratio=0.0, gradient_tol=1e-10).fit(X, y)
    Z = m.design_.transform(X)
    sk = LogisticRegression(C=1 / (alpha * len(y)), tol=1e-10, max_iter=10000).fit(Z, y)
    assert np.abs(m.predict_proba(X) - sk.predict_proba(Z)[:, 1]).max() < 1e-4


def test_path_columns_follow_given_alpha_order(lcfg):
    X, y = _data()
    alphas = [1e-3, 1e-1, 1e-2]                       # deliberately not sorted
    path = PenalizedLogit(lcfg, ["a", "b"], alphas, l1_ratio=1.0).fit(X, y).predict_proba(X)
    for j, a in enumerate(alphas):
        single = PenalizedLogit(lcfg, ["a", "b"], a, l1_ratio=1.0).fit(X, y).predict_proba(X)
        assert np.abs(path[:, j] - single).max() < 1e-3
    # stronger lasso penalty -> predictions closer to the base rate
    assert path[:, 1].std() < path[:, 0].std()


def test_group_terms_vanish_on_democracy_rows(lcfg):
    X, y = _data(groups=True)
    d = GroupDesign(lcfg, ["a", "b"], interactions=True).fit(X)
    Z = d.transform(X)
    assert Z.shape[1] == 2 + 1 + 2                    # base + 1 group dummy + 2 interactions
    dem = (X["pop_group"] == "democracy").to_numpy()
    assert (Z[dem, 2:] == 0).all()
    assert d.names[2] == "group__electoral_autocracy"
    # P3-style training data (democracies only): no group columns at all
    assert GroupDesign(lcfg, ["a", "b"], interactions=True).fit(X[dem]).transform(X[dem]).shape[1] == 2


@pytest.mark.parametrize("model", ["ridge", "lasso", "enet"])
def test_design_budget(model):
    d3 = grids.linear_design(model, grids.POPULATIONS)
    d1 = grids.linear_design(model, ("P3",))
    assert len(d3) == len(d1) == 39
    assert d3.groupby("population").size().eq(13).all()
    if model == "enet":   # Latin hypercube: each alpha level and each l1 level exactly once per population
        g = d3[d3.population == "P1"]
        assert g["alpha"].nunique() == 13 and g["l1_ratio"].nunique() == 13
    paths = grids.path_groups(d3)
    assert sum(len(g) for g in paths) == 39
    assert len(paths) == (3 if model in ("ridge", "lasso") else 39)


def test_run_dev_multi_config_recalibrates_each_column(base_cfg):
    world = _world(_cfg(base_cfg))

    class Two:
        def fit(self, X, y): return self
        def predict_proba(self, X): return np.column_stack([np.full(len(X), 0.1), np.full(len(X), 0.6)])

    p = H.run_dev(lambda: Two(), world, "declaration", 1, config_ids=[7, 9])
    assert set(p["config_id"]) == {7, 9}
    a, b = (p[p.config_id == c].reset_index(drop=True) for c in (7, 9))
    assert np.allclose(a["p"], b["p"])                # constant columns -> same recalibrated rate
    assert not np.allclose(a["p_raw"], b["p_raw"])


def test_selection_lowest_log_loss_then_stronger_penalty():
    design = pd.DataFrame({"config_id": [0, 1, 2], "model": "ridge", "population": ["P3", "P1", "P3"],
                           "alpha": [0.1, 0.1, 0.01], "l1_ratio": 0.0})
    y = np.array([0, 0, 1, 0])
    rows = []
    for cid, p in ((0, [0.2, 0.2, 0.6, 0.2]), (1, [0.2, 0.2, 0.6, 0.2]), (2, [0.3, 0.3, 0.5, 0.3])):
        rows.append(pd.DataFrame({"config_id": cid, "y": y, "p": p, "p_raw": p}))
    sc = T.score_configs(pd.concat(rows), design)
    assert sc["config_id"].iloc[0] == 0               # tie with 1 -> same alpha -> smaller population (P3)
    assert sc["config_id"].iloc[-1] == 2


def test_alpha_ranges_and_spacing():
    r = grids.linear_design("ridge", ("P3",))["alpha"]
    l = grids.linear_design("lasso", ("P3",))["alpha"]
    assert np.isclose(np.log10(r.max()), 0.5) and np.isclose(np.log10(r.min()), -2.5)
    assert np.isclose(np.log10(l.max()), -1.0) and np.isclose(np.log10(l.min()), -4.0)
    # 4 steps per decade on the 13-level (declaration) grids
    r13 = grids.linear_design("ridge", grids.POPULATIONS)["alpha"].unique()
    assert len(r13) == 13 and np.allclose(np.diff(np.log10(np.sort(r13))), 0.25)


def test_edge_selection_flag():
    s = pd.DataFrame({"alpha": [0.1, 0.01, 0.001]})
    assert grids.edge_selections(s)
    assert not grids.edge_selections(s.iloc[[1, 0, 2]].reset_index(drop=True))
