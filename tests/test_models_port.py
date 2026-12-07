"""The nonlinear lineup ported from the Check-in 4 notebook (decision D-29) reproduces its numbers.

Real-data checks (skipped without data/processed): the ported designs draw exactly the
Check-in 4 configurations, and the selected Check-in 4 configurations give the same pooled
development log loss through the repository harness. Fixture checks: every class fits and
predicts through the common interface, and the GRU only reads years <= t.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from flypredictor.models import grids, registry as R


# Check-in 4 cache (docs/Check in 4/cache/tuning, 2026-11-17 run): selected configuration and its log loss
CI4 = {
    ("ridge", 1): (24, "P2", 0.041652158),
    ("lgbm", 2): (14, "P2", 0.075624631),
}
CI4_LGBM_K2_PARAMS = {"n_estimators": 400, "learning_rate": 0.03858747537504273, "num_leaves": 31, "max_depth": 2,
                      "min_child_samples": 100, "subsample": 0.5284120474998407, "colsample_bytree": 0.7693149869944019,
                      "reg_lambda": 8.546195494499562, "reg_alpha": 0.48222712702240633}


def test_random_design_draws_match_check_in_4():
    d = grids.random_design("lgbm", grids.POPULATIONS)
    assert len(d) == 39 and d.groupby("population").size().eq(13).all()
    assert d.loc[d.config_id == 14, "params"].iloc[0] == CI4_LGBM_K2_PARAMS
    # breakdown designs (P3 only) extend the same stream: the first 13 draws are the declaration draws
    b = grids.random_design("lgbm", ("P3",))
    assert len(b) == 39
    assert b["params"].iloc[:13].tolist() == d[d.population == "P1"]["params"].tolist()


def test_lgbm_additive_is_depth_one():
    d = grids.random_design("lgbm_additive", grids.POPULATIONS)
    assert all(p["max_depth"] == 1 and p["num_leaves"] == 2 for p in d["params"])


def test_designs_for_every_tuned_class():
    cfg = {"training_population": {"enabled": True, "applies_to_events": ["declaration"], "breakdown_population": "P3"}}
    for m in R.TUNED:
        for ev, pops in (("declaration", 3), ("breakdown", 1)):
            d = R.design_for(m, cfg, ev)
            assert len(d) == 39 and d["population"].nunique() == pops, (m, ev)


def _toy(n_c=12, years=range(1960, 2006), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_c):
        for t in years:
            rows.append({"country_id": c, "year": t, "a": rng.normal(), "b": rng.normal(),
                         "pop_group": "democracy" if c < 8 else "electoral_autocracy"})
    df = pd.DataFrame(rows)
    df["y"] = (rng.random(len(df)) < 1 / (1 + np.exp(-(df["a"] * 1.5 - 3)))).astype(int)
    return df


@pytest.mark.parametrize("kind", ["rf", "lgbm", "lgbm_additive", "xgb", "catboost", "ebm"])
def test_tree_classes_fit_predict(kind):
    pytest.importorskip({"rf": "sklearn", "lgbm": "lightgbm", "lgbm_additive": "lightgbm", "xgb": "xgboost",
                                     "catboost": "catboost", "ebm": "interpret"}[kind])
    df = _toy()
    params = grids.draw_params(kind, np.random.default_rng(1))
    if kind == "ebm":
        params.update(max_rounds=50)
    m = R.TreeModel(kind, ["a", "b"], params).fit(df, df["y"])
    p = m.predict_proba(df)
    assert p.shape == (len(df),) and np.all((p >= 0) & (p <= 1))


def test_gru_reads_only_the_past():
    torch = pytest.importorskip("torch")
    from flypredictor.models.gru import GRUModel

    df = _toy()
    cfg = {"features": {"groups": {"g": {"set": "clean", "role": "leading", "vars": ["a", "b"]}}}}
    params = {"hidden": 8, "layers": 1, "dropout": 0.0, "lr": 1e-2, "weight_decay": 0.0, "epochs": 2,
              "batch_size": 64, "window": 4}
    tr = df[df.year <= 1995]
    m = GRUModel(cfg, ["a", "b"], params, df[["country_id", "year", "a", "b"]], seed=1, device="cpu").fit(tr, tr["y"])
    ev = df[df.year == 2000]
    p1 = m.predict_proba(ev)
    future = df.copy()
    future.loc[future.year > 2000, ["a", "b"]] = 99.0            # change only years after the origin
    m.panel = future[["country_id", "year", "a", "b"]]
    m._Zpanel = m.pre_.transform(m.panel).astype(np.float32)
    m.__dict__.pop("_pos", None)
    np.testing.assert_allclose(m.predict_proba(ev), p1, rtol=1e-6)


def test_spline_design_nests_more_columns():
    from flypredictor.models.linear import GroupDesign

    df = _toy()
    cfg = {"features": {"groups": {"g": {"set": "clean", "role": "leading", "vars": ["a", "b"]}}}}
    g0 = GroupDesign(cfg, ["a", "b"]).fit(df)
    g1 = GroupDesign(cfg, ["a", "b"], splines=True).fit(df)
    assert g1.transform(df).shape[1] > g0.transform(df).shape[1]
    assert len(g1.names) == g1.transform(df).shape[1]


def _real_paths():
    from flypredictor import Paths
    try:
        p = Paths.from_root()
    except FileNotFoundError:
        return None
    return p if p.labels_parquet.is_file() and p.panel_parquet.is_file() else None


@pytest.mark.realdata
@pytest.mark.skipif(_real_paths() is None, reason="run notebooks/0x_data/02 first")
def test_port_reproduces_check_in_4():
    from flypredictor import load_config
    real_paths = _real_paths()
    from flypredictor.data.features import feature_columns
    from flypredictor.eval import harness as H, metrics as M

    cfg = load_config()
    data = H.load_dev_data(real_paths, cfg)
    cols = feature_columns(cfg, "clean")
    cid, pop, ll = CI4[("ridge", 1)]
    sel = R.design_for("ridge", cfg, "declaration").set_index("config_id").loc[cid]
    p = H.run_dev(R.make_selected("ridge", cfg, cols, {"population": pop, "alpha": sel["alpha"], "l1_ratio": 0.0}),
                  data, "declaration", 1, pop)
    assert M.log_loss(p.y, p.p) == pytest.approx(ll, abs=2e-9)
    pytest.importorskip("lightgbm")
    cid, pop, ll = CI4[("lgbm", 2)]
    p = H.run_dev(R.make_selected("lgbm", cfg, cols, {"population": pop, "params": json.dumps(CI4_LGBM_K2_PARAMS)}, n_jobs=2),
                  data, "declaration", 2, pop)
    assert M.log_loss(p.y, p.p) == pytest.approx(ll, abs=1e-8)
