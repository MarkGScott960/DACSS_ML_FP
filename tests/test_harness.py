"""Development harness: training cutoffs, scoring rows, populations, recalibration, alignment.

A small synthetic world (1980-2009, two 5-year validation blocks 1990-1999) with a spy model
that records exactly which rows it was trained and scored on.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from flypredictor.eval import harness as H

KEYS = ["country_id", "year"]


def _cfg(base_cfg):
    c = copy.deepcopy(base_cfg)
    c["years"] = {"first": 1980, "last": 2009}
    c["splits"] = {
        "dev_last_origin": 1999,
        "validation": {"first_block_start": 1990, "block_length": 5, "last_block_end": 1999},
        "locked": {"first_origin": 2000, "last_origin": 2008, "refit": "annual"},
        "gap_equals_horizon": True,
        "training_label_lag": "maturity",
    }
    c["labels"]["maturity"]["stage1"]["default"] = 0
    c["labels"]["maturity"]["stage2"]["default"] = 2
    c["training_population"]["enabled"] = True
    c["evaluation"]["recalibration_window"] = 5
    return c


def _world(cfg, seed=0):
    """Countries 1-4 democracies (stage 1), 5-6 electoral autocracies (stage 0 training rows)."""
    rng = np.random.default_rng(seed)
    years = np.arange(1980, 2010)
    rows, labs = [], []
    for c in range(1, 7):
        dem = c <= 4
        for t in years:
            rows.append({"country_id": c, "year": t, "stage": 1 if dem else 0,
                         "pop_group": "democracy" if dem else "electoral_autocracy", "x": rng.normal()})
            for k in (1, 2):
                obs = t + k <= 2009
                if dem:
                    labs.append({"country_id": c, "year": t, "stage": 1, "k": k, "horizon_set": "confirmatory",
                                 "event": "declaration", "y": int(rng.random() < 0.2), "observable": obs})
                    labs.append({"country_id": c, "year": t, "stage": 1, "k": k, "horizon_set": "confirmatory",
                                 "event": "breakdown", "y": int(rng.random() < 0.2), "observable": obs})
                else:   # autocracies: every label 1, so they visibly move any rate they enter
                    labs.append({"country_id": c, "year": t, "stage": 0, "k": k, "horizon_set": "confirmatory",
                                 "event": "declaration_any", "y": 1, "observable": obs})
    feats = pd.DataFrame(rows)
    states = feats[KEYS + ["stage", "pop_group"]].copy()
    labels = pd.DataFrame(labs)
    for col, t in (("stage", "int8"), ("k", "int8"), ("y", "int8")):
        labels[col] = labels[col].astype(t)
    return H.DevData(feats, labels, states, cfg)


class Spy:
    """Constant-probability model that logs every fit and predict call."""

    log: list = []

    def __init__(self, p=0.5):
        self.p = p

    def fit(self, X, y):
        Spy.log.append(("fit", X[KEYS + ["pop_group"]].copy(), np.asarray(y)))
        return self

    def predict_proba(self, X):
        Spy.log.append(("predict", X[KEYS + ["pop_group"]].copy(), None))
        return np.full(len(X), self.p)


@pytest.fixture
def world(base_cfg):
    Spy.log = []
    return _world(_cfg(base_cfg))


@pytest.mark.parametrize("k", [1, 2])
def test_training_cutoff_and_scoring_block(world, k):
    preds = H.run_dev(lambda: Spy(), world, "declaration", k, recalibrate=False)
    fits = [x for x in Spy.log if x[0] == "fit"]
    assert len(fits) == 2                                           # one per validation block
    for (_, X, _), start in zip(fits, (1990, 1995)):
        assert X["year"].max() <= start - 1 - k                      # label window ends before the block
    assert set(preds["fold"]) == {"dev_1990_1994", "dev_1995_1999"}
    for f, g in preds.groupby("fold"):
        a = int(f.split("_")[1])
        assert g["year"].between(a, a + 4).all()
    assert preds["year"].max() <= 1999                               # nothing from the locked window
    # every scoring row once: stage-1, observable, 1990-1999
    lab = world.labels
    want = lab[(lab.stage == 1) & (lab.event == "declaration") & (lab.k == k) & lab.observable
               & lab.year.between(1990, 1999)]
    assert len(preds) == len(want) and not preds.duplicated(KEYS).any()


def test_population_controls_training_rows_only(world):
    p3 = H.run_dev(lambda: Spy(), world, "declaration", 1, population="P3", recalibrate=False)
    n3 = [len(x[1]) for x in Spy.log if x[0] == "fit"]
    assert all(set(x[1]["pop_group"]) == {"democracy"} for x in Spy.log if x[0] == "fit")
    Spy.log = []
    p1 = H.run_dev(lambda: Spy(), world, "declaration", 1, population="P1", recalibrate=False)
    fits = [x for x in Spy.log if x[0] == "fit"]
    assert all("electoral_autocracy" in set(x[1]["pop_group"]) for x in fits)
    assert all(len(x[1]) > n for x, n in zip(fits, n3))
    # scoring rows are identical whatever the population
    pd.testing.assert_frame_equal(p1[KEYS + ["y"]], p3[KEYS + ["y"]])
    assert all(set(x[1]["pop_group"]) == {"democracy"} for x in Spy.log if x[0] == "predict")


def test_recalibration_uses_recent_democracy_rows_only(world):
    """Autocracy rows all have y = 1; if they entered the shift, predictions would jump towards 1."""
    preds = H.run_dev(lambda: Spy(0.5), world, "declaration", 1, population="P1")
    lab, cfg = world.labels, world.cfg
    for f, g in preds.groupby("fold"):
        start = int(f.split("_")[1])
        cut = start - 1 - 1
        recent = lab[(lab.stage == 1) & (lab.event == "declaration") & (lab.k == 1) & lab.observable
                     & (lab.year <= cut) & (lab.year > cut - cfg["evaluation"]["recalibration_window"])]
        assert np.allclose(g["p"], recent["y"].mean(), atol=1e-6)    # constant model shifted to the recent democracy rate
        assert np.allclose(g["p_raw"], 0.5)


def test_breakdown_trains_on_democracies_only(world):
    with pytest.raises(ValueError):
        H.run_dev(lambda: Spy(), world, "breakdown", 1, population="P1")
    H.run_dev(lambda: Spy(), world, "breakdown", 1, population="P3", recalibrate=False)


def test_breakdown_cutoff_includes_maturity_lag(world):
    H.run_dev(lambda: Spy(), world, "breakdown", 1, recalibrate=False)
    fits = [x for x in Spy.log if x[0] == "fit"]
    for (_, X, _), start in zip(fits, (1990, 1995)):
        assert X["year"].max() <= start - 1 - 1 - 2                   # lag = stage-2 buffer (2 here)


def test_score_dev_requires_identical_rows(world):
    a = H.run_dev(lambda: Spy(0.2), world, "declaration", 1, recalibrate=False)
    b = H.run_dev(lambda: Spy(0.3), world, "declaration", 1, recalibrate=False)
    s = H.score_dev({"persistence": a, "other": b})
    assert set(s["model"]) == {"persistence", "other"} and (s["rows"] == len(a)).all()
    with pytest.raises(ValueError):
        H.score_dev({"persistence": a, "other": b.iloc[1:]})


def test_contrasts_dev_runs(world):
    a = H.run_dev(lambda: Spy(0.2), world, "declaration", 1, recalibrate=False)
    b = H.run_dev(lambda: Spy(0.3), world, "declaration", 1, recalibrate=False)
    c = H.contrasts_dev({"persistence": a, "other": b}, "persistence", reps=50, seed=1)
    assert set(c["metric"]) == {"brier_skill", "ap_ratio_diff", "ap_ratio"}
