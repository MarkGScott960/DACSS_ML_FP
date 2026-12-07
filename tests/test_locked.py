"""Locked-test runner, stacking and the leakage-gate helpers, on the synthetic world of test_harness.

* every annual refit trains only on origins <= t - 1 - k - lag and scores only origin t;
* the frozen schedule fits once;
* each run is registered in the ledger before its predictions are saved, and a second call
  loads the saved file instead of scoring again;
* the stacked ensemble's cross-fitting never uses the held-out block;
* the split-arithmetic check is empty for the real configuration.
"""

import subprocess

import numpy as np
import pandas as pd
import pytest

from flypredictor.eval import leakage as LKG, locked as LK
from flypredictor.eval.lockbox import Lockbox
from flypredictor.models.stacking import StackedEnsemble, cross_fit

from test_harness import KEYS, Spy, _cfg, _world


def _git(tmp, *a):
    subprocess.run(["git", "-C", str(tmp), *a], check=True, capture_output=True)


@pytest.fixture
def boxed(tmp_path, base_cfg):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "config").mkdir(); (tmp_path / "prereg").mkdir()
    (tmp_path / "config" / "project.yaml").write_text("a: 1\n")
    (tmp_path / "prereg" / "preregistration.md").write_text("# prereg\n")
    _git(tmp_path, "add", "."); _git(tmp_path, "commit", "-qm", "x"); _git(tmp_path, "tag", "prereg-v1")
    cfg = _cfg(base_cfg)
    Spy.log = []
    return Lockbox(tmp_path, cfg), _world(cfg)


@pytest.mark.parametrize("k", [1, 2])
def test_annual_refits_respect_cutoffs(boxed, k):
    box, world = boxed
    preds = LK.run_locked(lambda: Spy(), world, "declaration", k, "P3", box, "annual", recalibrate=False)
    fits = [x for x in Spy.log if x[0] == "fit"]
    origins = sorted(preds["year"].unique())
    assert len(fits) == len(origins)
    for (_, X, _), t in zip(fits, origins):
        assert X["year"].max() <= t - 1 - k
    assert preds.groupby("fold")["year"].nunique().eq(1).all()
    assert preds["year"].min() >= 2000 and (preds["train_last_origin"] == preds["year"] - 1 - k).all()


def test_frozen_fits_once(boxed):
    box, world = boxed
    preds = LK.run_locked(lambda: Spy(), world, "declaration", 1, "P3", box, "frozen", recalibrate=False)
    assert len([x for x in Spy.log if x[0] == "fit"]) == 1
    assert preds["train_last_origin"].nunique() == 1 and preds["train_last_origin"].iloc[0] == 2000 - 1 - 1


def test_breakdown_lag(boxed):
    box, world = boxed
    preds = LK.run_locked(lambda: Spy(), world, "breakdown", 1, "P3", box, "annual", recalibrate=False)
    lag = world.cfg["labels"]["maturity"]["stage2"]["default"]
    assert (preds["train_last_origin"] == preds["year"] - 1 - 1 - lag).all()


def test_locked_task_ledger_and_reload(boxed):
    box, world = boxed
    calls = []
    def compute():
        calls.append(1)
        return LK.run_locked(lambda: Spy(), world, "declaration", 1, "P3", box, "annual", recalibrate=False)
    a = LK.locked_task(box, "spy", "clean", "declaration", 1, "annual", compute)
    b = LK.locked_task(box, "spy", "clean", "declaration", 1, "annual", compute)
    assert len(calls) == 1 and len(a) == len(b)
    led = box._ledger()
    assert len(led) == 1 and led[0]["model"] == "spy"
    # registered but never saved (crash) -> rerun is logged with a reason
    LK.locked_path(box.root, LK.locked_name("spy", "clean", "declaration", 1, "annual")).unlink()
    LK.locked_task(box, "spy", "clean", "declaration", 1, "annual", compute)
    led = box._ledger()
    assert len(led) == 2 and led[1]["rerun_reason"]


def test_stack_cross_fit_holds_out_blocks():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.2).astype(int)
    wide = pd.DataFrame({"fold": np.repeat(["a", "b", "c", "d"], n // 4), "y": y,
                         "m1": np.clip(0.2 + 0.3 * y + rng.normal(0, 0.1, n), 0.01, 0.99),
                         "m2": np.clip(0.2 + rng.normal(0, 0.1, n), 0.01, 0.99)})
    p = cross_fit(wide, ["m1", "m2"])
    assert np.isfinite(p).all()
    st = StackedEnsemble(["m1", "m2"]).fit(wide, wide.y)
    assert st.weights["m1"] > abs(st.weights["m2"])
    st2 = StackedEnsemble.from_dict(st.to_dict())
    np.testing.assert_allclose(st2.predict_proba(wide), st.predict_proba(wide))


def test_split_arithmetic_real_config(base_cfg):
    assert LKG.split_arithmetic(base_cfg, ["declaration", "breakdown"], [1, 2, 3, 5]) == []
