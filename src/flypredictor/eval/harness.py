"""Development harness (plan 7.1 and 7.3 step 5): one loop for every model class.

Every model notebook in ``notebooks/1x_development`` goes through ``run_dev``, so all model
classes share the same folds, training cutoffs, training populations, recalibration and
scoring rows. Locked-window origins are unreachable from here (``splits.fold_masks``
refuses them); the locked test goes through ``eval.lockbox``.

Flow for one (model, event, k, training population):

    data   = load_dev_data(paths, cfg)                     # features + labels + pop_group
    preds  = run_dev(lambda: Model(...), data, "declaration", k=1, population="P3")
    table  = score_dev({"persistence": p0, "ridge": preds}, reference="persistence")

For each development fold (5-year validation blocks, 1970-2004):

1. **Training rows**: ``labels.training_rows`` for the population (democracy rows keep the H1
   label; P1/P2 add non-democracy rows, decision D-24), origins <= the fold's training cutoff
   ``block_start - 1 - k - lag``.
2. **Scoring rows**: stage-1 democracy rows of the scored event whose origin lies in the block.
3. **Fit, predict.**
4. **Recalibration in the large** (decision D-18): the logit shift that makes the model's mean
   prediction on the last ``evaluation.recalibration_window`` years of known DEMOCRACY training
   rows equal their observed rate (decision D-25: democracy rows only, because scoring is on
   democracies and P1/P2 rows have a different base rate). Applied to every model, the
   baselines included, exactly as in the locked test. Both raw and recalibrated predictions
   are stored; selection and scoring use the recalibrated ones.

Out-of-fold predictions from all seven blocks are pooled for scoring: each block holds only a
handful of events, so per-block metrics are reported but are too noisy to select on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import pandas as pd

from ..data import labels as L
from ..data.features import build_features
from ..paths import Paths
from . import bootstrap as B
from . import metrics as M
from .recalibration import apply_shift, intercept_shift
from .splits import dev_folds, fold_masks

KEYS = ["country_id", "year"]
PRED_COLS = ["country_id", "year", "event", "k", "fold", "config_id", "y", "p_raw", "p", "shift"]


class Model(Protocol):
    def fit(self, X: pd.DataFrame, y) -> "Model": ...
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass
class DevData:
    """Everything the development runs read. ``feats`` has one row per panel country-year."""

    feats: pd.DataFrame     # keys, stage, pop_group, every engineered feature
    labels: pd.DataFrame
    states: pd.DataFrame
    cfg: dict[str, Any]


def load_dev_data(paths: Paths, cfg: dict[str, Any]) -> DevData:
    panel = pd.read_parquet(paths.panel_parquet)
    states = pd.read_parquet(paths.states_parquet)
    labels = pd.read_parquet(paths.labels_parquet)
    feats = build_features(panel, cfg)
    if "pop_group" in states:
        feats = feats.merge(states[KEYS + ["pop_group"]], on=KEYS, how="left", validate="one_to_one")
    return DevData(feats, labels, states, cfg)


def population_applies(cfg: dict[str, Any], event: str) -> bool:
    """Training populations P1/P2 exist only for the declaration family (D-24); others use P3."""
    tp = cfg.get("training_population", {}) or {}
    return bool(tp.get("enabled")) and event in set(tp.get("applies_to_events", []))


def scoring_frame(data: DevData, event: str, k: int) -> pd.DataFrame:
    """Observable stage-1 rows of the scored event, with features. Sorted by country and year."""
    lab = data.labels
    r = lab[(lab["stage"] == 1) & (lab["event"] == event) & (lab["k"] == k) & lab["observable"]]
    r = r[KEYS + ["y"]].merge(data.feats, on=KEYS, how="left", validate="one_to_one")
    return r.sort_values(KEYS).reset_index(drop=True)


def training_frame(data: DevData, event: str, k: int, population: str = "P3") -> pd.DataFrame:
    """Observable training rows for one population, with features (all origins; folds cut later)."""
    if population_applies(data.cfg, event):
        r = L.training_rows(data.labels, data.states, data.cfg, population, k)[KEYS + ["y"]]
    else:
        if population != data.cfg.get("training_population", {}).get("breakdown_population", "P3"):
            raise ValueError(f"event {event!r} trains on democracies only (decision D-24); got {population}")
        lab = data.labels
        r = lab[(lab["stage"] == 1) & (lab["event"] == event) & (lab["k"] == k) & lab["observable"]][KEYS + ["y"]]
    r = r.merge(data.feats, on=KEYS, how="left", validate="one_to_one")
    return r.sort_values(KEYS).reset_index(drop=True)


def run_dev(
    make_model: Callable[[], Model],
    data: DevData,
    event: str,
    k: int,
    population: str = "P3",
    recalibrate: bool = True,
    min_train_events: int = 2,
    config_ids: list[int] | None = None,
) -> pd.DataFrame:
    """Out-of-fold predictions on every development block. Columns: ``PRED_COLS``.

    A model whose ``predict_proba`` returns an (n, m) array (one column per configuration, e.g. a
    regularisation path fitted once) yields m prediction sets, labelled by ``config_ids``
    (default 0 .. m-1); each column is recalibrated separately.
    """
    cfg = data.cfg
    score = scoring_frame(data, event, k)
    train = training_frame(data, event, k, population)
    window = int(cfg["evaluation"].get("recalibration_window", 0)) if recalibrate else 0
    out = []
    for fold in dev_folds(cfg, k, event):
        tr_mask, _ = fold_masks(train, fold, cfg)
        _, ev_mask = fold_masks(score, fold, cfg)
        tr, ev = train[tr_mask], score[ev_mask]
        if ev.empty:
            continue
        ytr = tr["y"].to_numpy(int)
        if ytr.sum() < min_train_events:
            raise ValueError(f"{fold.name}: only {ytr.sum()} training events (event={event}, k={k}, {population})")
        model = make_model().fit(tr, ytr)
        P = np.asarray(model.predict_proba(ev), float).reshape(len(ev), -1)
        ids = list(config_ids) if config_ids is not None else list(range(P.shape[1]))
        if len(ids) != P.shape[1]:
            raise ValueError(f"{len(ids)} config ids for {P.shape[1]} prediction columns")
        R = None
        if window:
            recent = tr[(tr["pop_group"] == "democracy" if "pop_group" in tr else True)
                        & (tr["year"] > fold.train_last_origin - window)]
            if len(recent) and 0 < recent["y"].mean() < 1:
                R = np.asarray(model.predict_proba(recent), float).reshape(len(recent), -1)
                yr = recent["y"].to_numpy(int)
        for j, cid in enumerate(ids):
            p_raw = P[:, j]
            shift = intercept_shift(R[:, j], yr) if R is not None else 0.0
            out.append(pd.DataFrame({
                "country_id": ev["country_id"].to_numpy(), "year": ev["year"].to_numpy(),
                "event": event, "k": k, "fold": fold.name, "config_id": cid, "y": ev["y"].to_numpy(int),
                "p_raw": p_raw, "p": apply_shift(p_raw, shift) if shift else p_raw, "shift": shift,
            }))
    return pd.concat(out, ignore_index=True)[PRED_COLS]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _aligned(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide table: keys, fold, y and one prediction column per model. Requires identical rows."""
    names = list(preds)
    base = preds[names[0]][["country_id", "year", "k", "event", "fold", "y"]].copy()
    for n in names:
        p = preds[n]
        if len(p) != len(base):
            raise ValueError(f"{n}: {len(p)} rows, expected {len(base)} (models must be scored on the same rows)")
        base = base.merge(p[["country_id", "year", "k", "event", "p"]].rename(columns={"p": n}),
                          on=["country_id", "year", "k", "event"], how="left", validate="one_to_one")
        if base[n].isna().any():
            raise ValueError(f"{n}: predictions missing for some scoring rows")
    return base


def score_dev(preds: dict[str, pd.DataFrame], reference: str | None = "persistence", by_fold: bool = False,
              budget: float = 0.10) -> pd.DataFrame:
    """Point metrics per model, pooled over the development blocks (and per block if ``by_fold``)."""
    wide = _aligned(preds)
    groups = [("pooled", wide)] + ([(f, g) for f, g in wide.groupby("fold")] if by_fold else [])
    rows = []
    for gname, g in groups:
        y = g["y"].to_numpy(int)
        for n in preds:
            ref = g[reference].to_numpy() if reference and reference in g and n != reference else None
            s = M.summary(y, g[n].to_numpy(), ref, budget)
            rows.append({"model": n, "scope": gname, **s})
    return pd.DataFrame(rows)


def contrasts_dev(preds: dict[str, pd.DataFrame], reference: str, reps: int, seed: int,
                  level: float = 0.95) -> pd.DataFrame:
    """Country-clustered bootstrap intervals for Brier skill and the AP-ratio difference vs ``reference``.

    Development-fold intervals are descriptive (model selection uses log loss); the confirmatory
    intervals come only from the locked test.
    """
    wide = _aligned(preds)
    y = wide["y"].to_numpy(int)
    W = B.country_weights(wide["country_id"].to_numpy(), reps, seed)
    rows = []
    for n in preds:
        if n == reference:
            continue
        res = B.primary_contrasts(y, wide[n].to_numpy(), wide[reference].to_numpy(), W, level)
        for metric, iv in res.items():
            rows.append({"model": n, "reference": reference, "metric": metric, **iv.as_dict()})
    return pd.DataFrame(rows)


def gradual_subset(preds: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """H1b scoring rows: declaration predictions with y = gradual declaration; abrupt-only positives dropped."""
    k = preds["k"].iloc[0]
    g = labels[(labels["stage"] == 1) & (labels["event"] == "declaration_dem") & (labels["k"] == k)][KEYS + ["y"]]
    m = preds.merge(g.rename(columns={"y": "y_gradual"}), on=KEYS, how="left", validate="one_to_one")
    keep = (m["y_gradual"] == 1) | (m["y"] == 0)
    return m.loc[keep].assign(y=lambda d: d["y_gradual"].astype(int), event="declaration_dem").drop(columns="y_gradual")


# ---------------------------------------------------------------------------
# Prediction store (results/dev/predictions, git-ignored Parquet)
# ---------------------------------------------------------------------------

def pred_name(model: str, feature_set: str, event: str, k: int, population: str) -> str:
    return f"{model}__{feature_set}__{event}__k{k}__{population}"


def save_preds(preds: pd.DataFrame, paths: Paths, name: str, **meta: Any) -> Path:
    d = paths.results / "dev" / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.parquet"
    preds.assign(**{f"meta_{k}": str(v) for k, v in meta.items()}).to_parquet(f, index=False)
    return f


def load_preds(paths: Paths, name: str) -> pd.DataFrame:
    return pd.read_parquet(paths.results / "dev" / "predictions" / f"{name}.parquet")
