"""Locked-test runner (plan 7.3 step 8; pre-registration sections 2 and 6).

Mirrors ``harness.run_dev`` exactly, but on the locked schedule from ``Lockbox.folds``:

* **annual** (primary, D-07b): for every origin t in 2005-2024, train on the population's rows
  with origins <= t - 1 - k - lag, hyperparameters frozen from development, predict origin t.
* **frozen** (sensitivity): one fit on origins <= 2005 - 1 - k - lag, predict 2005-2024.

Each fit is followed by intercept updating on the last ``recalibration_window`` years of known
democracy training rows (D-18, D-25), as in development. Every locked run is registered in the
lockbox ledger *before* anything is computed (``Lockbox.record``), and its predictions are saved
immediately; re-running a notebook loads the saved predictions instead of scoring again. If a
run was registered but its predictions were never written (a crash mid-run), the rerun is
logged with that reason.

Prediction store: ``results/locked/predictions/{model}__{feature_set}__{event}__k{k}__{refit}.parquet``
(git-ignored Parquet; the ledger and the score tables are committed).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .harness import KEYS, PRED_COLS, DevData, training_frame
from .lockbox import Lockbox
from .recalibration import apply_shift, intercept_shift


def locked_scoring_frame(data: DevData, event: str, k: int) -> pd.DataFrame:
    """Observable stage-1 rows of the scored event (all origins; locked folds cut them)."""
    lab = data.labels
    r = lab[(lab["stage"] == 1) & (lab["event"] == event) & (lab["k"] == k) & lab["observable"]]
    r = r[KEYS + ["y"]].merge(data.feats, on=KEYS, how="left", validate="one_to_one")
    return r.sort_values(KEYS).reset_index(drop=True)


def _one_fold(make_model, tr: pd.DataFrame, ev: pd.DataFrame, fold, event, k, window, return_model=False):
    ytr = tr["y"].to_numpy(int)
    model = make_model().fit(tr, ytr)
    p_raw = np.asarray(model.predict_proba(ev), float).reshape(len(ev))
    shift = 0.0
    if window:
        recent = tr[(tr["pop_group"] == "democracy" if "pop_group" in tr else True)
                    & (tr["year"] > fold.train_last_origin - window)]
        if len(recent) and 0 < recent["y"].mean() < 1:
            shift = intercept_shift(np.asarray(model.predict_proba(recent), float).reshape(len(recent)),
                                    recent["y"].to_numpy(int))
    out = pd.DataFrame({"country_id": ev["country_id"].to_numpy(), "year": ev["year"].to_numpy(), "event": event,
                        "k": k, "fold": fold.name, "config_id": 0, "y": ev["y"].to_numpy(int), "p_raw": p_raw,
                        "p": apply_shift(p_raw, shift) if shift else p_raw, "shift": shift,
                        "train_last_origin": fold.train_last_origin, "train_rows": len(tr),
                        "train_events": int(ytr.sum())})
    return (out, model) if return_model else out


def run_locked(make_model: Callable[[], Any], data: DevData, event: str, k: int, population: str, box: Lockbox,
               refit: str = "annual", n_jobs: int = 1, recalibrate: bool = True) -> pd.DataFrame:
    """Locked-window predictions for one fixed configuration. Does NOT touch the ledger (see ``locked_task``)."""
    window = int(data.cfg["evaluation"].get("recalibration_window", 0)) if recalibrate else 0
    score = locked_scoring_frame(data, event, k)
    train = training_frame(data, event, k, population)
    jobs = []
    for fold in box.folds(k, event, refit):
        tr_mask, _ = box.masks(train, fold)
        _, ev_mask = box.masks(score, fold)
        if not ev_mask.any():
            continue
        jobs.append((train[tr_mask], score[ev_mask], fold))
    if n_jobs == 1:
        parts = [_one_fold(make_model, tr, ev, f, event, k, window) for tr, ev, f in jobs]
    else:
        parts = Parallel(n_jobs=n_jobs)(delayed(_one_fold)(make_model, tr, ev, f, event, k, window) for tr, ev, f in jobs)
    return pd.concat(parts, ignore_index=True)


def locked_name(model: str, feature_set: str, event: str, k: int, refit: str) -> str:
    return f"{model}__{feature_set}__{event}__k{k}__{refit}"


def locked_path(root: Path, name: str) -> Path:
    return Path(root) / "results" / "locked" / "predictions" / f"{name}.parquet"


def locked_task(box: Lockbox, model: str, feature_set: str, event: str, k: int, refit: str,
                compute: Callable[[], pd.DataFrame], **meta: Any) -> pd.DataFrame:
    """Score one (model, feature set, event, k, refit) once: ledger entry, compute, save. Re-runs load the file."""
    name = locked_name(model, feature_set, event, k, refit)
    f = locked_path(box.root, name)
    if f.is_file():
        return pd.read_parquet(f)
    previous = [e for e in box._ledger() if e.get("model") == model and e.get("feature_set") == feature_set
                and e.get("event") == event and e.get("k") == int(k) and e.get("refit") == refit]
    reason = "previous run registered but interrupted before its predictions were saved (no scores computed)" if previous else None
    box.record(model, feature_set, event, k, refit, rerun_reason=reason, **{k_: str(v) for k_, v in meta.items()})
    preds = compute()
    f.parent.mkdir(parents=True, exist_ok=True)
    preds.assign(**{f"meta_{k_}": str(v) for k_, v in meta.items()}).to_parquet(f, index=False)
    return preds


def load_locked(root: Path, model: str, feature_set: str, event: str, k: int, refit: str = "annual") -> pd.DataFrame:
    return pd.read_parquet(locked_path(root, locked_name(model, feature_set, event, k, refit)))


def has_locked(root: Path, model: str, feature_set: str, event: str, k: int, refit: str = "annual") -> bool:
    return locked_path(root, locked_name(model, feature_set, event, k, refit)).is_file()


def aligned(preds: dict[str, pd.DataFrame], y_col: str = "y") -> pd.DataFrame:
    """Wide table (keys, y, one column per model) on rows every model scored; refuses mismatched rows."""
    names = list(preds)
    base = preds[names[0]][KEYS + [y_col]].copy()
    for n in names:
        p = preds[n]
        if len(p) != len(base):
            raise ValueError(f"{n}: {len(p)} rows, expected {len(base)}")
        base = base.merge(p[KEYS + ["p"]].rename(columns={"p": n}), on=KEYS, how="left", validate="one_to_one")
        if base[n].isna().any():
            raise ValueError(f"{n}: predictions missing for some rows")
    return base
