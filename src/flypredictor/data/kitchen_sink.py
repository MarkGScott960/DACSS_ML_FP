"""Kitchen-sink feature set (exploratory E4; plan 6.2, item 6).

"All V-Dem indicators, with the same lag rules": every V-Dem point estimate whose name starts
with ``v2`` (indicators and indices; the ``_codelow``/``_codehigh``/``_sd``/``_mean``/``_osp``/
``_ord``/``_nr`` variants and multiple-choice category columns ``_0``, ``_1``, ... are left out),
plus the two coup counts with their coverage rule. Each enters as level, 1-year change and
3-year change, built exactly like the theory-driven features (``features._lag``: a change is
missing unless both years exist; only years <= t are used).

Variables that are mostly missing in development democracy rows (more than
``max_missing_share``, default 50%) are dropped, because a tree cannot learn anything from
them before 2005; the share is computed on predictors only (no outcome is read).

The columns are prefixed ``ks__`` so they never collide with the theory-driven ones.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from .features import COUP_COVERAGE_START, KEYS, _lag

DROP_SUFFIX = re.compile(r"_(codelow|codehigh|sd|mean|osp|ord|nr|\d+)$")


def candidate_vars(vdem: pd.DataFrame) -> list[str]:
    return [c for c in vdem.columns
            if c.startswith("v2") and not DROP_SUFFIX.search(c) and pd.api.types.is_numeric_dtype(vdem[c])]


def build_kitchen_sink(vdem: pd.DataFrame, feats: pd.DataFrame, cfg: dict[str, Any],
                       max_missing_share: float = 0.5, dtype=np.float32) -> pd.DataFrame:
    """Keys + kitchen-sink columns for every row of ``feats`` (the theory-driven feature panel)."""
    keys = feats[KEYS + ["stage"]]
    vars_ = candidate_vars(vdem)
    v = keys[KEYS].merge(vdem[KEYS + vars_].astype({c: np.float32 for c in vars_}), on=KEYS, how="left",
                         validate="one_to_one")
    dev = (keys["stage"].fillna(0).to_numpy() > 0) & (keys["year"].to_numpy() <= int(cfg["splits"]["dev_last_origin"]))
    miss = v.loc[dev, vars_].isna().mean()
    vars_ = [c for c in vars_ if miss[c] <= max_missing_share]
    df = v[KEYS + vars_].sort_values(KEYS).reset_index(drop=True)
    l1, l3 = _lag(df, vars_, 1), _lag(df, vars_, 3)
    X = df[vars_].to_numpy(float)
    out = {"country_id": df["country_id"].to_numpy(), "year": df["year"].to_numpy()}
    cols = {}
    for j, c in enumerate(vars_):
        cols[f"ks__{c}"] = X[:, j]
        cols[f"ks__{c}__d1"] = X[:, j] - l1[c].to_numpy(float)
        cols[f"ks__{c}__d3"] = X[:, j] - l3[c].to_numpy(float)
    # coups: same coverage rule as the theory-driven set
    for c in ("e_pt_coup", "e_pt_coup_attempts"):
        if c in vdem:
            pre = df["year"].to_numpy() < COUP_COVERAGE_START
            x = keys[KEYS].merge(vdem[KEYS + [c]], on=KEYS, how="left").sort_values(KEYS)[c].to_numpy(float)
            cols[f"ks__{c}"] = np.where(pre, 0.0, x)
    cols["ks__coup_precoverage"] = (df["year"].to_numpy() < COUP_COVERAGE_START).astype(float)
    ks = pd.DataFrame({**out, **{k: np.asarray(v_, dtype) for k, v_ in cols.items()}})
    return ks


def kitchen_sink_columns(ks: pd.DataFrame) -> list[str]:
    return [c for c in ks.columns if c.startswith("ks__")]
