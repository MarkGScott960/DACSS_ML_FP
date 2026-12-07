"""GRU over each country's recent history (plan 6.2, item 5; pre-registration section 7).

For a row (country c, origin t) the network reads the ``window`` most recent years of c's
engineered features, t - window + 1 .. t, oldest first, and outputs P(event within k years).
Only years <= t enter, so the model sees exactly what a forecaster at t could see. Years that
are missing from the panel (before independence, coding gaps) are zero-filled and flagged by a
per-step "present" indicator.

Preprocessing is fit on the training rows only (``FeaturePreprocessor``: median imputation,
group missingness indicators, standardisation) and then applied to every panel year used as
history. The two regime-group indicators of the forecast row (electoral / closed autocracy;
decision D-24) are appended to every step; both are 0 on scored rows.

Design choices (implementation, open to override)
-------------------------------------------------
* Unidirectional, many-to-one, final hidden state -> dropout -> linear logit.
* Loss: binary cross-entropy, no class reweighting (plan 6.5). AdamW, gradient clipping at 1.
* A fixed number of epochs is a tuned hyperparameter (no inner early-stopping split: the
  development blocks hold too few events to carve out another validation set).
* Random search over hidden size, layers, dropout, learning rate, weight decay, epochs, batch
  size and window length (``grids.draw_params('gru')``), with seed 1; the selected
  configuration is re-run with the five seeds in ``cfg['seeds']['neural']`` (D-21).
  ``SeedAverage`` averages the five seeds' probabilities: that average is the GRU forecast
  scored in the locked test, and the per-seed scores are reported beside it.

Runs on the GPU when one is visible and ``device='auto'``; otherwise on the CPU with
``threads`` threads (1 inside parallel tuning jobs).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..data.features import FeaturePreprocessor, column_groups, coverage_rule_groups
from .trees import group_indicators

KEYS = ["country_id", "year"]


def _torch():
    import torch
    return torch


class _Net:  # built lazily so importing this module does not need torch
    @staticmethod
    def build(n_in: int, hidden: int, layers: int, dropout: float):
        torch = _torch()
        nn = torch.nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(n_in, hidden, num_layers=layers, batch_first=True,
                                  dropout=dropout if layers > 1 else 0.0)
                self.drop = nn.Dropout(dropout)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x):
                _, h = self.gru(x)
                return self.head(self.drop(h[-1])).squeeze(-1)

        return Net()


class GRUModel:
    """fit / predict_proba on harness frames; ``panel`` = ``DevData.feats`` (all country-years)."""

    def __init__(self, cfg: dict[str, Any], columns: list[str], params: dict[str, Any], panel: pd.DataFrame,
                 seed: int = 1, device: str = "auto", threads: int = 1):
        self.cfg, self.columns, self.params = cfg, list(columns), dict(params)
        self.panel, self.seed, self.device, self.threads = panel, int(seed), device, int(threads)

    # --- sequences -----------------------------------------------------------------------
    def _index(self):
        if not hasattr(self, "_pos"):
            p = self.panel[KEYS].reset_index(drop=True)
            self._pos = pd.Series(np.arange(len(p)), index=pd.MultiIndex.from_frame(p))
        return self._pos

    def _sequences(self, X: pd.DataFrame) -> np.ndarray:
        W = int(self.params["window"])
        Zp = self._Zpanel
        pos = self._index()
        n, F = len(X), Zp.shape[1]
        out = np.zeros((n, W, F + 1), np.float32)
        c = X["country_id"].to_numpy()
        t = X["year"].to_numpy()
        for j in range(W):                                    # step j = year t - (W - 1 - j)
            yrs = t - (W - 1 - j)
            idx = pos.reindex(pd.MultiIndex.from_arrays([c, yrs])).to_numpy()
            ok = ~np.isnan(idx)
            out[ok, j, :F] = Zp[idx[ok].astype(int)]
            out[ok, j, F] = 1.0
        G = group_indicators(X).astype(np.float32)
        return np.concatenate([out, np.repeat(G[:, None, :], W, axis=1)], axis=2)

    # --- fit / predict -----------------------------------------------------------------
    def _dev(self):
        torch = _torch()
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def fit(self, X: pd.DataFrame, y) -> "GRUModel":
        torch = _torch()
        torch.set_num_threads(max(1, self.threads))
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.pre_ = FeaturePreprocessor(self.columns, column_groups(self.cfg), coverage_rule_groups(self.cfg)).fit(X)
        self._Zpanel = self.pre_.transform(self.panel).astype(np.float32)
        S = self._sequences(X)
        yv = np.asarray(y, np.float32)
        dev = self._dev()
        p = self.params
        self.net_ = _Net.build(S.shape[2], int(p["hidden"]), int(p["layers"]), float(p["dropout"])).to(dev)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
        lossf = torch.nn.BCEWithLogitsLoss()
        St, yt = torch.from_numpy(S).to(dev), torch.from_numpy(yv).to(dev)
        bs = int(p["batch_size"])
        self.net_.train()
        for _ in range(int(p["epochs"])):
            order = rng.permutation(len(S))
            for b in range(0, len(S), bs):
                i = torch.from_numpy(order[b:b + bs]).to(dev)
                opt.zero_grad()
                loss = lossf(self.net_(St[i]), yt[i])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
        self.net_.eval()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        torch = _torch()
        S = torch.from_numpy(self._sequences(X)).to(self._dev())
        with torch.no_grad():
            out = []
            for b in range(0, len(S), 4096):
                out.append(torch.sigmoid(self.net_(S[b:b + 4096])).cpu().numpy())
        return np.concatenate(out).astype(float) if out else np.zeros(0)

    def __getstate__(self):                                  # keep pickles small for joblib workers
        d = self.__dict__.copy()
        d.pop("_pos", None)
        return d


class SeedAverage:
    """Average of the same configuration fit with several seeds (D-21: GRU re-run with 5 seeds)."""

    def __init__(self, make_one, seeds):
        self.make_one, self.seeds = make_one, list(seeds)

    def fit(self, X, y) -> "SeedAverage":
        self.models_ = [self.make_one(s).fit(X, y) for s in self.seeds]
        return self

    def predict_proba(self, X) -> np.ndarray:
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)

    def predict_proba_each(self, X) -> np.ndarray:
        return np.column_stack([m.predict_proba(X) for m in self.models_])


def make_gru(cfg, columns, params, panel, seed: int = 1, device: str = "cpu", threads: int = 1) -> GRUModel:
    """Module-level factory (picklable)."""
    return GRUModel(cfg, columns, params, panel, seed=seed, device=device, threads=threads)
