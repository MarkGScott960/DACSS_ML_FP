"""Slide figures for the talks (plan section 12). Post-lock display code: reads saved score tables only.

Every function takes ``title=True``; ``title=False`` drops the figure-level title for slides. Every function takes the DataFrame(s) written by notebooks 13, 21, 22 and 30 and returns a matplotlib figure
(and saves it if ``path`` is given). Notebook ``4x_figures/40_talk_figures.ipynb`` calls them.

Model identity is fixed across every figure (validated categorical slots, all pairs pass CVD checks):
ridge clean = violet, ridge full = aqua, EDI momentum = orange, persistence = grey reference.
Each series is also named by a legend or a direct label, so identity never rests on color alone.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#ececec"
MUTED = "#c8c8c8"
SURFACE = "#ffffff"

# Two validated steps of the same hues (dataviz reference palette): light surface and dark surface (#191919).
_PALETTES = {
    "light": {"ridge_clean": "#6a4ce2", "ridge_full": "#00b894", "edi_momentum": "#f47230", "persistence": "#666666",
              "kitchen_sink": "#257de0", "gru": "#ec4647"},
    "dark": {"ridge_clean": "#9887ef", "ridge_full": "#00a888", "edi_momentum": "#e76624", "persistence": "#9c9c9c",
             "kitchen_sink": "#338ced", "gru": "#eb6263"},
}
_CHROME = {
    "light": {"TEXT": "#191919", "TEXT_2": "#666666", "GRID": "#ececec", "MUTED": "#c8c8c8", "SURFACE": "#ffffff"},
    "dark": {"TEXT": "#efefef", "TEXT_2": "#9c9c9c", "GRID": "#303030", "MUTED": "#474747", "SURFACE": "#191919"},
}
COLOUR = dict(_PALETTES["light"])
LABEL = {"persistence": "Lazy Forecaster (historical rate)", "edi_momentum": "Democracy-score momentum (the trend alone)",
         "ridge_clean": "Ridge, clean (warning signs only)", "ridge_full": "Ridge, full (warning signs + score trend)",
         "kitchen_sink": "Kitchen sink (every V-Dem indicator, LightGBM)", "stack_full": "Stacked ensemble, full"}
CLASS_LABEL = {"ridge": "Ridge", "lasso": "Lasso", "enet": "Elastic net", "spline_ridge": "Spline ridge",
               "rf": "Random forest", "lgbm": "LightGBM", "lgbm_additive": "LightGBM depth 1", "xgb": "XGBoost",
               "catboost": "CatBoost", "ebm": "EBM", "gru": "GRU", "stack": "Stack"}
FOCUS_SLOTS = {"DEU": "ridge_clean", "AUT": "edi_momentum", "ESP": "ridge_full", "EST": "kitchen_sink"}
FOCUS = {c: COLOUR[slot] for c, slot in FOCUS_SLOTS.items()}


def set_theme(name: str = "light") -> None:
    """Switch every figure (and the maps module) between the light and dark validated palettes.

    Dark is for the noir slide deck: chart surface #191919, inks and series steps from the dark column of the
    dataviz reference palette. Call ``set_theme("light")`` to go back.
    """
    import matplotlib as mpl
    from . import maps

    g = globals()
    for key, val in _CHROME[name].items():
        g[key] = val
    COLOUR.clear(); COLOUR.update(_PALETTES[name])
    FOCUS.clear(); FOCUS.update({c: COLOUR[slot] for c, slot in FOCUS_SLOTS.items()})
    mpl.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
                         "axes.edgecolor": MUTED, "legend.labelcolor": TEXT})
    maps.set_theme(name)


def _style(ax, grid_axis="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def _suptitle(fig, title: bool, text: str, **kw):
    """Figure-level title; title=False drops it (slide versions, where the slide heading carries the message)."""
    if title:
        fig.suptitle(text, **kw)


def _save(fig, path, dpi=200):
    if path is not None:
        fig.savefig(path, dpi=dpi, facecolor=SURFACE, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------------------------
# 1 · H1 verdict
# ----------------------------------------------------------------------------------------------
def h1_verdict(h1: pd.DataFrame, path: str | Path | None = None,
        title: bool = True):
    """Forest plot of the two H1 contrasts (ridge clean vs persistence), k = 1 and 2, locked test.

    H1 needed both intervals above zero at a horizon (pre-registration section 7).
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
    specs = [("brier_skill", "Probabilities: Brier skill vs the Lazy Forecaster\n(are the probabilities more accurate?)"),
             ("ap_ratio_diff", "Ranking: extra lift vs the Lazy Forecaster\n(gain in PR-AUC / base rate)")]
    for ax, (m, panel_title) in zip(axes, specs):
        for i, r in enumerate(h1.sort_values("k", ascending=False).itertuples(index=False)):
            est, lo, hi = getattr(r, f"{m}_estimate"), getattr(r, f"{m}_lo"), getattr(r, f"{m}_hi")
            ok = lo > 0
            col = COLOUR["ridge_clean"]
            ax.hlines(i, lo, hi, color=col, lw=2.2)
            ax.scatter(est, i, s=60, color=col if ok else SURFACE, edgecolors=col, linewidths=1.8, zorder=3)
            ax.text(hi, i + 0.22, f"  {est:.3f} [{lo:.3f}, {hi:.3f}]" + ("" if ok else "  includes 0"),
                    fontsize=7.5, color=TEXT_2, va="bottom", ha="right")
        ax.axvline(0, color=TEXT, lw=0.9)
        n = len(h1)
        ax.set_yticks(range(n), [f"k = {k} year{'s' if k > 1 else ''}" for k in sorted(h1.k, reverse=True)],
                      fontsize=9, color=TEXT)
        ax.set_ylim(-0.6, n - 0.2)
        ax.set_title(panel_title, loc="left", fontsize=9, color=TEXT)
        _style(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    _suptitle(fig, title, "H1 (confirmatory): ridge on warning signs vs the Lazy Forecaster, locked test 2005-2024. "
                 "Hollow dot = interval includes 0. Verdict: not supported.", x=0.0, ha="left", fontsize=10,
                 color=TEXT, y=1.04)
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------------------------------
# 2 · Interwar hindcast
# ----------------------------------------------------------------------------------------------
def interwar_paths(stage1: pd.DataFrame, k: int = 1, model: str = "ridge", path: str | Path | None = None,
        title: bool = True):
    """Onset-risk paths 1919-1939 from a model trained only on post-1945 data (notebook 30, stage 1)."""
    import matplotlib.pyplot as plt

    g = stage1[(stage1.k == k) & (stage1.model == model)]
    med = g.groupby("year").p.median()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for c, gg in g.groupby("country_text_id"):
        if c not in FOCUS:
            ax.plot(gg.year, gg.p, color=MUTED, lw=0.8, alpha=0.8, zorder=1)
    ax.plot(med.index, med.values, color=TEXT_2, lw=1.4, ls="--", zorder=2)
    ax.text(med.index.max() + 0.3, med.values[-1], "median interwar\ndemocracy", fontsize=7.5, color=TEXT_2,
            va="center")
    labels = []
    for c, col in FOCUS.items():
        gg = g[g.country_text_id == c].sort_values("year")
        if gg.empty:
            continue
        ax.plot(gg.year, gg.p, color=col, lw=2.4, zorder=3)
        ev = gg[gg.y == 1]
        ax.scatter(ev.year, ev.p, s=70, color=col, edgecolors=SURFACE, linewidths=1.5, zorder=4)
        last = gg.iloc[-1]
        ratio = last.p / med.loc[last.year] if med.loc[last.year] > 0 else np.nan
        labels.append([last.p, last.year, last.p, f"{last.country_name} {int(last.year)}: {100 * last.p:.0f}% "
                                                  f"({ratio:.0f}x the median)"])
    # spread label heights so they never overlap (minimum gap in data units), then draw with a leader line
    labels.sort()
    gap = 0.07 * max(g.p.max(), 1e-9)
    for i in range(1, len(labels)):
        labels[i][0] = max(labels[i][0], labels[i - 1][0] + gap)
    for ylab, x, y, txt in labels:
        ax.annotate(txt, (x, y), xytext=(x + 1.2, ylab), textcoords="data", fontsize=8, color=TEXT,
                    fontweight="bold", va="center", arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.6))
    ax.set_ylabel(f"P(episode recognized within {k} year{'s' if k > 1 else ''})", fontsize=9, color=TEXT_2)
    ax.set_xlabel("forecast origin (year)", fontsize=9, color=TEXT_2)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.set_xlim(1918.5, 1944)
    _style(ax)
    if title:
        ax.set_title("A model that has only seen 1945-2025, scoring every interwar democracy (grey lines). "
                 "Large dot: ERT recognizes an episode within the year.", loc="left", fontsize=9.5,
                     color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------------------------------
# 3 · The slide predicts the slide
# ----------------------------------------------------------------------------------------------
def slide_predicts_slide(lineup: pd.DataFrame, models=("persistence", "edi_momentum", "ridge_clean", "ridge_full"),
                         events=("declaration", "breakdown"), path: str | Path | None = None,
        title: bool = True):
    """Locked-test PR-AUC / base rate with 95% intervals by horizon (log scale; 1 = chance)."""
    import matplotlib.pyplot as plt

    titles = {"declaration": "Onset: ERT recognizes an autocratization episode",
              "breakdown": "Breakdown of democracy"}
    fig, axes = plt.subplots(1, len(events), figsize=(5.2 * len(events), 4.0), sharey=True)
    ks = sorted(lineup.k.unique())
    w = 0.8 / len(models)
    for ax, ev in zip(np.atleast_1d(axes), events):
        for j, m in enumerate(models):
            d = lineup[(lineup.event == ev) & (lineup.model == m)].set_index("k").reindex(ks)
            x = np.arange(len(ks)) + (j - (len(models) - 1) / 2) * w
            ax.vlines(x, d.ap_ratio_lo, d.ap_ratio_hi, color=COLOUR[m], lw=2, alpha=0.8)
            ax.scatter(x, d.ap_ratio, s=46, color=COLOUR[m], edgecolors=SURFACE, linewidths=1, zorder=3,
                       label=LABEL[m])
        ax.axhline(1, color=TEXT, lw=0.9)
        ax.text(len(ks) - 0.55, 1.03, "chance", fontsize=7.5, color=TEXT_2, va="bottom", ha="right")
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.set_xticks(range(len(ks)), [f"k = {k}" for k in ks])
        ax.set_title(titles.get(ev, ev), loc="left", fontsize=9.5, color=TEXT)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Lift over chance (PR-AUC / base rate; 1 = coin flip)", fontsize=9, color=TEXT_2)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="upper right")
    _suptitle(fig, title, "Locked test 2005-2024: the slide predicts the slide. Adding the EDI's own trajectory (full) beats "
                 "the warning signs alone at every horizon; momentum alone beats them for breakdowns.", x=0.0, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------------------------------
# 4 · Winner's curse
# ----------------------------------------------------------------------------------------------
def winners_curse(dev: pd.DataFrame, locked: pd.DataFrame, event: str = "declaration", feature_set: str = "clean",
                  ks=(1, 2), highlight=("gru", "ridge"), path: str | Path | None = None,
        title: bool = True):
    """Slope chart: rank by log loss in development (1970-2004 folds) vs on the locked test (2005-2024)."""
    import matplotlib.pyplot as plt

    suffix = f"_{feature_set}"
    fig, axes = plt.subplots(1, len(ks), figsize=(4.6 * len(ks), 4.6))
    hl_col = {"gru": COLOUR["gru"], "ridge": COLOUR["ridge_clean"]}   # red: a slot no other figure uses
    for ax, k in zip(np.atleast_1d(axes), ks):
        a = dev[(dev.event == event) & (dev.k == k) & dev.model.str.endswith(suffix)][["model", "log_loss"]]
        b = locked[(locked.event == event) & (locked.k == k) & locked.model.str.endswith(suffix)][["model", "log_loss"]]
        d = a.merge(b, on="model", suffixes=("_dev", "_lk"))
        d = d[~d.model.str.startswith("stack")]
        d["cls"] = d.model.str[: -len(suffix)]
        d["r_dev"] = d.log_loss_dev.rank(method="first")
        d["r_lk"] = d.log_loss_lk.rank(method="first")
        n = len(d)
        for r in d.itertuples(index=False):
            hl = r.cls in highlight
            col = hl_col.get(r.cls, MUTED)
            ax.plot([0, 1], [r.r_dev, r.r_lk], color=col, lw=2.6 if hl else 1.0, zorder=3 if hl else 1)
            ax.scatter([0, 1], [r.r_dev, r.r_lk], color=col, s=30 if hl else 12, zorder=4 if hl else 2)
            name = CLASS_LABEL.get(r.cls, r.cls)
            ax.text(-0.04, r.r_dev, name, ha="right", va="center", fontsize=8 if hl else 7,
                    color=TEXT if hl else TEXT_2, fontweight="bold" if hl else "normal")
            ax.text(1.04, r.r_lk, name, ha="left", va="center", fontsize=8 if hl else 7,
                    color=TEXT if hl else TEXT_2, fontweight="bold" if hl else "normal")
        ax.set_ylim(n + 0.6, 0.4)
        ax.set_xlim(-0.55, 1.55)
        ax.set_xticks([0, 1], ["Development\n1970-2004", "Locked test\n2005-2024"], fontsize=8.5)
        ax.set_yticks([])
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0, colors=TEXT)
        ax.set_title(f"k = {k} year{'s' if k > 1 else ''}", fontsize=9.5, color=TEXT)
    _suptitle(fig, title, "Winner's curse: rank by log loss (1 = best). The development winner (GRU) finished last on the "
                 "locked test; ridge held up.", x=0.0, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------------------------------
# 5 · ML vs theory
# ----------------------------------------------------------------------------------------------
def ml_vs_theory(lineup: pd.DataFrame, event: str = "declaration",
                 models=("ridge_clean", "ridge_full", "kitchen_sink"), path: str | Path | None = None,
        title: bool = True):
    """Theory-driven feature sets vs a kitchen sink of every V-Dem indicator: locked log loss by horizon."""
    import matplotlib.pyplot as plt

    ks = sorted(lineup[lineup.event == event].k.unique())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        d = lineup[(lineup.event == event) & (lineup.model == m)].set_index("k").reindex(ks)
        x = np.arange(len(ks)) + (j - (len(models) - 1) / 2) * w
        axes[0].vlines(x, d.ap_ratio_lo, d.ap_ratio_hi, color=COLOUR[m], lw=2, alpha=0.8)
        axes[0].scatter(x, d.ap_ratio, s=46, color=COLOUR[m], edgecolors=SURFACE, linewidths=1, zorder=3,
                        label=LABEL[m])
        axes[1].vlines(x, d.brier_skill_lo, d.brier_skill_hi, color=COLOUR[m], lw=2, alpha=0.8)
        axes[1].scatter(x, d.brier_skill, s=46, color=COLOUR[m], edgecolors=SURFACE, linewidths=1, zorder=3)
    axes[0].axhline(1, color=TEXT, lw=0.9)
    axes[0].set_yscale("log")
    axes[0].set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[0].set_title("Ranking: lift over chance (PR-AUC / base rate; 1 = coin flip)", loc="left", fontsize=9.5, color=TEXT)
    axes[1].axhline(0, color=TEXT, lw=0.9)
    axes[1].set_title("Odds: Brier skill vs the Lazy Forecaster (0 = no better)", loc="left", fontsize=9.5,
                      color=TEXT)
    for ax in axes:
        ax.set_xticks(range(len(ks)), [f"k = {k}" for k in ks])
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    _suptitle(fig, title, "Machine learning vs theory, onset, locked test 2005-2024: a kitchen sink of every V-Dem indicator "
                 "roughly matches the theory-driven full set.", x=0.0, ha="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    return _save(fig, path)
