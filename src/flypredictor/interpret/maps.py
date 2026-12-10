"""World maps of present-day risk: a static PNG (matplotlib) and an interactive HTML page (plotly).

Post-lock display code (plan section 12). Nothing here fits a model or reads locked-window data.

Input contract: a long table with one row per country x horizon x model x stage

    country_text_id, country_name, k, model, stage, p, lo, hi

* ``model``: ``"ridge_clean"`` or ``"ridge_full"`` (any labels work; ``MODEL_LABEL`` names the known ones)
* ``stage``: ``"onset"`` (democracy not in a recognized episode; P(ERT recognizes an episode within k years))
  or ``"in_episode"`` (democracy inside a recognized episode; P(breakdown within k years))
* ``lo`` / ``hi``: 95% country-clustered bootstrap interval

Geometry: Natural Earth 1:110m admin-0 countries (public domain), recoded to V-Dem
``country_text_id`` and bundled in ``assets/`` so no download or GIS library is needed.
Small states that 1:110m drops (Cabo Verde, Mauritius, Malta, ...) are drawn as dots.

Color: both stages use the same probability bins on an ordinal scale, blue for onset risk
and orange for in-episode breakdown risk (two sequential contexts, two hues); grey = not scored.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = Path(__file__).resolve().parent / "assets"

BINS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 1.0000001]
BIN_LABELS = ["< 2%", "2-5%", "5-10%", "10-20%", "20-40%", "40% +"]
# Ordinal ramps (lightest step clears 2:1 on white): blue steps 250-700, orange steps of the same lightness band.
BLUE = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
ORANGE = ["#fcd2b8", "#f9ad84", "#f68a52", "#f47230", "#c9551a", "#8f3a0f"]
NOT_SCORED = "#e3e3e3"
BORDER = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
# Model identity (shared with talk_figures): violet = ridge clean, aqua = ridge full. Not blue/orange, which the
# map uses for the two stages.
MODEL_COLOUR = {"ridge_clean": "#6a4ce2", "ridge_full": "#00b894"}
SURFACE = "#ffffff"

_THEMES = {
    "light": dict(BLUE=list(BLUE), ORANGE=list(ORANGE), NOT_SCORED=NOT_SCORED, BORDER=BORDER, TEXT=TEXT, TEXT_2=TEXT_2,
                  SURFACE="#ffffff", MODEL_COLOUR={"ridge_clean": "#6a4ce2", "ridge_full": "#00b894"}),
    # Dark surface: low risk recedes into the background (dark step), high risk is brightest.
    "dark": dict(BLUE=["#1b64be", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"],
                 ORANGE=["#a8461a", "#c9551a", "#e76624", "#f68a52", "#f9ad84", "#fcd2b8"],
                 NOT_SCORED="#383838", BORDER="#191919", TEXT="#efefef", TEXT_2="#9c9c9c", SURFACE="#191919",
                 MODEL_COLOUR={"ridge_clean": "#9887ef", "ridge_full": "#00a888"}),
}


def set_theme(name: str = "light") -> None:
    """Light (default) or dark (noir slide deck) colors for every map and interval plot."""
    g = globals()
    for key, val in _THEMES[name].items():
        if key == "MODEL_COLOUR":
            MODEL_COLOUR.clear(); MODEL_COLOUR.update(val)
        else:
            g[key] = list(val) if isinstance(val, list) else val

MODEL_LABEL = {"ridge_clean": "Ridge, clean features (H1 model)",
               "ridge_full": "Ridge, full features (adds the democracy score's own trend)"}
STAGE_LABEL = {"onset": "Onset risk: ERT recognizes an autocratization episode",
               "in_episode": "Already in an episode: breakdown of democracy"}


@lru_cache(maxsize=1)
def world() -> dict:
    """Bundled 1:110m world geometry, feature ids = V-Dem country_text_id."""
    return json.loads((ASSETS / "world_110m_vdem.geojson").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def small_states() -> pd.DataFrame:
    return pd.read_csv(ASSETS / "small_states.csv")


def bin_index(p) -> np.ndarray:
    """Index into BINS / BIN_LABELS for each probability."""
    return np.clip(np.digitize(np.asarray(p, float), BINS[1:-1], right=False), 0, len(BIN_LABELS) - 1)


def check_table(risk: pd.DataFrame) -> pd.DataFrame:
    need = {"country_text_id", "country_name", "k", "model", "stage", "p", "lo", "hi"}
    missing = need - set(risk.columns)
    if missing:
        raise ValueError(f"risk table is missing columns {sorted(missing)}")
    bad = set(risk["stage"]) - set(STAGE_LABEL)
    if bad:
        raise ValueError(f"unknown stage values {sorted(bad)}")
    dup = risk.duplicated(["country_text_id", "k", "model"])
    if dup.any():
        raise ValueError("a country appears twice for one k and model (it must be onset OR in_episode)")
    return risk


# ----------------------------------------------------------------------------------------------
# Static map (matplotlib)
# ----------------------------------------------------------------------------------------------
def _rings(geom: dict):
    if geom["type"] == "Polygon":
        yield from geom["coordinates"][:1]
        for hole in geom["coordinates"][1:]:
            yield hole
    elif geom["type"] == "MultiPolygon":
        for poly in geom["coordinates"]:
            yield from poly


def _draw_panel(ax, sub: pd.DataFrame, title: str) -> None:
    from matplotlib.collections import PolyCollection

    colour = {}
    for r in sub.itertuples(index=False):
        ramp = BLUE if r.stage == "onset" else ORANGE
        colour[r.country_text_id] = ramp[int(bin_index([r.p])[0])]
    verts, faces = [], []
    for f in world()["features"]:
        c = colour.get(f["id"], NOT_SCORED)
        for ring in _rings(f["geometry"]):
            verts.append(np.asarray(ring))
            faces.append(c)
    ax.add_collection(PolyCollection(verts, facecolors=faces, edgecolors=BORDER, linewidths=0.3))
    ss = small_states()
    ss = ss[ss.code.isin(colour)]
    if len(ss):
        ax.scatter(ss.lon, ss.lat, s=22, c=[colour[c] for c in ss.code], edgecolors=TEXT_2, linewidths=0.4, zorder=3)
    ax.set_xlim(-170, 190)
    ax.set_ylim(-58, 84)
    ax.set_aspect(1.15)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)


def _legend(fig, ax_anchor, ramp, title, x0) -> None:
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(ramp, BIN_LABELS)]
    fig.legend(handles=handles, title=title, loc="lower left", bbox_to_anchor=(x0, 0.035), ncol=6, frameon=False,
               fontsize=8, title_fontsize=8.5, handlelength=1.6, columnspacing=0.9)


def static_map(risk: pd.DataFrame, k: int, models=("ridge_clean", "ridge_full"), origin: int = 2025,
               path: str | Path | None = None, dpi: int = 200, title: bool = True):
    """Side-by-side world maps (one panel per model) for horizon ``k``. Returns the figure."""
    import matplotlib.pyplot as plt

    risk = check_table(risk)
    fig, axes = plt.subplots(1, len(models), figsize=(7.2 * len(models), 4.6))
    for ax, m in zip(np.atleast_1d(axes), models):
        sub = risk[(risk.k == k) & (risk.model == m)]
        _draw_panel(ax, sub, MODEL_LABEL.get(m, m))
    if title:
        fig.suptitle(f"Model output, origin {origin}: probability of each event within {k} year{'s' if k > 1 else ''} "
                     f"(grey: not scored, i.e. not a democracy in {origin})", x=0.01, ha="left", fontsize=11,
                     color=TEXT)
    _legend(fig, None, BLUE, "Democracies not in an episode: P(ERT recognizes an autocratization episode)", 0.01)
    _legend(fig, None, ORANGE, "Democracies already in an episode: P(breakdown of democracy)", 0.51)
    fig.text(0.01, 0.008, "Episode status from ERT v16, not from this model. Intervals: see the interval plot. "
             "Small states drawn as dots. Map: Natural Earth 1:110m.", ha="left", va="bottom", fontsize=7, color=TEXT_2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88 if title else 0.93, bottom=0.17, wspace=0.03)
    if path is not None:
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    return fig


def interval_plot(risk: pd.DataFrame, k: int, models=("ridge_clean", "ridge_full"), top: int | None = 20,
                  always: tuple[str, ...] = ("USA",), path: str | Path | None = None, dpi: int = 200):
    """Point estimate and 95% interval for each model, onset and in-episode countries in separate panels.

    ``top`` keeps the countries with the highest risk under either model (plus ``always``); None = all.
    """
    import matplotlib.pyplot as plt

    risk = check_table(risk)
    d = risk[(risk.k == k) & risk.model.isin(models)]
    colours = {m: MODEL_COLOUR.get(m) for m in models}
    panels = [s for s in ("onset", "in_episode") if (d.stage == s).any()]
    rows_per = {}
    for s in panels:
        g = d[d.stage == s]
        order = g.groupby("country_text_id").p.max().sort_values(ascending=False)
        keep = list(order.index[:top]) if top else list(order.index)
        keep += [c for c in always if c in order.index and c not in keep]
        rows_per[s] = order.loc[keep].sort_values().index.tolist()
    heights = [max(len(rows_per[s]), 3) for s in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.5, 0.24 * sum(heights) + 1.6),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, s in zip(axes[:, 0], panels):
        g = d[d.stage == s]
        ys = {c: i for i, c in enumerate(rows_per[s])}
        names = g.drop_duplicates("country_text_id").set_index("country_text_id").country_name
        for j, m in enumerate(models):
            gm = g[(g.model == m) & g.country_text_id.isin(ys)]
            y = gm.country_text_id.map(ys).to_numpy() + (j - (len(models) - 1) / 2) * 0.28
            col = colours[m]
            ax.hlines(y, gm.lo, gm.hi, color=col, lw=1.6, alpha=0.75)
            ax.scatter(gm.p, y, s=26, color=col, edgecolors=SURFACE, linewidths=0.8, zorder=3,
                       label=MODEL_LABEL.get(m, m))
        ax.set_yticks(range(len(ys)), [str(names.get(c, c))[:28] for c in ys], fontsize=7.5, color=TEXT)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8, colors=TEXT_2)
        ax.set_title(STAGE_LABEL[s] + f", within {k} year{'s' if k > 1 else ''}", loc="left", fontsize=9, color=TEXT)
    axes[-1, 0].set_xlabel("predicted probability (dot) with 95% country-clustered bootstrap interval", fontsize=8,
                           color=TEXT_2)
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
    return fig


# ----------------------------------------------------------------------------------------------
# Interactive map (plotly)
# ----------------------------------------------------------------------------------------------
def _stepped(ramp: list[str]) -> list:
    n = len(ramp)
    scale = []
    for i, c in enumerate(ramp):
        scale += [[i / n, c], [(i + 1) / n, c]]
    return scale


def _hover(r) -> str:
    what = "P(episode recognized)" if r.stage == "onset" else "P(breakdown, already in episode)"
    return (f"<b>{r.country_name}</b><br>{what} within {int(r.k)} yr: <b>{100 * r.p:.1f}%</b>"
            f"<br>95% interval {100 * r.lo:.1f}% to {100 * r.hi:.1f}%")


def interactive_map(risk: pd.DataFrame, ks=(1, 2, 5), models=("ridge_clean", "ridge_full"), origin: int = 2025,
                    path: str | Path | None = None):
    """One HTML page: a panel per model, buttons to switch the horizon, hover shows estimate and interval."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    risk = check_table(risk)
    n = len(BIN_LABELS)
    fig = make_subplots(rows=1, cols=len(models), specs=[[{"type": "geo"}] * len(models)],
                        subplot_titles=[MODEL_LABEL.get(m, m) for m in models], horizontal_spacing=0.01)
    ss = small_states()
    # Grey base layer drawn from the bundled geometry, so the page needs no map tiles from the internet
    # (plotly's own base map is switched off below; scored countries are drawn on top of this layer).
    all_ids = [f["id"] for f in world()["features"]]
    for col in range(1, len(models) + 1):
        fig.add_trace(go.Choropleth(geojson=world(), featureidkey="id", locations=all_ids, z=[0] * len(all_ids),
                                    colorscale=[[0, NOT_SCORED], [1, NOT_SCORED]], showscale=False,
                                    marker_line_color=BORDER, marker_line_width=0.4, hoverinfo="skip",
                                    name="not scored"), row=1, col=col)
    n_base = len(fig.data)
    traces_per_k = []
    for ki, k in enumerate(ks):
        idx = []
        for col, m in enumerate(models, start=1):
            sub = risk[(risk.k == k) & (risk.model == m)].copy()
            sub["z"] = bin_index(sub.p)
            sub["hover"] = sub.apply(_hover, axis=1)
            for stage, ramp, cax in (("onset", BLUE, "coloraxis"), ("in_episode", ORANGE, "coloraxis2")):
                s = sub[sub.stage == stage]
                fig.add_trace(go.Choropleth(geojson=world(), featureidkey="id", locations=s.country_text_id, z=s.z,
                                            coloraxis=cax, text=s.hover, hovertemplate="%{text}<extra></extra>",
                                            marker_line_color=BORDER, marker_line_width=0.4, visible=ki == 0,
                                            name=f"{stage} k={k}"), row=1, col=col)
                idx.append(len(fig.data) - 1)
                dots = s.merge(ss, left_on="country_text_id", right_on="code")
                fig.add_trace(go.Scattergeo(lon=dots.lon, lat=dots.lat, text=dots.hover, mode="markers",
                                            hovertemplate="%{text}<extra></extra>", visible=ki == 0, showlegend=False,
                                            marker=dict(size=7, color=dots.z, coloraxis=cax,
                                                        line=dict(color=TEXT_2, width=0.5))), row=1, col=col)
                idx.append(len(fig.data) - 1)
        traces_per_k.append(idx)
    buttons = []
    for ki, k in enumerate(ks):
        vis = [True] * n_base + [False] * (len(fig.data) - n_base)
        for i in traces_per_k[ki]:
            vis[i] = True
        buttons.append(dict(label=f"within {k} year{'s' if k > 1 else ''}", method="update", args=[{"visible": vis}]))
    tick = dict(tickvals=[i + 0.5 for i in range(n)], ticktext=BIN_LABELS, len=0.42, thickness=12, x=1.0)
    fig.update_layout(
        coloraxis=dict(colorscale=_stepped(BLUE), cmin=0, cmax=n,
                       colorbar=dict(title=dict(text="Onset risk", side="top"), y=0.78, **tick)),
        coloraxis2=dict(colorscale=_stepped(ORANGE), cmin=0, cmax=n,
                        colorbar=dict(title=dict(text="Breakdown risk<br>(in episode)", side="top"), y=0.25, **tick)),
        updatemenus=[dict(type="buttons", direction="right", x=0.0, y=1.13, xanchor="left", buttons=buttons,
                          showactive=True)],
        title=dict(text=f"Model output, origin {origin}. Grey: not scored (not a democracy). "
                        f"Episode status from ERT v16. Hover for the estimate and its 95% interval.",
                   x=0.01, y=0.98, font=dict(size=13, color=TEXT)),
        margin=dict(l=10, r=10, t=90, b=10), height=520, paper_bgcolor=SURFACE,
        font=dict(family="Arial, sans-serif", color=TEXT))
    fig.update_geos(visible=False, projection_type="natural earth", lataxis_range=[-58, 85], bgcolor=SURFACE)
    if path is not None:
        write_offline_html(fig, path)
    return fig


# plotly.js downloads its own world outline (cdn.plot.ly/.../world_110m.json) for every geo subplot, even with
# the base map hidden. Pre-registering an empty topology under that name stops the download, so the page renders
# from the bundled geometry alone, with no internet connection (useful in a lecture room).
_EMPTY_TOPO = json.dumps({"type": "Topology", "arcs": [], "objects": {
    o: {"type": "GeometryCollection", "geometries": []}
    for o in ("land", "ocean", "lakes", "rivers", "coastlines", "countries", "subunits")}})


def write_offline_html(fig, path) -> None:
    html = fig.to_html(include_plotlyjs=True, full_html=True)
    shim = f"<script>window.PlotlyGeoAssets = {{topojson: {{world_110m: {_EMPTY_TOPO}}}}};</script>"
    Path(path).write_text(html.replace("<head>", "<head>" + shim, 1), encoding="utf-8")
