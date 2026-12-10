# FlyPredictor · Forecasting Democratic Backsliding

DACSS 756 (Machine Learning) final project, Mark Scott, UMass Amherst.

Forecasting, for the world's democracies, whether a backsliding episode will begin within *k* years and whether democracy will break down. Data: V-Dem v16 and the Episodes of Regime Transformation (ERT) v16. Framing: Paxton's account of fascism as a process with warning signs.

* **Plan of record:** [`docs/plan_of_record.md`](docs/plan_of_record.md)
* **Decisions** (none pending; ready to freeze): [`docs/decisions_log.md`](docs/decisions_log.md)
* **Progress:** [`docs/progress_log.md`](docs/progress_log.md)
* **After the course:** [`docs/roadmap.md`](docs/roadmap.md)
* **Pre-registration (draft):** [`prereg/preregistration.md`](prereg/preregistration.md)

**Current phase (2026-12-08):** every model run and the locked test scored once (`locked-run`); robustness notebooks 30-33 run. Headline: the one confirmatory hypothesis (H1) is **not supported**. Clean ridge ranks onsets well above chance (PR-AUC / base rate 5.1 at *k* = 1), but its Brier skill over persistence has intervals that include 0 at *k* = 1 and 2. Now: present-day map with both ridge models (34), talk figures (40), then the paper.

---

## Setup (Windows, once)

Run everything from the repository root (`DACSS_ML_FP`).

### 0 · Archive the conflict study in git

The commit before "deleted everything" holds Study 1. Tag it so it is one command away:

```powershell
git log --oneline -5                     # find the commit just before the deletion
git tag conflict-final <that-hash>
git push origin conflict-final
```

### 1 · Python (3.14)

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pip freeze > requirements-lock.txt       # commit this file
```

If `pyreadr` has no wheel for your Python version, remove it from `requirements.txt` and set `rdata_conversion: r` in `config/project.yaml`. R then does the conversion.

In VS Code, select the `.venv` interpreter as the notebook kernel.

### 2 · R (for ERT)

ERT's `get_eps` (used for the real-time states, threshold variants and v10 relabelling) is R-only and contains C++ code, so it needs **Rtools** matching your R version: <https://cran.r-project.org/bin/windows/Rtools/>.

```powershell
Rscript R/setup.R
```

This creates a project-local R library with `renv`, installs the pinned packages (ERT at commit `7fd51ce`, `nanoparquet`, `jsonlite`, …) and writes `renv.lock`. Commit `renv.lock`, `.Rprofile`, `renv/activate.R` and `renv/settings.json`.

If R cannot be set up, set `labels.state_source: rule` in `config/project.yaml`. The Python rule agrees with the ERT re-runs on 99.6% of democracy-years. The rest of the pipeline runs without R.

### 3 · OneDrive

`data/` grows to about 0.5 GB and is not committed. If the repository sits in a OneDrive folder, pause syncing while notebook 01 runs (OneDrive can lock files that are still being written), or mark `data/` "Always keep on this device".

---

## Run order

| Step | What | Time |
|---|---|---|
| `notebooks/0x_data/01_fetch.ipynb` | Pinned download, manifests, Parquet, real-time ERT re-runs (R) | ~1 min + ~10 min (R) |
| `notebooks/0x_data/02_panel_labels.ipynb` | Episodes, states, labels, panel → `data/processed/` | seconds |
| `notebooks/0x_data/03_audits.ipynb` | Pre-freeze audits → `results/dev/audits/*.csv` | seconds |
| `notebooks/0x_data/04_power.ipynb` | Power simulation (synthetic labels only) → `results/dev/power/` | ~30–60 min on 8 cores |
| `pytest` | fixture tests + real-data checks (`pytest -m realdata`) | seconds |

### Development, locked test and post-lock analyses (after the freeze)

| Step | What | Time (8 cores) |
|---|---|---|
| `notebooks/1x_development/10_baselines.ipynb` | Persistence and EDI momentum, every task | minutes |
| `notebooks/1x_development/11_linear.ipynb` | Linear classes only (superseded by 12, kept for the record) | optional |
| `notebooks/1x_development/12_full_search.ipynb` | **Every class x every task**, 39 configurations each; GRU 5 seeds; kitchen sink | 6-9 h, resumable |
| `notebooks/1x_development/13_dev_comparison.ipynb` | Lineup vs baselines with intervals, linearity tests D2-D4, development winners, stacked ensemble | minutes |
| `notebooks/2x_locked/20_leakage_gate.ipynb` | Placebo, planted leak, truncation, split arithmetic; then `pytest`, commit, `git tag code-freeze-v1` | ~30 min |
| `notebooks/2x_locked/21_locked_test.ipynb` | **Locked test, scored once**: H1, decay, H1b, H5, H6, H3, lineup, calibration, refit sensitivity | 1-3 h, resumable |
| `notebooks/2x_locked/22_drop_group.ipynb` | H2a, H2b, H4 drop-group refits; permutation importance; lasso stability | ~1 h |
| `notebooks/3x_robustness/30_out_of_era.ipynb` | E7: interwar hindcast (stage 1 and in-episode stage 2) | minutes |
| `notebooks/3x_robustness/31_risk_map.ipynb` | Present-day (origin 2025) risk with bootstrap intervals, interactive map, contributions / SHAP | 10-40 min |
| `notebooks/3x_robustness/32_disparities_unsupervised.ipynb` | E11 error disparities, PCA of pre-declaration trajectories, error-profile clustering | minutes |
| `notebooks/3x_robustness/33_robustness.ipynb` | Populations, RoW breakdown, hindsight, ERT thresholds (R), E9, E10, measurement bounds, E2, E3, ladder, three-class | ~1 h (+20 min R) |
| `notebooks/3x_robustness/34_risk_map_both.ipynb` | Present-day risk from ridge clean **and** ridge full (D-39), bootstrap intervals for onset and in-episode countries, contributions for Ecuador / Suriname / U.S., static maps and an offline interactive map | 10-30 min |
| `notebooks/4x_figures/40_talk_figures.ipynb` | Slide figures from saved tables (H1 verdict, interwar hindcast, "the slide predicts the slide", winner's curse, ML vs theory, maps) -> `reports/figures/talk/` | under 1 min |

GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu126`. The GRU search runs many small fits in parallel on the CPU; the GPU is used only where a notebook says so.

```text
GitHub (ERT @ 7fd51ce) ──► data/raw/ert/  ──► data/interim/*.parquet ──┐
                              │ manifest                                 │
                              ▼                                          ▼
                   R/ert_variants.R (get_eps on data truncated     episodes.py ─► states.py ─► labels.py
                   at every year) ──► real-time status ───────────────┘              │
                                                                                     ▼
                                                     panel.py (raw indicators + stage) ─► audits
```

---

## Layout

```
config/          every analytic choice: project.yaml (sources, labels, splits) · features.yaml (Paxton groups)
R/               setup.R · convert_vdem.R · ert_variants.R   (ERT and conversion only)
src/flypredictor/
  config.py paths.py manifest.py rbridge.py fetch.py
  data/          episodes.py · ert_jobs.py · states.py · labels.py · panel.py
  audit/         coverage.py · maturity.py · realtime.py
  data/features.py  levels, 1- and 3-year changes, coverage rules; training-only preprocessor
  eval/          splits · metrics · bootstrap · lockbox · recalibration · power   (zip 2)
  models/        baselines (persistence, EDI momentum) · linear (elastic net, ridge)   (zip 2; rest after the freeze)
  interpret/     maps.py (static + offline interactive world maps; bundled Natural Earth geometry in assets/) · talk_figures.py
notebooks/       0x_data · 1x_development · 2x_locked · 3x_robustness · 4x_figures
tests/           synthetic fixtures with hand-computed answers + real-data checks
data/            raw/ interim/ processed/ (git-ignored) · manifests/ (committed)
results/         dev/ locked/ robustness/   (small CSVs committed, Parquet ignored)
prereg/          preregistration.md (frozen by tag prereg-v1)
docs/            plan of record · decisions log · progress log
reports/         paper, figures, talk
```

**Rules the layout enforces:**
- Logic lives in `src/`; notebooks only call it.
- `data/raw/` is never edited.
- Nothing in `1x_development` writes to `results/locked/`.
- The locked test runs once, through the lockbox (zip 2).

## Git tags

| Tag | Meaning |
|---|---|
| `conflict-final` | Study 1 (fly connectome, conflict forecasting), archived |
| `prereg-v1` | Pre-registration frozen; any later change to `config/` or `prereg/` is a logged deviation |
| `code-freeze` | Pipeline frozen before the locked test |
| `locked-run` | Commit that produced `results/locked/` |
