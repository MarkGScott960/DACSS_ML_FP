# Progress log

Chronology: what was done each session, and what was verified. Decisions go in `decisions_log.md`; results with their method go in reports.

## 2026-10-09 · Plan v2 and the data layer (zip 1)

**Plan.** Plan of record revised to version 2 after review (`plan_of_record.md`, Part D lists every change). Hypotheses H1–H5 kept; stage 2 made a forecasting task; fly reduced to an optional reservoir row.

**Repository.** Study 1 (conflict) is archived in git history before the deletion commit (tag it `conflict-final`). New layout: `config/` (all analytic choices), `R/` (ERT and conversion only), `src/flypredictor/` (package), numbered notebook phases, `tests/`, `prereg/`, `docs/`.

**Built.**
* `fetch.py`: pinned download of ERT v16 + V-Dem v16 from the ERT repository at commit `7fd51ce`, SHA-256 manifest, Parquet conversion (pyreadr or R).
* `data/episodes.py`: 101 democratic episodes, confirmation/breakdown years, severity, country-level events.
* `data/ert_jobs.py` + `R/ert_variants.R`: `get_eps` re-run on V-Dem truncated at every year 1900–2025 (real-time status; ~5 s per year).
* `data/states.py`: stage 0/1/2 per country-year (sources: `ert_truncated`, `rule`, `hindsight`).
* `data/labels.py`: stage-1 (declaration / confirmation / onset) and stage-2 (breakdown) labels, observability and maturity; optional stage-1 breakdown target.
* `data/panel.py`: country-year panel with the raw indicators from `config/features.yaml`.
* `audit/`: coverage, missingness by decade, era-proxy flags, episode recount, maturity lags, state-source comparison.

**Verified.**
* 33 tests pass: 30 on synthetic fixtures with hand-computed answers (including a 200-case brute-force check of the window labels), 3 on the real outputs.
* Notebooks 01–03 run end to end from an empty data folder (about 5 minutes, mostly the R re-runs).
* `get_eps` truncated at 2025 reproduces the shipped ERT coding exactly (all 179 countries).
* R and Python Parquet conversions give identical values.
* Every variable in `features.yaml` exists in V-Dem v16.

**Audit findings (outcome-only or feature-only).**
* 101 democratic episodes: 71 breakdown, 13 averted, 1 preempted, 1 diminished, 15 censored. ERT's codebook says "diminished" does not occur with default parameters, yet 1 does: check that episode.
* Start → confirmation lag: median 2 years, 90th percentile 7. Breakdown → genuine: 62% immediate, 90th percentile 5.
* 51 of 71 breakdowns occur at or before real-time confirmation (23 in the first episode year), so real-time stage 2 has only ~148 country-years (decision D-08).
* Real-time vs final coding in 2010: Hungary, India, Serbia and Bolivia not yet in a known episode; Bosnia, Fiji, Sri Lanka and Palestine in one that the final coding later closed or dropped.
* Coverage: e_gdppc ends 2019; e_pt_coup starts 1950; LIED ends 2024; BMR ends 2020; v2xpas covers 16% of democracy-years. All other indicators ≥ 98% complete in democracy rows. Coups and GDP flagged as era proxies.

**Next.** Mark decides D-07 and D-08 → zip 2: splits, metrics, bootstrap, lockbox, features.py, power simulation → fill and freeze the pre-registration.

## 2026-10-09 · First run on Mark's machine and review of zip 1

**Run.** Python 3.14.3 venv, R 4.5.3 + Rtools, `renv` library. Notebooks 01–03 ran end to end; `pytest` 33/33. `conflict-final` tagged locally on `ec30f50`.

**Verified independently.**
* Real-time re-run cut at 2025 = shipped ERT coding for all 179 countries (`aut_ep`, `aut_ep_id`, `aut_ep_prch`, `aut_ep_pbr`, `aut_ep_outcome`).
* Each of the 101 episodes is declared exactly once in the re-runs, with the same start year; no declaration is ever withdrawn.

**Review findings (severity order).**
1. HIGH · The stage-1 `confirmation` event is mostly breakdown in the development years (7 of 36 k = 1 positives are declarations while still a democracy; 40 of 53 in the locked test). Decision D-07a.
2. HIGH · RoW vs ERT regime-type mismatch put 45 ERT-autocratic rows in the risk set, labelling coups such as Argentina 1976 and Fiji 2006 as 0. Fixed (D-15); `row_breakdown` sensitivity added.
3. MEDIUM · Shift between development and locked test: k = 1 declaration base rate 1.1% → 3.1%; before 2010 declarations ≈ breakdowns, in the 2010s 22 vs 7. Expect Brier skill to suffer from miscalibration; PR-AUC ÷ base rate is the more robust primary metric. To state in the pre-registration.
4. MEDIUM · "Real-time" states remove back-dated starts and known end years, not revisions to V-Dem values (all re-runs read v16). Only E8 (vintage) tests data-revision hindsight; consider making it required. To state in the paper.
5. MEDIUM · Era-proxy audit missed `v2xpas_*`; GDP's carry-forward feature is out of distribution in 2020–2024. Audit fixed (D-16); GDP decision pending (D-17).
6. LOW · `requirements-lock.txt` was written by PowerShell as UTF-16 and pins the package to commit `b10ed54` with `-e git+…`. Regenerate with `python -m pip freeze --exclude-editable | Set-Content -Encoding utf8 requirements-lock.txt`. Lock shows pandas 3.0.6.
7. LOW · Zip 1 not yet committed; `conflict-final` push not confirmed.
8. LOW · BIH_2004_2007 (the "diminished democracy" episode) has rule confirmation 2009, after its end year 2007 (the rule allows end + tolerance). Affects only `state_source: rule`; documented, not changed.

**Built.**
* `states.py`: `democracy.require_ert_democracy` (default true); new column `row_democracy`.
* `episodes.country_events(eps, rt, ert)`: new event `row_breakdown`; `labels.py`: optional target `stage1_row_breakdown_target` (fails loudly if the events are missing).
* `audit/coverage.py`: `era_proxy_flags` gains the `ends_early` rule and a `reason` column; new `window_coverage`.
* `audit/definitions.py`: `risk_set_vs_ert`, `row_transitions`, `declaration_timing`.
* Notebook 02 passes `ert` to `country_events`; notebook 03 gains A7b, A8, A9 and a filled-in findings cell.
* `tests/test_definitions.py`: 7 new fixture tests (37 fixture tests in total, all passing); fixtures carry `reg_type`.

**Effect on the data (in-memory run, before re-running the notebooks).** Stage 1 5,076 → 5,031 rows; stage 2 unchanged (148); event counts unchanged. k = 1 locked-window events: declarations 53, ERT breakdowns 13, RoW breakdowns 26, stage-2 breakdowns 7. Development stage-1 rows 3,271 → 3,255.

**Next.** Re-run notebooks 02 and 03, then `pytest`. Regenerate the lock file, commit zip 1, push `conflict-final`. Decide D-07a, D-08 and D-17 (D-07a after the power simulation) → zip 2.

## 2026-10-09 (evening) · Decisions and zip 2: features, evaluation harness, power simulation

**Decisions (Mark).** D-07b (H1 = any real-time declaration; new H1b on gradual declarations; annual refits in the locked window), D-08b (H5 = real-time breakdown on all democracies; conditional stage 2 exploratory), D-12b (party arm cut), D-17b (GDP dropped). Implementation choices open to override: D-18 (intercept updating), D-19 (power-simulation design).

**Discipline.** No model has been fit to real outcomes. The plan puts development runs after the freeze, so the power simulation uses synthetic labels and reads only the `observable` column and the per-period event rates from the audits.

**Built.**
* `data/episodes.split_declarations` + labels `declaration_dem` / `declaration_abrupt` (H1b); notebook 02 updated.
* `data/features.py`: levels, 1- and 3-year changes (missing across coding gaps), EDI decline from the 10-year peak, liberal flag, coup coverage rule (3-year count, pre-1950 indicator); `FeaturePreprocessor` (median imputation, group missingness flags, standardisation; training rows only). Clean 59 columns, full 115.
* `eval/splits.py` (training cutoff t − 1 − k − lag; 7 development blocks 1970–2004; annual or frozen locked schedules; locked folds refused outside the lockbox), `eval/metrics.py` (tie-aware weighted AP matching scikit-learn, Brier skill, log loss, alerts, event-level hit rate), `eval/bootstrap.py` (country-clustered, paired), `eval/recalibration.py` (D-18), `eval/lockbox.py` (tag `prereg-v1`, unchanged `config/` and `prereg/` or a logged deviation, once-only ledger), `eval/power.py`.
* `models/baselines.py` (persistence bins, EDI momentum), `models/linear.py` (elastic net, ridge).
* `notebooks/0x_data/04_power.ipynb`.
* Tests: 26 new (features, harness, lockbox on a temporary git repo, power helpers) plus 2 real-data checks (feature truncation on the real panel; declaration split).

**Verified.**
* 63 tests pass; the new real-data split check fails until notebook 02 is re-run (stale labels), as intended.
* Feature truncation on the real panel (T = 1975, 2004, 2015): identical rows, so no look-ahead.
* Notebook 04 runs end to end on a reduced grid (1 rep per scenario).

**Findings while building the simulation.**
* Under a planted effect of β = 1 (log-odds per SD of a leading-sign index), even the true probabilities reach only AUC ≈ 0.65–0.73 at *k* = 1; β = 2 gives ≈ 0.82–0.85.
* The leading-sign index correlates 0.72 with the negative 3-year EDI change in the real panel.
* Models trained on mostly low-rate history under-predict the locked window (mean forecast 1.5–2% vs 3%) → D-18.
* Stand-in check (1 rep, β = 2): elastic net Brier skill ≥ ridge at *k* = 1–3, AP ratios similar → simulated power is conservative for the elastic net.

**Next.** Mark: re-run 02 → 03 → `pytest` (all pass) → 04 full run (~30–60 min on 8 cores) → commit. Then fill δs, the H5 horizon and the H1b / H3 / H4 status in the pre-registration; check the `verify: true` items in `features.yaml` against the v16 codebook; tag `prereg-v1`. After the tag: the model zip (tuning on development folds, gradient boosting, GRU, kitchen-sink, stacking, drop-group refits).


## 2026-10-10 · Power simulation speed-up

* First full run of notebook 04 ran over an hour with no output: the run cell printed nothing until the end, and half of each simulated dataset's time went to pandas `fillna` in `FeaturePreprocessor`.
* `FeaturePreprocessor` rewritten in numpy: identical output (max difference 4e-13 on the real panel), ~4x faster; a full simulated dataset now takes ~6 s on one core (was > 20 s).
* `power.run` now runs one scenario at a time, prints its time and an ETA, and checkpoints each scenario to `results/dev/power/sim_parts/`; re-running resumes (checked: identical results). The run cell first times one dataset and prints an estimate.
* 64 tests pass (including the real-data declaration-split check after the notebook 02 re-run).

## 2026-10-10 · Power simulation results (notebook 04, 200 reps × 7 scenarios)

Files: `results/dev/power/mde.csv`, `power_table.csv`, `stand_in_check.csv`. β = log-odds per SD of the planted leading-sign index; oracle AUC = AUC of the true probabilities at *k* = 1 (β = 1 → 0.68, 2 → 0.82, 3 → 0.91).

* **Type-I error is controlled.** Pass rate with no signal: 0–1% for H1, H1b, H2a; 0–3.5% for H5 (within Monte Carlo error of 2.5%, SE ≈ 1.1%).
* **H1, every k (as drafted):** 32% power at β = 2, 69% at β = 3. Never reaches 80%; *k* = 5 is the bottleneck (36% / 69%).
* **H1 by horizon set (power at β = 2 / 3):** *k* = 1: 0.85 / 1.00; *k* = 2: 0.85 / 1.00; {1, 2}: 0.76 / 1.00; {1, 2, 3}: 0.67 / 0.97.
* **H1b:** *k* = 1: 0.64 / 0.95; {1, 2}: 0.46 / 0.92.
* **H2a:** *k* = 3: 0.62 / 0.98; *k* = 5: 0.22 / 0.46; both: 0.22 / 0.46.
* **H5:** at best 0.26 / 0.47 (*k* = 1, about 8–11 locked positive rows); falls with *k*.
* **Stand-in check (10 datasets, β = 2, frozen fit):** the elastic net with fixed settings (C = 0.1, l1_ratio = 0.5) passed less often than the ridge stand-in: in 28 paired cases ridge passed and the elastic net failed, never the reverse. **This corrects the earlier note** (from a single dataset) that the simulation is conservative for the elastic net: it is not, at these settings.
* Proposed consequences: decision D-20 (pending).

## 2026-10-19 · Pre-freeze decisions; Check-in 2

**Decisions (Mark).** D-20b (ridge primary; H1 confirmatory at *k* ∈ {1, 2}; every other hypothesis estimation only; δ = minimum detectable effect, not a threshold), D-18b (intercept updating kept), D-21 (tuning budget 40 per class per horizon; GRU 5 seeds), D-23 (living docs back in `docs/`).

**Still open before the freeze.** D-22: check the `verify: true` items in `features.yaml` against the V-Dem v16 codebook (Mark).

**Done.** Pre-registration blanks filled (sections 2, 4, 7, 8); `config/project.yaml` gains a `confirmatory` and a `tuning` block; model docstrings updated to ridge primary; Check-in 2 drafted in `docs/Check in 2/` (Quarto, Jupyter engine, `.venv` kernel; reads `data/processed/` and the audit CSVs; no predictor-outcome relationships shown).

**Codebook check (D-22b).** Passed against the V-Dem v16 codebook; `verify` flags removed from `features.yaml`.

**Training populations (D-24).** Built before the freeze: `ert_jobs.load_realtime` exposes any-episode status; `episodes.declarations_any` + event `declaration_any`; `states.pop_group`; stage-0 training rows in `labels.build_labels`; `labels.training_rows(labels, states, cfg, population, k)`; audit `definitions.population_counts` (notebook 03, A10; notebook 02 summary cell); config block `training_population`. 5 new fixture tests + 1 real-data test; 70 tests pass on the regenerated states and labels. Existing labels reproduced exactly (126,219 rows, identical `y` and `observable`).

**Next.** Mark: re-run notebooks 02 → 03 → `pytest` → commit → tag `prereg-v1` → push. Then the development phase (`notebooks/1x_development`).

## 2026-10-19 (evening) · Freeze: re-tag of `prereg-v1`

* `prereg-v1` was first created at about 18:45 on commit `91618f6` ("Check 2 Complete"). That commit did not yet contain the D-24 work (training populations: `src/`, tests, `config/project.yaml` block, pre-registration §6 text, decisions log), which was still uncommitted.
* The tag was deleted (locally and on GitHub) and re-created on the next commit, which contains the D-24 work. No development run, model fit or locked-test scoring happened between the two tags; nothing outcome-dependent had been looked at.
* A stray local tag `prereg-vq` (typo, never pushed) was deleted.
* 70 tests pass on the regenerated data (`pytest`, Mark's machine). `requirements-lock.txt` regenerated in UTF-8.
* From here, any change to `config/` or `prereg/` is a logged deviation (pre-registration §10).

**Next.** Development phase: `notebooks/1x_development`, starting with the baselines.

## 2026-10-19 (night) · Development phase starts: harness and baselines (notebook 10)

**Built.**
* `eval/harness.py`: `load_dev_data`, `scoring_frame` / `training_frame` (population-aware, D-24), `run_dev` (development folds, training cutoff, recalibration on recent democracy rows, D-25), `score_dev` (pooled and per block), `contrasts_dev` (country-clustered bootstrap, descriptive), `gradual_subset` (H1b scoring rows), prediction store in `results/dev/predictions/`.
* `metrics.ap_ratio` returns NaN for a scoring set without positives (a validation block can have none).
* `tests/test_harness.py`: 8 tests with a spy model (training cutoffs incl. the breakdown lag, block membership, no locked origins, populations change training rows only, recalibration ignores autocracy rows, row alignment). 78 tests pass.
* `notebooks/1x_development/10_baselines.ipynb`: persistence and EDI momentum, declarations and breakdowns, *k* = 1, 2, 3, 5.

**Findings (development folds, pooled 1970–2004).**
* Scored positives at *k* = 1: 17 declarations, 19 breakdowns (1964 scored rows); block 1980–84 has none. Gradual declarations: 4 at *k* = 1.
* EDI momentum vs persistence, PR-AUC ÷ base rate: declarations 15.8 vs 3.2 (*k* = 1) → 3.6 vs 2.2 (*k* = 5); breakdowns 22.6 vs 5.5 → 5.5 vs 2.6. Brier skill of momentum 0.02 (*k* = 1, interval −0.11 to 0.12) to 0.06.
* Recalibration shifts mostly negative in development (−0.85 to +0.11 logit at *k* = 1).

**Next.** Notebook 11: ridge (primary), lasso, elastic net on clean and full sets, with the 40-configuration budget including the training population (P1–P3) and regime-group interactions for P1/P2.

## 2026-10-19 (late) · Notebook 11: linear models

**Built.** `models/linear.py`: `GroupDesign` (training-only preprocessing + regime-group indicators × features for P1/P2) and `PenalizedLogit` (`glum`; one warm-started path per population and l1_ratio). `models/grids.py`: 39-configuration designs (D-26), class-specific alpha ranges and the edge rule (D-27). `eval/tuning.py`: parallel search (joblib), pooled log-loss selection, `results/dev/tuning/` and `results/dev/selected/`. `harness.run_dev` accepts multi-column predictions (one per configuration), recalibrating each. 10 new tests (88 in total). Requirements: `glum`, `joblib`.

**Run (AI coding assistant's workspace, 2 cores):** 48 tasks in 19 min; ridge rerun after D-27 in 4 min. Expect well under 10 min on 8 cores.

**Findings (development folds, pooled; descriptive).**
* Clean ridge vs persistence, declarations, PR-AUC ÷ base rate: 17.4 / 9.3 / 6.9 / 3.6 vs 3.2 / 2.9 / 2.6 / 2.2 (*k* = 1/2/3/5); AP-ratio-difference intervals above 0 at every horizon; Brier skill 0.02–0.07 with intervals including 0.
* Clean ridge ≈ EDI momentum for declarations (*k* = 1–3) but far below it for breakdowns at *k* = 1 (7.5 vs 22.6).
* Full > clean everywhere. Ridge best or within 0.0007 log loss of the best linear class.
* Populations: P1 never selected; P2 wins most clean-set declaration tasks; full-set and breakdown tasks choose P3.

**Next.** Notebook 12: gradient boosting (LightGBM), theory-driven and kitchen-sink, same harness and budget.

## 2026-11-16 · Check-in 4 notebook: self-contained pipeline, full lineup, linearity tests

**Built.** `docs/Check in 4/check-in-4.ipynb`: runs on its own (no repository imports, no R). Downloads ERT/V-Dem v16 at commit `7fd51ce` (SHA-256 checked), ports `ERT::get_eps` to Python (D-28), rebuilds real-time status, episodes, states, labels and features, EDA, validation design, and tunes 10 classes at *k* = 1, 2 (clean set, declarations) with the pre-registered budget. Tuning results cached in `docs/Check in 4/cache/tuning/` (git-ignored).

**Verified.** Port = shipped ERT coding (every cell) and = R truncated re-runs (all rows). Notebook labels (114,488 rows), states and all 19,857 x 115 feature cells identical to `data/processed/`; ridge search reproduces notebook 11 (config 24, P2, log loss 0.041652). Notebook executes top to bottom without errors from cache (about 40 s); full search about 2 h on 2 cores.

**Findings (development folds, pooled; descriptive).**
* Log loss, *k* = 1: EBM 0.0403 (winner, no interactions), LightGBM 0.0405, elastic net 0.0411, ridge 0.0417, random forest 0.0425. *k* = 2: LightGBM 0.0756 (winner), depth-1 LightGBM 0.0763, spline ridge 0.0765, EBM 0.0767, ridge 0.0808.
* D2 curvature (spline ridge - ridge): *k* = 1 -0.9%, *k* = 2 +5.3% (intervals include 0). D3 interactions: +2.1% / +0.9% (include 0). D4 winner vs ridge: +3.2% / +6.4% (*k* = 2 interval -0.0001 to 0.0112).
* Univariate restricted-spline screen: 8 of 54 (*k* = 1) and 16 of 54 (*k* = 2) features nonlinear at 0.05 vs 2.7 expected; legislative constraints and regime-support items. SHAP/EBM shapes are thresholds.
* Random forest weakest nonlinear class (PR-AUC / base rate about 6).

**Next.** *k* = 3, 5, full set, H1b, H5; GRU and stacking; leakage gate; lockbox (H1, H6).

## 2026-12-06 - Full pipeline code: every model in the package, locked test, post-lock analyses

**Built (code only; nothing outcome-dependent run by the AI coding assistant).**
* `models/trees.py` (random forest, LightGBM, depth-1 LightGBM, XGBoost, CatBoost, EBM), `models/gru.py` (GRU over country histories, 5-seed average), `models/registry.py` (one builder for every class), `models/stacking.py` (E5), spline option in `models/linear.py`, random designs in `models/grids.py` (D-30 to D-33).
* `data/kitchen_sink.py` (E4 features, D-32).
* `eval/tuning.tune_task` (any class, any task), `eval/locked.py` (annual and frozen locked refits through the lockbox; save-once, reload on re-run; crash-safe ledger), `eval/leakage.py` (placebo, planted leak, truncation, split arithmetic; D-35).
* Notebooks: `1x_development/12_full_search` (every class x 16 tasks + GRU seeds + kitchen sink), `13_dev_comparison` (lineup, intervals, D2-D4 on every task, winners, stacking), `2x_locked/20_leakage_gate`, `21_locked_test` (H1, decay, H1b, H5, H6, H3, lineup with secondary metrics, calibration, refit sensitivity), `22_drop_group` (H2a, H2b, H4, per-group, permutation importance, lasso stability), `3x_robustness/30_out_of_era` (E7, stages 1 and 2), `31_risk_map` (origin 2025, bootstrap intervals, interactive map, contributions/SHAP), `32_disparities_unsupervised` (E11, PCA, clustering), `33_robustness` (populations, RoW breakdown, hindsight, ERT thresholds, E9, E10, measurement bounds, E2, E3 if lifelines is present, ladder, three-class).
* Environment: `requirements.txt` gains xgboost, catboost, interpret, shap, plotly, scipy; torch is installed separately from the cu126 index (a plain `torch` line pulled the CPU build); `lifelines` dropped because it downgrades pandas 3.0.6 to 2.x.
* Memory: the kitchen-sink columns live in a separate lean `DevData` (notebooks 12 and 21), so the ~1,200 extra columns are never pickled to the parallel workers of other classes (an 8 GB test machine ran out of memory before this change).
* Tests: `test_models_port.py` (Check-in 4 reproduced exactly; GRU reads only the past), `test_locked.py` (locked cutoffs, frozen fit, breakdown lag, ledger/reload, stacking cross-fit, split arithmetic).

**Verified (AI coding assistant's workspace, 2 cores).** Full test suite passes. Every notebook executed end to end on a scratch copy with reduced designs (1 configuration per population, *k* = 1 and 2, 2 GRU seeds), including a temporary `prereg-v1` tag so the lockbox opened; scratch results were discarded. These smoke runs check the code path only. They did score placeholder models on locked-window rows in the scratch copy, and the AI coding assistant saw one set of those placeholder tables; see D-37 (recommended pre-registration section 10 note).

**Next (Mark).** 12 -> 13 -> 20 -> `pytest` -> commit + tag `code-freeze-v1` -> 21 -> 22 -> 30-33.

## 2026-12-07 / 08 · Locked test scored; robustness run; talk figures

**Run (Mark).** 12 -> 13 -> 20 (gate passed under D-38) -> `pytest` -> `code-freeze-v1` -> 21 (locked test, once) -> 22 -> 31 -> committed and tagged `locked-run` -> 30, 32, 33.

**Locked-test results (2005-2024).**
* **H1 not supported.** Clean ridge vs persistence: Brier skill 0.018 [-0.037, 0.082] (*k* = 1) and 0.033 [-0.016, 0.086] (*k* = 2); PR-AUC / base-rate gain 2.36 [0.003, 5.60] and 1.33 [-0.03, 3.15]. Ranking beats chance (5.1x and 3.7x), calibration gain not shown.
* **The slide predicts the slide.** EDI momentum beats clean ridge for declarations at *k* = 1 (7.9x vs 5.1x) and for breakdowns at every *k*; the full set beats the clean set everywhere (13.1x at *k* = 1). Drop-group refits: removing the leading-sign group barely moves log loss.
* **Winner's curse (H6).** The GRU, development winner on every clean declaration task, was worse than ridge on the locked test (log-loss intervals exclude 0 at *k* = 1-5).
* **Shift.** Development events are mostly abrupt (coups); locked events mostly gradual.

**Robustness (notebooks 30, 32, 33).**
* Interwar hindcast (stage 1, post-1945 training only): PR-AUC / base rate 4.0 [2.4, 10.9] at *k* = 1 (5.3 without the 1940 invasions). Germany 1932 at 11% (about 11x the interwar median), Austria 1930 at 11%, Spain 1934 at 19%. The in-episode model stays flat for Weimar 1923-1932 (16-23% at *k* = 1): a miss.
* RoW-breakdown sensitivity: clean ridge passes both H1 contrasts at *k* = 1 (Brier skill 0.040 [0.003, 0.087]). Exploratory only.
* V-Forecast reproduction (E10): AUC-PR 0.10-0.17 vs the published 0.45. Not reproduced; check the task definition before reporting.
* Error disparities (clean ridge, *k* = 1, development + locked): PR-AUC / base rate lowest for low-income democracies (2.8 vs 34.5 high-income) and in the Middle East & North Africa (2.1), Sub-Saharan Africa (3.4) and Eastern Europe & Central Asia (4.1); highest in Western Europe & North America (46, 4 events). PCA of pre-declaration trajectories: PC1 (29%) is legislative and judicial constraint.

**Built (2026-12-08, post-lock display code; nothing confirmatory).**
* `interpret/maps.py`: static two-panel world map (matplotlib, bundled Natural Earth 1:110m geometry recoded to V-Dem codes; small states as dots), interval plot, interactive map (plotly; horizon buttons; hover shows estimate and interval; renders offline).
* `interpret/talk_figures.py` and notebook `4x_figures/40_talk_figures.ipynb`: H1 verdict, interwar paths, momentum vs clean vs full, winner's curse, ML vs theory, maps.
* Notebook `3x_robustness/34_risk_map_both.ipynb` (D-39): ridge clean and ridge full at origin 2025 with bootstrap intervals for onset and in-episode countries; contributions for Ecuador, Suriname and the U.S.
* Figure code checked on the saved locked tables and on a mock risk table (notebook 34 itself must run on Mark's machine).

**Outlier check (notebook 31's clean ridge, *k* = 1).** Ecuador (75%): driven by real 2024-2025 V-Dem codings (legislative oversight `v2lgqstexp` 1.78 -> 0.33, executive respect for the constitution `v2exrescon` 1.06 in 2023 -> -0.16, more killings and violence, polarization up) while the EDI barely moves (0.64 -> 0.61). Suriname (28%, interval 6-68%): one-year changes in regime-support and opposition-oversight items around the 2025 election; likely a false alarm from a normal change of government.

**Next.** Mark: run 34 -> 40, commit. Then the 5-minute deck, the 60-minute talk, the paper.

**Logged (2026-12-09).** D-40: no macroeconomic controls. Every macro series in V-Dem v16 (`e_gdppc`, `e_miinflat`, trade, resource income, civil war) ends before 2020, so none covers the locked window; the locked test was already scored, so nothing is added. Stated as a limitation in the paper, with a WDI-chained GDP series and a 1960-onward inflation arm as future work (note D-40).
