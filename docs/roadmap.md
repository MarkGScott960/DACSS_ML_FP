# Roadmap: after the course

Written 2026-12-09, after the locked test (`locked-run`) and D-40. Sources: decisions log (D-01 to D-40, especially D-17b, D-28, D-36, D-37, D-39, D-40), plan of record (sections 2.2, 10, 13, 14 and Part B), pre-registration section 10, progress log, Check-in 4 section 8 ("next steps"), Check-in 5 section 8 ("limitations and next steps") and the five-minute talk.

Priority order inside each section is most important first. Nothing here changes the confirmatory results: every item below is post-lock work, and anything that is scored is exploratory unless it gets a new pre-registration and a fresh test window (section 1).

## 0. The rule that governs everything below

**The 2005-2024 locked window is spent.** It was scored once on 2026-12-08. Any new control, model or feature scored on it again is a results-informed comparison and must be labeled exploratory. A new confirmatory claim needs one of these:

1. **A prospective test (recommended).** Publish dated forecasts from frozen code before the outcomes exist, then score them when V-Dem and ERT release the next years (V-Dem usually releases each March). The first new outcome year is 2026 (V-Dem v17); a 1- and 2-year test needs v17 and v18. Slow, but it is the only fully clean test left, and it ties in with the website (section 2).
2. **A new pre-registration (`prereg-v2`)** before any v2 model is scored, naming the v2 hypotheses, features, models and the fresh window. Same machinery as v1: tag, lockbox, ledger, logged deviations.
3. **Weaker supplements, reported as such:** the interwar panel (already used once in notebook 30), country holdout, and development folds (1970-2004, used for tuning).

## 1. Close out the course (finish before starting anything else)

- [ ] Run notebooks 34 -> 40; commit.
- [ ] Paper, 5-minute talk, 60-70 minute talk.
- [ ] Remove all mentions of Claude from the final project materials (stated requirement, 2026-12-07). The decisions log and pre-registration use "AI coding assistant" (D-37, D-38); decide whether that wording is acceptable or should be reworded too.
- [ ] Final tag after submission (for example `course-final`), pushed. Every later change happens on top of it, so the graded version is always one checkout away.
- [ ] Fix stale README text: "Decisions (none pending; ready to freeze)", "Pre-registration (draft)", the "(zip 2)" notes in Layout, "Current phase (2026-12-08)", and the `code-freeze` tag name (the real tag is `code-freeze-v1`; `tier2a-tuning-done` is undocumented).

## 2. Personal website

Site: Quarto on GitHub Pages, `https://markgscott960.github.io/Website/` (repo `Website`, output in `docs/`, `/Website/` base path). Check-in 5 already promises a showcase on `projects.html` and on the joint site `https://two-tail-technologies.github.io/Website/`.

- [ ] **Project page** (`projects/backsliding.qmd` or similar) with: the question in two sentences; the H1 verdict stated honestly (a good ranker, not a better forecaster than persistence); the three headline figures (`h1_verdict`, `slide_predicts_slide`, `winners_curse`); the interwar hindcast; a link to the repo, the paper PDF and the slides.
- [ ] **Interactive map.** `interpret/maps.py` already writes an offline plotly HTML file; embed it as an iframe or include it as a page resource. Keep the rules from plan section 12: every number has its interval, labeled as a model output, episode status credited to ERT, no ranking language unless intervals separate, both ridge models shown (D-39).
- [ ] **Slides.** The reveal.js deck renders with `embed-resources: true`, so it can be hosted as one HTML file. **Do not publish the Obama and Miller photos**: they are kept out of git for licensing reasons (talk header) and would need to be replaced or removed in the public copy.
- [ ] **Data and code licensing on the page.** Credit V-Dem and ERT and follow their license terms (check the current terms on each project's site before publishing derived data or maps).
- [ ] **Forecast scoreboard (connects to section 0, item 1).** A dated page per V-Dem release: forecasts published before the outcomes, then scored when the data arrive. This turns the site into the prospective test.
- [ ] **Ethics note on the page.** A public country risk score (U.S. 14% [2-54%] warning signs only vs 1% [0.1-9%] with the trend; Ecuador 75% vs 40%) will be read without the intervals. Put the interval and the "model output, not a judgment" line next to every number, and say that the two models disagree by an order of magnitude.

## 3. Python package

Current state: `src/flypredictor/`, `pyproject.toml` version 0.1.0, `requires-python >= 3.12` (tested only on 3.14), no LICENSE, no CITATION file, no CI, analysis notebooks depend on it, R still needed for the real-time ERT re-runs.

**Recommended shape: two packages, not one.**

| Package | Contents | Who would use it |
|---|---|---|
| **A. Python ERT** | The Python port of `ERT::get_eps` (D-28: identical to the shipped ERT coding in 14 columns x 19,857 country-years and to the R truncated re-runs in every row; about 13 s vs 10 min) plus the real-time (truncated re-run) labels | Anyone working with V-Dem episodes in Python; there is no Python ERT today, as far as this project found |
| **B. Forecasting harness** | Rolling-origin splits with training cutoff t - 1 - k - lag, lockbox and ledger, country-clustered paired bootstrap, recalibration in the large (D-18), leakage gate (placebo, planted leak, truncation, split arithmetic), metrics (tie-aware AP, Brier skill, event-level hit rate) | Any country-year or panel event-forecasting study (conflict, coups, regime change) |

The study itself (configs, Paxton groups, notebooks, results) stays in this repo and depends on A and B.

Steps, in order:
- [ ] **Licensing first.** The port reproduces ERT's logic. Check ERT's license in its repository; if it is a copyleft license, package A has to use a compatible one. Ask the ERT maintainers (V-Dem Institute) before publishing, and credit them. Then add a LICENSE to this repo (none exists).
- [ ] **Rename.** `flypredictor` is a leftover from Study 1 (fly connectome, conflict). Pick names for A and B and check that they are free on PyPI.
- [ ] **Drop the R dependency** from the main pipeline: switch `labels.state_source` to the Python port (D-28 says it "can replace it later"). Keep the R path as an optional cross-check test.
- [ ] **Separate code from config.** Package code must not read `config/project.yaml` or assume the repo layout (`paths.py`); pass settings in explicitly, with the YAML loader kept in the study repo.
- [ ] **Python versions.** Test 3.12-3.14 in CI. Known constraints: pandas 3 vs `lifelines` (forces pandas < 3, D-36); `scikit-survival` had no 3.14 wheel (D-36); torch must come from the CUDA index. Keep heavy models (torch, catboost, interpret, shap) as optional extras.
- [ ] **CI.** GitHub Actions running the fixture tests (the synthetic tests need no downloaded data; mark `realdata` tests as skipped in CI).
- [ ] **Docs.** A short usage page per package (quartodoc fits the existing Quarto setup), with the D-28 equivalence check as a worked example.
- [ ] **Release.** Semantic versioning, a CHANGELOG, `CITATION.cff`, a GitHub release archived on Zenodo for a DOI, then PyPI (trusted publishing from GitHub Actions). Publishing is a manual step you take; nothing is pushed automatically.

## 4. New controls in the existing models

All of these are exploratory on the spent window, or confirmatory only under `prereg-v2` with a fresh window. Each needs a coverage check through the last scored origin (the D-16 `window_coverage` audit) and a clean/full classification (does it feed the EDI?).

**4.1 Macroeconomic (from D-40, highest priority)**
- [ ] GDP per capita level and growth: chain World Bank WDI real GDP per capita growth (`NY.GDP.PCAP.KD.ZG`) onto `e_gdppc` after 2019. Full history, no "years since observed" flag.
- [ ] Inflation (`FP.CPI.TOTL.ZG`), as a separate 1960-onward arm; pre-1960 cannot be imputed without recreating the era-proxy problem (note D-16).
- [ ] Resource rents (WDI `NY.GDP.TOTL.RT.ZS`, 1970 onward) to replace `e_total_oil_income_pc` (ends 2006); trade openness to replace `e_cow_*` (ends 2014).
- [ ] Unemployment, inequality: patchier coverage; candidates for a 1990-onward arm only.
- Test where it should matter most: breakdown (H5) and the low-income group, where clean ridge is weakest (PR-AUC / base rate 2.8 vs 34.5; notebook 33).

**4.2 Computable from data you already have (full coverage, no new source)**
- [ ] **Neighborhood diffusion:** share of democracies in the same region (`e_regionpol`) or with shared borders currently in a known episode, as of year t. Built from the real-time states, so no leakage.
- [ ] **Democratic age** and **number of past episodes**, from the real-time states.
- [ ] **Election timing:** election-year and years-to-next-election indicators from V-Dem election variables (check codes and coverage).
- [ ] **Mass mobilization** (`v2cagenmob`, `v2cacamps` already in) and other V-Dem civil-society items not in the EDI; confirm EDI membership against the v16 index structure, as in D-22b.
- [ ] **Population** (`e_wb_pop`, to 2024) and **life expectancy / child mortality** (to 2025) as a development proxy that does run through the window.

**4.3 New external sources**
- [ ] **Armed conflict:** UCDP GED (Study 1 already downloaded GED 26.1 with a manifest and a Gleditsch-Ward crosswalk) to replace `e_civil_war` (ends 2006).
- [ ] **Party arm (E12, cut in D-12b):** revisit only if V-Party extends past 2019.
- [ ] **Coups:** already in (`e_pt_coup*`); consider Powell and Thyne directly if V-Dem's copy lags.

## 5. New models and analyses

**5.1 Planned but not run (D-36), in the plan's own order of value**
- [ ] **E8 vintage test.** Needs a pinned V-Dem v10 source plus ERT relabeling from v10. Measures how much "real time" is still hindsight (data revisions), which the current real-time labels do not cover (progress log, finding 4; Check-in 5).
- [ ] **Boese et al. (2021) stage-2 theory model**: transcribe the specification, then run it as the published political-science baseline (plan 5.2 and 12, the "ML vs theory" slide).
- [ ] **Survival family (E3):** random survival forest and gradient-boosted Cox (scikit-survival) and the Cox model (lifelines). Simplest fix: a separate Python 3.12 / pandas 2 environment just for notebook 33's survival section.
- [ ] **E13 reservoir row** (fly connectome, matched random reservoir, leaky bank): needs gate G1 (network-layer repair) first; see section 7.
- [ ] **E6, k = 10:** development folds only, as planned.

**5.2 Explain the results you already have**
- [ ] **Winner's curse vs distribution shift for the GRU (H6).** Check-in 5 says the two cannot yet be separated. Rerun selection with all five seeds in the selection step (not one), nested selection, and a GRU trained with the locked-era event mix; compare.
- [ ] **Isolate the abrupt-to-gradual shift.** Development events are mostly coups, locked events mostly gradual (D-07a, D-07b). Options: train on gradual events only with annual refits, importance weighting by event type, or a competing-risks model with gradual and abrupt declarations as separate outcomes.
- [ ] **E10 V-Forecast reproduction failed** (AUC-PR 0.10-0.17 vs published 0.45). Check the outcome definition, window and test years against the working paper before reporting it as a non-reproduction.
- [ ] **Weimar in-episode miss** (stage-2 model flat at 16-23% for 1923-1932): look at which features were missing or out of range for the interwar years.
- [ ] **Suriname false alarm** (28%): one-year changes around a normal change of government; test a smoothing or election-year interaction (ties to 4.2).

**5.3 New model classes worth adding (same budget, folds and harness)**
- [ ] **Hierarchical (partial-pooling) logistic regression** by region: speaks directly to the error-disparity finding.
- [ ] **TabPFN or similar small-data tabular foundation models:** built for few-thousand-row problems like this one (check licensing and Python-version support).
- [ ] **Discrete-time survival / competing risks** for onset (gradual vs abrupt) and breakdown, as the statistical alternative to binary k-year labels.
- [ ] **Conformal prediction** for distribution-free intervals on the risk map, next to the bootstrap intervals.
- [ ] **Multi-task model** (onset and breakdown jointly), and sequence models beyond the GRU (temporal convolution, a small transformer) only with multi-seed selection, given H6.
- [ ] **Text** was ruled out in October, but the DACSS 758 project (congressional delegation to the executive) is a possible U.S.-only text arm later.
- Compute: the new desktop build makes the 6-9 hour full search (notebook 12) and multi-seed reruns practical.

## 6. Publication

Dr. Adler discussed turning the project into a published paper (2026-10-22). What a journal version needs beyond the course paper:

1. A clean test of anything new (section 0): prospective forecasts or `prereg-v2`.
2. Macro controls (4.1), or a stated reason they cannot matter.
3. The vintage test (E8), since "real-time" is the project's main methods claim.
4. The V-Forecast reproduction resolved (5.2).
5. The H1 null framed as the finding: warning signs rank risk well but do not beat persistence on probability accuracy, and "the slide predicts the slide". A pre-registered null with a locked test is publishable in methods-focused outlets.
6. Literature update past the Check-in 3 review (Djuve, Knutsen and Wig on regime-breakdown forecasting, any newer V-Forecast work).

Decide venue type with Dr. Adler: a political methodology journal (forecasting design, real-time labels, leakage gate) or a comparative-politics or democratization journal (substantive null). The same paper is a candidate writing sample for PhD applications.

## 7. Fly connectome side project (Study 1, tag `conflict-final`)

Kept separate from the backsliding work. Open items from the project plan and Tier reports:
- [ ] G1 network-layer repair (whole-brain input normalisation, renormalised controls), unit-tested.
- [ ] Tier 2b diagnostic tasks (NARMA-10, delayed parity): can the trained fly learn when nonlinearity and memory are required?
- [ ] Tier 2c structural plasticity (pruning gates, drop-and-grow) and Tier 3 dopamine-gated plasticity.
- [ ] Only then E13: the reservoir row on the backsliding data (expected to tie, plan 6.4).

## 8. Yearly maintenance

- [ ] Each V-Dem / ERT release (usually March): pin the new release (hash in the manifest), rerun the real-time labels, score last year's published forecasts, publish the new ones (section 2 scoreboard).
- [ ] Re-check coverage audits (D-16) on each release; series that end early are the recurring trap (D-17, D-40).

## Suggested order

1. Close out the course (section 1).
2. Repo hygiene, license, final tag (sections 1 and 3, first steps).
3. Website project page with the existing results (section 2).
4. Freeze the current models and publish 2026-origin forecasts before V-Dem v17 (starts the prospective test early; costs little).
5. Package A (Python ERT), then package B (harness) (section 3).
6. `prereg-v2`: macro and computable controls (section 4) plus the GRU and shift diagnostics (5.2), scored on the prospective window.
7. Not-run analyses (5.1) and new model classes (5.3).
8. Publication draft (section 6); fly side project when time allows (section 7).
