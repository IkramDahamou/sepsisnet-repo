# SepsisNet — code release (Revision 5)

Code, tests and scripts for *"A Reproducible Deep Learning Baseline for
Synthetic ICU Sepsis-Status Classification with Monte Carlo Dropout and
Simulated Alert Escalation"*
(Dahamou, Elbazzazi & Daoui). **No real patient data are used.** This is a methodological
baseline on synthetic data, not a clinically validated system.

## Contents

| Path | Purpose |
|---|---|
| `sepsisnet/src/` | Generator, model, MC Dropout (BatchNorm in inference mode), escalation rule, Petri Net |
| `tests/` | pytest suite (MC Dropout / BatchNorm behaviour, escalation rule) |
| `scripts/` | Runners and analysis scripts (below) |
| `reference/` | Previous (Revision 3) `uncertainty.py` and `mdp_escalation.py`, used only by equivalence tests |
| `reference_data/` | Revision 3 predictions and multi-seed results, used by tests and the Table 7 check |
| `table9_provenance/` | Scripts and result files behind the previous version's deterministic vs non-deterministic comparison (manuscript Table 9), with SHA-256 hashes (`PROVENANCE.json`) |
| `REPRODUCE.md` | **Table/figure map**: for every table and figure, the script, command, configuration, saved files and category (primary 10-seed sweep / illustrative seed-42 run / previous-version analysis / static) |
| `RELEASE_ARTIFACTS.md` | Trained weights, predictions and results to download (Zenodo) |
| `README_ZENODO.txt` | Read-me of the Zenodo archive (layout of `runs/`, `diagnostics/`, `results/`) |
| `LICENSE` | MIT License |

Release tag: `v5.0-revision5` (GitHub, branch `revision5`). Zenodo archive (code +
trained weights, predictions and result files of every reported run): DOI
[10.5281/zenodo.24636137](https://doi.org/10.5281/zenodo.24636137). License: MIT (`LICENSE`).

## Environment

```
pip install -r requirements.txt     # TF 2.21.0, Keras 3.14.1, NumPy 2.2.6, scikit-learn 1.8.0, ...
```
All results were produced on CPU (Windows 11, Python 3.13.1). Every runner must be
started with these variables set **before** Python starts:
```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
```
Runners call `keras.utils.set_random_seed(seed)` (Python, NumPy and TensorFlow),
enable TensorFlow op determinism, disable oneDNN and use one thread. Each runner
takes an explicit output folder and refuses to overwrite an existing one.

## Reproducibility statement

On this platform, the QR decomposition used by the Keras orthogonal initialiser
of the LSTM recurrent kernels can return one of two numerically different results
in different processes, and the difference can grow during training. Running each
of the 10 seeds twice in separate processes, 5 seeds were bit-identical and 5
differed: by at most 0.114 in a predicted probability, at most 0.013 in a per-seed
AUROC or AUPRC, at most 0.052 in a per-seed variance ratio, and at most 0.0054 in
any 10-seed mean. Results are therefore reproducible to these tolerances, not
bit-for-bit. The trained weights and predictions of every reported run
(`RELEASE_ARTIFACTS.md`) allow every reported number to be recomputed exactly.

## Commands: every table and figure

`REPRODUCE.md` is the authoritative, checked map from each table and figure to its command and
saved outputs. Overview:

```
# 0. tests
python -m pytest tests -v

# 1. 10-seed sweep (Tables 2-5, Figure 3): run a (reported) and run b (reproducibility)
python scripts/run_sweep.py --scheme keras_set_random_seed --tag a
python scripts/run_sweep.py --scheme keras_set_random_seed --tag b
python scripts/summarize_sweep.py --out results/sweep_summary.json --md results/sweep_summary.md

# 2. seed-42 illustrative run (Tables 6-8, Figures 4-9)
python scripts/run_seed42.py --out runs/seed42_pinned_a
python scripts/evaluate_methods.py runs/seed42_pinned_a/predictions.npz --out results/seed42_pinned_metrics.json --md results/seed42_pinned_metrics.md
python scripts/seed42_detailed.py --run runs/seed42_pinned_a --out results/seed42_pinned_detailed.json
python scripts/escalation_analysis.py runs/seed42_pinned_a/predictions.npz --p-key p_mc_corrected --std-key std_corrected --out results/seed42_pinned_escalation_corrected.json

# 3. reproducibility check between two runs
python scripts/compare_runs.py runs/seed42_pinned_a runs/<other_run> --out results/<file>.json

# 4. figures (writes figures/)
python scripts/regenerate_figures_rev4.py

# 4b. Revision 5 additions (from saved outputs; see REPRODUCE.md for the output paths)
python scripts/reference_policies.py --runs runs --out <file>.json
python scripts/sweep_ab_tolerance.py --runs runs --sweep-summary results/sweep_summary.json --out <file>.json
python scripts/stage3_extra_numbers.py --runs runs --sweep-summary results/sweep_summary.json --out <file>.json

# 5. Table 9 (previous version): provenance only; the non-deterministic sweep is
#    not re-runnable to identical values by construction. See table9_provenance/.
python table9_provenance/recompute_table9.py
python table9_provenance/seeding_evidence.py --sweep-summary results/sweep_summary.json --out <file>.json
```
With the downloaded artifacts (`RELEASE_ARTIFACTS.md`) placed under `runs/`,
steps 1–2 can be skipped and all tables/figures recomputed from the saved
predictions (`summarize_sweep.py`, `evaluate_methods.py`, `seed42_detailed.py`,
`escalation_analysis.py`, `regenerate_figures_rev4.py`).

## Changes in Revision 5 (from the Revision 4 release)

* `REPRODUCE.md` added (table/figure-to-script map, environment, seeding, tolerance).
* `LICENSE` (MIT) and `README_ZENODO.txt` (read-me of the Zenodo archive) added.
* `.gitattributes`: files in `table9_provenance/` are stored byte-for-byte (no line-ending
  conversion), so they match the SHA-256 hashes in `table9_provenance/PROVENANCE.json` on every
  platform; in the Revision 4 commit their line endings had been converted (content unchanged).
  `.gitignore` keeps `table9_provenance/as_run_revision3/resume_run.log` despite the `*.log` rule.
* `scripts/seed42_detailed.py`: bootstrap entries also store the original-sample estimate
  (`point`); operating points are labelled as test-set (descriptive) thresholds.
  All other outputs are unchanged.
* `scripts/regenerate_figures_rev4.py`: manuscript Figure 6 (`fig8_calibration_ci`) plots the
  original-sample estimate of each metric with its percentile bootstrap 95% interval; the
  Revision 4 figure plotted and labelled the bootstrap mean (AUPRC 0.671 instead of 0.640).
  The ROC legend gives the test-set thresholds. Input/output folders are arguments.
* New: `scripts/reference_policies.py` (alert-all, alert-none and oracle rewards, Reviewer 2),
  `scripts/sweep_ab_tolerance.py` (reproduces the run a/b tolerance file),
  `scripts/stage3_extra_numbers.py` and `scripts/bn_diagnostic.py` (previously unreleased
  producers of numbers in the manuscript; computation unchanged, paths now relative to the
  release root).
* `table9_provenance/`: as-run copies of the scripts that produced the previous version's
  deterministic sweep and their log (`as_run_revision3/`), the copies from the previous code
  release (`v3.3_release_copy/`), `seeding_evidence.py` and `recompute_table9.py`. The
  deterministic runs seeded Python `random`, NumPy and TensorFlow; the non-deterministic runs
  seeded only NumPy and TensorFlow.
* `scripts/run_sweep.py`: docstring corrected (it attributed NumPy+TF-only seeding to the
  previous version's seeds 7-42; those runs also seeded Python `random`). No code change.

## Changes from the previous release (commit c041e0e)

* `uncertainty.py`: MC Dropout no longer switches BatchNorm to batch statistics
  (`bn_mode="inference"` default); the previous behaviour is `bn_mode="batch"`.
* `mdp_escalation.py`: per-stay counter (`stay_ids`), `alpha` parameter; default unchanged.
* All runners seed Python's `random` via `keras.utils.set_random_seed` (the previous
  multi-seed and determinism-check scripts in that release seeded only NumPy and TensorFlow, which is
  not sufficient in Keras 3.14.1) and take explicit output folders.
* `run_authoritative.py`, `run_multiseed_10seed_deterministic.py`,
  `determinism_check_run.py`, `run_multiseed_fast.py` and the previous figure/verification
  scripts are superseded by `run_seed42.py`, `run_sweep.py` (`--tag a/b` replaces the
  determinism check), `regenerate_figures_rev4.py` and the summary scripts.
* README claims corrected: no "Petri Net verification", "deadlock-free", fixed
  "expected results" or "verified reproduction" claims; no `main.py`.
