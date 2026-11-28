# REPRODUCE — from saved outputs to every table and figure

Companion to *A Reproducible Deep Learning Baseline for Synthetic ICU Sepsis-Status
Classification with Monte Carlo Dropout and Simulated Alert Escalation*
(Dahamou, Elbazzazi & Daoui), Revision 5.
Code: GitHub, release tag `v5.0-revision5`. Archive with trained weights, predictions and results:
Zenodo, DOI `10.5281/zenodo.24636137`. **Synthetic data only; no real patient data.**

## Layout assumed by every command

Unpack the Zenodo archive and run every command from its top folder, which holds the code
(`sepsisnet/`, `scripts/`, `tests/`, `reference/`, `reference_data/`, `table9_provenance/`)
next to the saved outputs (`runs/`, `diagnostics/`, `results/`). The GitHub repository
holds the code only; `runs/`, `diagnostics/` and `results/` come from Zenodo.

The scripts refuse to overwrite an existing output file, so the recomputation commands below
write to a new folder, `check/`, whose files can then be compared with `results/`
(the shipped `results/` files are the ones the manuscript numbers are generated from).

```
mkdir check
```

## Categories

| Category | Meaning |
|---|---|
| **Primary sweep** | 10 training seeds (7, 13, 21, 42, 55, 67, 79, 91, 103, 115), run a (`runs/sweep_a/`); 15 epochs max, 50 MC passes. Run b (`runs/sweep_b/`) is used only to measure the reproducibility tolerance. |
| **Illustrative seed-42 run** | One run, seed 42, 30 epochs max, 100 MC passes (`runs/seed42_pinned_a/`; replicate `runs/seed42_pinned_b/`). Not a primary result. |
| **Previous-version analysis** | Results of the previous version (Revision 3), reproduced from released provenance files; not re-run. |
| **Static** | No computation from saved outputs (design constants, diagrams). |

## Tables

| Table | Content | Category | Script and command (from saved outputs) | Configuration | Saved files read | Output |
|---|---|---|---|---|---|---|
| 1 | Hyperparameters | Static | none (values from the code and run configurations) | `sepsisnet/src/models.py` defaults; `runs/sweep_a/seed_7/config.json` (max epochs 15, 50 MC); `runs/seed42_pinned_a/config.json` (30 epochs, 100 MC); parameter counts in `runs/seed42_pinned_a/run_checks.json` | — | — |
| 2 | Discrimination and calibration, 10 seeds | Primary sweep | `python scripts/summarize_sweep.py --out check/sweep_summary.json --md check/sweep_summary.md` | `runs/sweep_a/seed_*/config.json` | `runs/sweep_a/seed_*/predictions.npz`, `metrics.json` (per-seed metrics from `scripts/evaluate_methods.py`); `runs/sweep_b/seed_*/` | `results/sweep_summary.json` (`per_method_summary`) |
| 3 | Uncertainty diagnostics, 10 seeds | Primary sweep | same as Table 2 | same | same | `results/sweep_summary.json` (`per_method_summary`) |
| 4 | Paired comparisons (Wilcoxon, Holm) | Primary sweep | same as Table 2 | same | same | `results/sweep_summary.json` (`paired_comparisons`) |
| 5 | Escalation over 10 seeds, with reference policies | Primary sweep | same as Table 2, and `python scripts/reference_policies.py --runs runs --out check/reference_policies.json` | reward table in `sepsisnet/src/mdp_escalation.py`; shuffled-order seed 20261015 (in `summarize_sweep.py`) | `runs/sweep_a/seed_*/predictions.npz` | `results/sweep_summary.json` (`escalation_across_seeds`); `results/reference_policies.json` (`sweep_across_seeds`) |
| 6 | Seed-42 run: AUROC/AUPRC of all configurations | Illustrative seed-42 run | `python scripts/seed42_detailed.py --run runs/seed42_pinned_a --out check/seed42_pinned_detailed_rev5.json` | `runs/seed42_pinned_a/config.json` | `runs/seed42_pinned_a/predictions.npz`, `config.json`, `run_checks.json` | `results/seed42_pinned_detailed_rev5.json` (`ablation`, `sofa_qsofa_same_cohort`) |
| 7 | Descriptive operating points (thresholds read from the test-set ROC curve) | Illustrative seed-42 run | same as Table 6 | same | same | `results/seed42_pinned_detailed_rev5.json` (`operating_points`) |
| 8 | Escalation on the seed-42 run, with reference policies | Illustrative seed-42 run | `python scripts/escalation_analysis.py runs/seed42_pinned_a/predictions.npz --p-key p_mc_corrected --std-key std_corrected --out check/seed42_pinned_escalation_corrected.json`, and `scripts/reference_policies.py` (Table 5 command) | `alpha` 0.10 (default), 10,000 shuffled orders, seed 20261015 | `runs/seed42_pinned_a/predictions.npz` | `results/seed42_pinned_escalation_corrected.json`; `results/reference_policies.json` (`seed42_illustrative`) |
| 9 | Deterministic vs non-deterministic reruns | Previous-version analysis | `python table9_provenance/recompute_table9.py` (recomputes and checks); seeding of the two sets: `python table9_provenance/seeding_evidence.py --sweep-summary results/sweep_summary.json --out check/table9_seeding_evidence.json` | runner scripts in `table9_provenance/` (`run_multiseed_10seed.py`; `as_run_revision3/`) | `table9_provenance/multiseed_results_10seed_deterministic.json`, `multiseed_results_10seed_nondeterministic.json` | `table9_provenance/multiseed_deterministic_vs_nondeterministic_comparison.json`; `results/table9_seeding_evidence.json` |

## Figures

All output-dependent figures are drawn by one script, from saved files only:

```
python scripts/regenerate_figures_rev4.py --runs runs --results results --figdir check/figures
```

| Figure | File | Content | Category | Saved files read |
|---|---|---|---|---|
| 1 | `figures/fig2_cnn_lstm.png` | Architecture diagram | Static | — |
| 2 | `figures/fig3_petri_net.png` | Conceptual Petri Net diagram | Static | — |
| 3 | `fig9_multiseed` | Per-seed AUROC, AUPRC, error detection | Primary sweep | `runs/sweep_a/seed_*/metrics.json`, `results/sweep_summary.json` |
| 4 | `fig4a_roc_curve` | ROC curve with the Table 7 operating points | Illustrative seed-42 run | `runs/seed42_pinned_a/predictions.npz`, `results/seed42_pinned_detailed_rev5.json` |
| 5 | `fig4b_pr_curve` | Precision-recall curve (AUPRC = average precision) | Illustrative seed-42 run | `runs/seed42_pinned_a/predictions.npz` |
| 6 | `fig8_calibration_ci` | Reliability diagram; original-sample estimates with percentile bootstrap 95% intervals | Illustrative seed-42 run | `results/seed42_pinned_detailed_rev5.json` (`calibration`, `bootstrap_ci`: `point`, `lo`, `hi`) |
| 7 | `fig5_uncertainty` | Predictive SD vs probability, corrected and legacy MC | Illustrative seed-42 run | `runs/seed42_pinned_a/predictions.npz`, `results/seed42_pinned_detailed_rev5.json` |
| 8 | `fig6_error_detection` | SD of correct vs wrong stays; risk-coverage | Illustrative seed-42 run | `runs/seed42_pinned_a/predictions.npz`, `results/seed42_pinned_detailed_rev5.json` |
| 9 | `fig7_alpha_sensitivity` | Sensitivity to alpha | Illustrative seed-42 run | `results/seed42_pinned_detailed_rev5.json` (`alpha_sensitivity`) |

File names follow the previous version's numbering; the column *Figure* gives the manuscript number.

## Numbers in the text outside the tables

| Text | Category | Command | Output |
|---|---|---|---|
| Reproducibility tolerance, run a vs run b (Section 3.7) | Primary sweep | Table 2 command (`reproducibility_a_vs_b`), then `python scripts/sweep_ab_tolerance.py --runs runs --sweep-summary results/sweep_summary.json --out check/sweep_ab_tolerance.json` | `results/sweep_summary.json`, `results/sweep_ab_tolerance.json` |
| Match with the previous deterministic multi-seed table (Section 3.7) | Primary sweep vs previous version | Table 2 command (`table7_check`; reads `reference_data/`) | `results/sweep_summary.json` |
| Calibration-in-the-large difference, Spearman correlations, seeds above SOFA/qSOFA (Sections 3.3, 4.1) | Primary sweep | `python scripts/stage3_extra_numbers.py --runs runs --sweep-summary results/sweep_summary.json --out check/stage3b_extra.json` | `results/stage3b_extra.json` |
| Seed-42 calibration, variance, error detection, alpha, onset (Section 4.5) | Illustrative seed-42 run | Table 6 command | `results/seed42_pinned_detailed_rev5.json` |
| Batch Normalization statistics (Limitations) | Illustrative seed-42 run (diagnostic) | `python scripts/bn_diagnostic.py --run runs/seed42_pinned_a --out-dir check/bn_pinned --skip-recal` (inference only; needs TensorFlow) | `diagnostics/bn_pinned/bn_stored_vs_population_stats.json` |
| Recalibration diagnostic, earlier seed-42 model (Limitations) | Diagnostic | `python scripts/bn_diagnostic.py --out-dir check/bn` (on `runs/seed42_a`; inference only); `python scripts/evaluate_methods.py diagnostics/bn/recalibrated_predictions.npz --out check/recalibrated_metrics.json`; `python scripts/evaluate_methods.py runs/seed42_a/predictions.npz --out check/seed42_metrics.json` | `diagnostics/bn/`, `results/seed42_metrics.json` |
| Number of passing tests (Section 3.3) | — | `python -m pytest tests -v` | — |

## Re-training (not needed to check any number)

The commands below regenerate the runs themselves (hours on CPU). Results match the
archived runs only up to the measured tolerance (Section 3.7 of the manuscript), not
bit-for-bit. Set these variables **before** Python starts:

```
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
python scripts/run_sweep.py --scheme keras_set_random_seed --tag a      # runs/sweep_a (reported)
python scripts/run_sweep.py --scheme keras_set_random_seed --tag b      # runs/sweep_b (tolerance only)
python scripts/run_seed42.py --out runs/<new_folder>                    # as runs/seed42_pinned_a
python scripts/compare_runs.py runs/seed42_pinned_a runs/<new_folder> --out check/<file>.json
```

`runs/seed42_a/` and `runs/seed42_b/` are earlier seed-42 runs of the same script made
before thread pinning was added (other QR branch); they are used only by the Batch
Normalization diagnostic and the branch-gap statement.

## Environment, seeding and tolerance

* Python 3.13.1, TensorFlow 2.21.0, Keras 3.14.1, NumPy 2.2.6, scikit-learn 1.8.0
  (`requirements.txt`); Windows 11, CPU only. Each run's `config.json` records the versions,
  settings and environment variables it was run with, and each run folder's `manifest.json`
  the SHA-256 of its files.
* Execution: `TF_ENABLE_ONEDNN_OPTS=0`, TensorFlow op determinism, one intra-op and one
  inter-op thread, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `PYTHONHASHSEED=0`.
* Seeding: `keras.utils.set_random_seed(seed)` (Python `random`, NumPy, TensorFlow) before
  data generation and before each model build; the data generator and the train/validation/test
  split use the same seed; MC Dropout seed generators are reset from the training seed before
  the passes (identical masks for legacy and corrected MC). Bootstrap: `numpy.random.default_rng(42)`,
  2000 resamples; shuffled stay orders: `numpy.random.default_rng(20261015)`.
* Tolerance (run a vs run b, separate processes): 5 of 10 seeds bit-identical; the others
  differ by at most 0.114 in a predicted probability, 0.013 in a per-seed AUROC or AUPRC,
  0.052 in a per-seed variance ratio, and 0.0054 in any 10-seed mean (`results/sweep_ab_tolerance.json`).
  Cause: the QR decomposition of the Keras orthogonal initialiser returns one of two results
  in different processes on this platform.
* Metric definitions: AUPRC is average precision (`sklearn.metrics.average_precision_score`)
  everywhere; calibration-in-the-large = mean predicted probability − observed prevalence;
  ECE with 10 equal-width bins, empty bins skipped, weights = bin counts / N
  (Section 3.7 of the manuscript).
