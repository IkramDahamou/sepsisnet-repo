"""Reproducibility tolerance between the two replicate sweeps (run a, reported;
run b, reproducibility only), from the saved per-seed metrics files.

Revision 5: this script makes the Revision 4 file results/sweep_ab_sensitivity.json
reproducible from released code (it had been produced by an unreleased one-off
command); the output is checked against that file.

  largest_metric_diffs : for each method.metric in the tolerance set, the largest
                         |run a - run b| over the 10 seeds (entries equal to 0 omitted)
  run_a_vs_run_b_means : 10-seed means of selected metrics in run a and in run b
  failing_seeds        : seeds whose metrics differ at 3 decimals (from results/sweep_summary.json)

Usage (from the release root, with runs/ and results/ from the Zenodo archive):
  python scripts/sweep_ab_tolerance.py --runs runs --sweep-summary results/sweep_summary.json --out results/sweep_ab_tolerance.json
"""
import argparse
import json
import os
import sys

import numpy as np

SEEDS = [7, 13, 21, 42, 55, 67, 79, 91, 103, 115]
METHODS = ["deterministic", "legacy_mc", "corrected_mc", "bilstm_only"]
TOL_KEYS = ["AUROC", "AUPRC", "Brier", "ECE_10bin", "variance_ratio_sepsis_over_normal",
            "AUROC_error_given_sigma", "AUROC_error_baseline_neg_abs_p_minus_0.5"]
MEAN_KEYS = ["AUROC", "AUPRC", "ECE_10bin", "variance_ratio_sepsis_over_normal",
             "AUROC_error_given_sigma", "AUROC_error_sigma_minus_baseline"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--sweep-summary", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")
    M = {t: {s: json.load(open(os.path.join(a.runs, f"sweep_{t}", f"seed_{s}", "metrics.json")))["methods"] for s in SEEDS} for t in "ab"}
    largest = {}
    for m in METHODS:
        for k in TOL_KEYS:
            if M["a"][SEEDS[0]][m].get(k) is None:
                continue
            d = max(abs(M["a"][s][m][k] - M["b"][s][m][k]) for s in SEEDS)
            if d > 0:
                largest[f"{m}.{k}"] = d
    means = {}
    for m in METHODS:
        for k in MEAN_KEYS:
            if M["a"][SEEDS[0]][m].get(k) is None:
                continue
            means[f"{m}.{k}"] = {"run_a_mean": float(np.mean([M["a"][s][m][k] for s in SEEDS])),
                                 "run_b_mean": float(np.mean([M["b"][s][m][k] for s in SEEDS]))}
    S = json.load(open(a.sweep_summary))
    failing = [s for s, r in S["reproducibility_a_vs_b"].items() if r["status"] != "PASS"]
    res = {"failing_seeds": failing, "largest_metric_diffs": largest, "run_a_vs_run_b_means": means}
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"max per-seed |a-b| AUROC/AUPRC: {max(v for k, v in largest.items() if k.endswith(('.AUROC', '.AUPRC'))):.4f}; "
          f"max |mean a - mean b|: {max(abs(v['run_a_mean'] - v['run_b_mean']) for v in means.values()):.4f}; failing seeds {failing}")


if __name__ == "__main__":
    main()
