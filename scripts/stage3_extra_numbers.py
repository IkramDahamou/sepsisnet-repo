"""Stage 3 (round 2): extra quantities requested for the manuscript, computed
from the saved predictions of the 10-seed sweep (runs/sweep_a, run a).

  1. calibration-in-the-large: corrected MC minus deterministic, paired per seed
     (same weights), mean with t-based 95% CI, n+/n-, Wilcoxon p.
     EXPLORATORY; a single comparison outside the two Holm families.
  2. Spearman rank correlation between sigma and p(1-p), per seed, for corrected
     and legacy MC: mean, min, max over seeds.
  3. Number of seeds in which each configuration's AUROC exceeds the SOFA-style
     and the qSOFA-style AUROC on the same split.

Released in Revision 5 (unchanged computation; input and output paths are now arguments).

Usage (from the release root, with runs/ and results/ from the Zenodo archive):
  python scripts/stage3_extra_numbers.py --runs runs --sweep-summary results/sweep_summary.json --out results/stage3b_extra.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

_ap = argparse.ArgumentParser()
_ap.add_argument("--runs", required=True); _ap.add_argument("--sweep-summary", required=True); _ap.add_argument("--out", required=True)
_a = _ap.parse_args()
OUT = _a.out
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; refusing to overwrite")
seeds = json.load(open(_a.sweep_summary))["seeds_planned"]
citl_diff, rho = [], {"corrected_mc": [], "legacy_mc": []}
exceed = {m: {"SOFA": 0, "qSOFA": 0} for m in ("bilstm_only", "deterministic", "legacy_mc", "corrected_mc")}
per_seed = {}
for s in seeds:
    d = np.load(os.path.join(_a.runs, "sweep_a", f"seed_{s}", "predictions.npz"))
    y = d["yte"].astype(int)
    pc, pd_ = d["p_mc_corrected"].astype(np.float64), d["p_det"].astype(np.float64)
    citl_diff.append((pc.mean() - y.mean()) - (pd_.mean() - y.mean()))
    for m, pk, sk in (("corrected_mc", "p_mc_corrected", "std_corrected"), ("legacy_mc", "p_mc_legacy", "std_legacy")):
        p = d[pk].astype(np.float64)
        rho[m].append(float(stats.spearmanr(d[sk], p * (1 - p)).statistic))
    sofa, qs = roc_auc_score(y, d["sofa"]), roc_auc_score(y, d["qsofa"])
    for m, pk in (("bilstm_only", "p_lstm"), ("deterministic", "p_det"), ("legacy_mc", "p_mc_legacy"), ("corrected_mc", "p_mc_corrected")):
        a = roc_auc_score(y, d[pk]); exceed[m]["SOFA"] += int(a > sofa); exceed[m]["qSOFA"] += int(a > qs)
    per_seed[s] = {"citl_corrected_minus_deterministic": citl_diff[-1], "rho_corrected": rho["corrected_mc"][-1],
                   "rho_legacy": rho["legacy_mc"][-1], "sofa_auroc": sofa, "qsofa_auroc": qs}
x = np.array(citl_diff); n = len(x); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n); w = stats.wilcoxon(x)
res = {"label": "exploratory; computed from runs/sweep_a/seed_*/predictions.npz",
       "citl_corrected_minus_deterministic": {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                                              "t_ci95": [float(x.mean() - h), float(x.mean() + h)],
                                              "n_plus": int((x > 0).sum()), "n_minus": int((x < 0).sum()),
                                              "wilcoxon_W": float(w.statistic), "wilcoxon_p": float(w.pvalue),
                                              "note": "single exploratory comparison, not part of the Holm families"},
       "spearman_sigma_vs_p1mp": {m: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} for m, v in rho.items()},
       "seeds_auroc_exceeds": exceed, "per_seed": per_seed}
json.dump(res, open(OUT, "w"), indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "per_seed"}, indent=1))
