"""Revision 5: recompute manuscript Table 9 (previous version, deterministic vs
non-deterministic reruns of the same 10 seeds) from the two raw result files in
this folder, and check it against the saved comparison file.

compare_det_vs_nondet.py is the original Revision 3 script, kept unchanged for
provenance; it reads its inputs from the parent folder (the Revision 3 layout),
so it is not run in place. This script applies the same computation (absolute
per-seed differences; mean and max per model and pooled) and does not overwrite
anything.

Usage:  python table9_provenance/recompute_table9.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("LSTM_only", "BiLSTM-only"), ("CNN_LSTM_deterministic", "CNN-BiLSTM (det.)"), ("CNN_LSTM_MC", "CNN-BiLSTM + legacy MC")]


def main():
    det = {r["seed"]: r for r in json.load(open(os.path.join(HERE, "multiseed_results_10seed_deterministic.json")))}
    nd = {r["seed"]: r for r in json.load(open(os.path.join(HERE, "multiseed_results_10seed_nondeterministic.json")))}
    saved = json.load(open(os.path.join(HERE, "multiseed_deterministic_vs_nondeterministic_comparison.json")))
    assert set(det) == set(nd) and len(det) == 10
    rows, pool, ok = [], {"AUROC": [], "AUPRC": []}, True
    for m, lab in MODELS:
        r = {}
        for k in ("AUROC", "AUPRC"):
            d = [abs(det[s][m][k] - nd[s][m][k]) for s in sorted(det)]
            pool[k] += d
            r[k] = (sum(d) / len(d), max(d))
            for stat, v in (("mean", r[k][0]), ("max", r[k][1])):
                ok &= saved["per_model"][m][f"{k}_abs_diff_{stat}"] == round(v, 4)   # saved file is rounded to 4 dp
        rows.append((lab, r))
    for k in ("AUROC", "AUPRC"):
        for stat, v in (("mean", sum(pool[k]) / len(pool[k])), ("max", max(pool[k]))):
            ok &= saved["overall"][f"{k}_abs_diff_{stat}"] == round(v, 4)
    print(f"{'Configuration':26s} |dAUROC| mean  max   |dAUPRC| mean  max")
    for lab, r in rows:
        print(f"{lab:26s} {r['AUROC'][0]:.3f}  {r['AUROC'][1]:.3f}    {r['AUPRC'][0]:.3f}  {r['AUPRC'][1]:.3f}")
    print(f"{'Pooled (all rows)':26s} {sum(pool['AUROC']) / 30:.3f}  {max(pool['AUROC']):.3f}    "
          f"{sum(pool['AUPRC']) / 30:.3f}  {max(pool['AUPRC']):.3f}")
    print("matches saved comparison file:", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
