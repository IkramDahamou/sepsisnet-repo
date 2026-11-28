"""Revision 5 (Reviewer 2, comment 6): reward of reference policies on the same
test splits as the simulated escalation layer, using the released reward
function (AlertEscalationMDP.compute_reward, Equation 1 of the manuscript).

Reference policies (per test split; one decision per stay):
  alert-all   every stay receives an alert (any non-No-Action action; all three share one reward)
  alert-none  every stay receives No-Action
  oracle      alert exactly the positive stays (upper bound; uses the true labels, not a policy)

The per-stay escalation reward (primary variant) is recomputed alongside for reference.
Computed from saved predictions only (labels; the per-stay reward also uses the
corrected-MC mean and standard deviation).

Usage (from the release root, with runs/ from the Zenodo archive):
  python scripts/reference_policies.py --runs runs --out results/reference_policies.json
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sepsisnet", "src"))
from mdp_escalation import AlertAction, AlertEscalationMDP  # noqa: E402

SEEDS = [7, 13, 21, 42, 55, 67, 79, 91, 103, 115]


def tci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); sd = x.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return {"n": n, "mean": float(m), "sd": float(sd), "t_ci95": [float(m - h), float(m + h)],
            "min": float(x.min()), "max": float(x.max())}


def policies(pred):
    d = np.load(pred); y = d["yte"].astype(int); mdp = AlertEscalationMDP(2)
    r = lambda act, lab: mdp.compute_reward(act, int(lab))
    alert_all = float(sum(r(AlertAction.NOTIFY, v) for v in y))
    # all three non-No-Action actions share one reward: check that the choice of action does not matter
    same = all(r(a, v) == r(AlertAction.NOTIFY, v) for a in (AlertAction.ESCALATE, AlertAction.ICU_CODE) for v in (0, 1))
    alert_none = float(sum(r(AlertAction.NO_ACTION, v) for v in y))
    oracle = float(sum(r(AlertAction.NOTIFY if v == 1 else AlertAction.NO_ACTION, v) for v in y))
    per_stay = float(mdp.process_sequence(d["p_mc_corrected"], d["std_corrected"], y, stay_ids=np.arange(len(y)))[3].sum())
    return {"n_test": int(len(y)), "n_positive": int(y.sum()), "n_negative": int((y == 0).sum()),
            "alert_all_reward": alert_all, "alert_none_reward": alert_none, "oracle_reward": oracle,
            "per_stay_escalation_reward": per_stay, "non_no_action_actions_share_reward": bool(same)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder holding sweep_a/ and seed42_pinned_a/")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")
    res = {"reward_table": "AlertEscalationMDP.compute_reward (released mdp_escalation.py)",
           "sweep_run_a": {}, "seed42_illustrative": None}
    for s in SEEDS:
        res["sweep_run_a"][str(s)] = policies(os.path.join(a.runs, "sweep_a", f"seed_{s}", "predictions.npz"))
    res["seed42_illustrative"] = policies(os.path.join(a.runs, "seed42_pinned_a", "predictions.npz"))
    sw = res["sweep_run_a"].values()
    res["sweep_across_seeds"] = {k: tci([v[k] for v in sw]) for k in
                                 ("alert_all_reward", "alert_none_reward", "oracle_reward", "per_stay_escalation_reward")}
    res["sweep_positive_counts"] = sorted({v["n_positive"] for v in sw})
    res["sweep_negative_counts"] = sorted({v["n_negative"] for v in sw})
    mdp = AlertEscalationMDP(2)
    # reviewer's arithmetic: 18 positive and 58 negative stays
    res["reviewer_check_18_58"] = {
        "alert_all": 18 * mdp.compute_reward(AlertAction.NOTIFY, 1) + 58 * mdp.compute_reward(AlertAction.NOTIFY, 0),
        "alert_none": 18 * mdp.compute_reward(AlertAction.NO_ACTION, 1) + 58 * mdp.compute_reward(AlertAction.NO_ACTION, 0),
        "reviewer_values": {"alert_all": -1100, "alert_none": -8420}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("sweep_across_seeds", "sweep_positive_counts", "sweep_negative_counts", "seed42_illustrative", "reviewer_check_18_58")}, indent=1))


if __name__ == "__main__":
    main()
