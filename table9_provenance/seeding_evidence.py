"""Revision 5 (Reviewer 2, comment 5): which random generators were seeded in
each set of runs behind Table 9 (previous version, deterministic vs
non-deterministic 10-seed reruns). Reads only files in this folder and the
sweep summary; writes a JSON evidence file. No training, no TensorFlow.

Evidence used
  1. Static reading of each script that produced Table 9 rows: does it seed
     Python's `random` (random.seed / keras.utils.set_random_seed), NumPy and
     TensorFlow before data generation and before each model build?
  2. Which script produced which seed:
       - non-deterministic set: run_multiseed_10seed.py, all 10 seeds in one loop;
       - deterministic set, seeds 55-115: run_multiseed_resume.py (as_run_revision3/resume_run.log
         lists exactly these seeds and its printed rows equal the saved rows);
       - deterministic set, seeds 7, 13, 21, 42: run_multiseed_10seed_deterministic.py. Two versions of
         this script exist: the copy that was in the Revision 3 working folder (as_run_revision3/) and the
         copy later placed in the v3.3 release. Only the as-run copy writes the seed-42 'note' string that
         the saved seed-42 row carries; the v3.3 copy writes note=None for every seed.
  3. Behavioural check (Revision 4 Stage 2): run a of the Revision 4 sweep, which seeds Python, NumPy and
     TensorFlow (keras.utils.set_random_seed), reproduces the deterministic and BiLSTM-only values of all
     10 seeds of the deterministic set at 4 decimals (results/sweep_summary.json, table7_check).

Usage (from the release root, with results/ from the Zenodo archive):
  python table9_provenance/seeding_evidence.py --sweep-summary results/sweep_summary.json --out results/table9_seeding_evidence.json
"""
import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
AS_RUN = os.path.join(HERE, "as_run_revision3")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def seeding_calls(path):
    src = open(path, encoding="utf-8").read()
    code = re.sub(r'"""[\s\S]*?"""', "", src)            # drop docstrings
    code = "\n".join(l.split("#")[0] for l in code.splitlines())  # drop comments
    # Python's random: a bare `random.seed(` (not `np.random.seed(` / `tf.random...`) or keras set_random_seed
    return {"python_random": bool(re.search(r"(?<![\w.])random\.seed\(", code) or "set_random_seed(" in code),
            "numpy": "np.random.seed(" in code or "set_random_seed(" in code,
            "tensorflow": "tf.random.set_seed(" in code or "set_random_seed(" in code,
            "op_determinism": "enable_op_determinism" in code,
            "onednn_disabled": 'TF_ENABLE_ONEDNN_OPTS"] = "0"' in code or "TF_ENABLE_ONEDNN_OPTS\"] = \"0\"" in code,
            "single_thread": "set_intra_op_parallelism_threads(1)" in code}


def writes_seed42_note(path):
    code = open(path, encoding="utf-8").read()
    return "NOT the manuscript's primary seed-42 config" in code.split('"""', 2)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-summary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")
    det = {r["seed"]: r for r in json.load(open(os.path.join(HERE, "multiseed_results_10seed_deterministic.json")))}
    nd = {r["seed"]: r for r in json.load(open(os.path.join(HERE, "multiseed_results_10seed_nondeterministic.json")))}
    seeds = sorted(det)

    scripts = {
        "nondeterministic_set": os.path.join(HERE, "run_multiseed_10seed.py"),
        "deterministic_set_first_runner_as_run": os.path.join(AS_RUN, "run_multiseed_10seed_deterministic.py"),
        "deterministic_set_resume_runner": os.path.join(AS_RUN, "run_multiseed_resume.py"),
    }
    calls = {k: {"file": os.path.relpath(v, HERE).replace("\\", "/"), "sha256": sha(v), **seeding_calls(v)} for k, v in scripts.items()}

    # resume log: which seeds it ran, and do its printed rows equal the saved rows?
    log = open(os.path.join(AS_RUN, "resume_run.log"), encoding="utf-8").read()
    loaded = json.loads(re.search(r"\[resume\] loaded \d+ existing seed\(s\): (\[[^\]]*\])", log).group(1))
    rows = [json.loads(l) for l in log.splitlines() if l.startswith('{"seed"')]
    resume_seeds = [r["seed"] for r in rows]
    rows_equal = all(r == det[r["seed"]] for r in rows)

    # seeds 7-42: which version of the first runner?
    note42 = det[42].get("note")
    as_run_writes_note = writes_seed42_note(scripts["deterministic_set_first_runner_as_run"])
    release_copy = os.path.join(HERE, "v3.3_release_copy", "run_multiseed_10seed_deterministic.py")
    v33 = {"present_in_release": os.path.exists(release_copy)}
    if v33["present_in_release"]:
        v33.update({"sha256": sha(release_copy), **seeding_calls(release_copy), "writes_seed42_note": writes_seed42_note(release_copy)})

    S = json.load(open(a.sweep_summary))
    t7 = S["table7_check"]["per_seed"]
    t7_by_seed = {int(s): all(v["match_at_4dp"] for k, v in r.items() if not k.startswith("legacy")) for s, r in t7.items()}

    per_seed = {}
    for s in seeds:
        first = s in loaded
        per_seed[str(s)] = {
            "deterministic_set": {"script": "as_run_revision3/run_multiseed_10seed_deterministic.py" if first else "as_run_revision3/run_multiseed_resume.py",
                                  "python_random_seeded": calls["deterministic_set_first_runner_as_run" if first else "deterministic_set_resume_runner"]["python_random"],
                                  "revision4_python_seeded_rerun_matches_4dp": t7_by_seed.get(s)},
            "nondeterministic_set": {"script": "run_multiseed_10seed.py", "python_random_seeded": calls["nondeterministic_set"]["python_random"]},
        }
    consistent = all(v["deterministic_set"]["python_random_seeded"] == v["nondeterministic_set"]["python_random_seeded"] for v in per_seed.values())
    res = {
        "question": "Was Python's random generator consistently seeded in both sets of runs behind Table 9?",
        "answer_consistently_seeded": consistent,
        "summary": ("Deterministic set: Python random, NumPy and TensorFlow seeded for every seed "
                    "(seeds 7-42 by the as-run first runner, seeds 55-115 by the resume runner). "
                    "Non-deterministic set: only NumPy and TensorFlow seeded, for every seed; Python random not seeded. "
                    "In Keras 3 the weight initialisers and Dropout layers draw their seeds from Python random, so the "
                    "two sets differ in initial weights and Dropout masks as well as in TensorFlow execution settings."),
        "script_seeding_calls": calls,
        "resume_log": {"seeds_already_present_before_resume": loaded, "seeds_run_by_resume": resume_seeds,
                       "printed_rows_equal_saved_rows": rows_equal},
        "seeds_7_13_21_42": {"saved_seed42_note": note42,
                             "as_run_first_runner_writes_this_note": as_run_writes_note,
                             "v3.3_release_copy": v33,
                             "conclusion": "rows for seeds 7, 13, 21 and 42 were written by the as-run first runner, which seeds Python random"},
        "behavioural_check_revision4": {"source": os.path.basename(a.sweep_summary) + ": table7_check.per_seed",
                                        "seeds_matching_at_4dp": sorted(s for s, ok in t7_by_seed.items() if ok),
                                        "all_10_match": all(t7_by_seed.values())},
        "per_seed": per_seed,
        "execution_settings": {"deterministic_set": "op determinism, oneDNN off, 1 thread",
                               "nondeterministic_set": "TensorFlow defaults (oneDNN on, multi-threaded), all 10 seeds in one process"},
    }
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("answer_consistently_seeded", "summary", "resume_log", "seeds_7_13_21_42", "behavioural_check_revision4")}, indent=1))


if __name__ == "__main__":
    main()
