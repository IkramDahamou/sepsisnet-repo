"""Deterministic version of the extended 10-seed multi-seed variability run
(Reviewer 2 major #5).

Same methodology/config as run_multiseed_10seed.py (no architectural or
hyperparameter changes): same MIMICDataGenerator/MIMICPreprocessor data
generation and train/test-split procedure, same SepsisNetModel
architectures, same max_epochs=15 (EarlyStopping patience=5,
restore_best_weights), same MC dropout passes=50, same seed list.

The only difference from run_multiseed_10seed.py is that this script
forces bit-reproducible execution:
  - PYTHONHASHSEED fixed (re-execs itself once to apply it, since it must
    be set before the interpreter starts)
  - TF_ENABLE_ONEDNN_OPTS=0 (oneDNN CPU kernels are explicitly documented
    as non-deterministic; standard Eigen kernels are used instead)
  - TF_DETERMINISTIC_OPS=1
  - intra/inter-op parallelism pinned to 1 thread (removes floating-point
    reduction-order nondeterminism from multi-threaded ops)
  - tf.config.experimental.enable_op_determinism()
  - python's `random`, numpy, and tf.random all reseeded per seed

This was added after a diagnostic (scripts/diagnose_seed42.py) showed that
the non-deterministic version of this experiment (run_multiseed_10seed.py)
produced different results for the SAME seed on different runs.

Saves incrementally to multiseed_results_10seed_deterministic.json.
"""
import os, sys

# PYTHONHASHSEED can only take effect if set before the interpreter starts,
# so this script must be invoked as `PYTHONHASHSEED=0 python run_....py`.
# (os.execv-based self re-exec was tried and is unreliable on Windows —
# it silently broke stdio redirection in testing.)
assert os.environ.get("PYTHONHASHSEED") == "0", (
    "Run with PYTHONHASHSEED=0 set in the environment before python starts."
)

import json, time, random, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sepsisnet", "src"))

import numpy as np
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()

from tensorflow.keras import callbacks
from data_loader import MIMICDataGenerator, MIMICPreprocessor
from models import SepsisNetModel
from uncertainty import MonteCarloDropout
from sklearn.metrics import roc_auc_score, average_precision_score

SEEDS = [7, 13, 21, 42, 55, 67, 79, 91, 103, 115]
MAX_EPOCHS = 15
MC_PASSES  = 50

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "multiseed_results_10seed_deterministic.json")


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    tf.random.set_seed(s)


def run_seed(s):
    t0 = time.time()
    seed_everything(s)

    gen = MIMICDataGenerator(500, 240, 20, 0.236, random_seed=s)
    X, y, _ = gen.generate()
    pre = MIMICPreprocessor(random_seed=s)
    Xtr, Xval, Xte, ytr, yval, yte = pre.split(X, y)
    Xtr_n, Xval_n, Xte_n = pre.normalize(Xtr, Xval, Xte)

    def es():
        return callbacks.EarlyStopping(patience=5, restore_best_weights=True,
                                       monitor="val_loss")

    seed_everything(s)
    full = SepsisNetModel.build_model(input_shape=(240, 20))
    full.fit(Xtr_n, ytr, validation_data=(Xval_n, yval),
             epochs=MAX_EPOCHS, batch_size=32, callbacks=[es()], verbose=0)
    p_det = full.predict(Xte_n, verbose=0).ravel()
    au_det = float(roc_auc_score(yte, p_det))
    ap_det = float(average_precision_score(yte, p_det))
    mcd = MonteCarloDropout(full, n_iterations=MC_PASSES)
    p_mc, std, var = mcd.predict_with_uncertainty(Xte_n)
    au_mc = float(roc_auc_score(yte, p_mc))
    ap_mc = float(average_precision_score(yte, p_mc))

    seed_everything(s)
    lstm = SepsisNetModel.build_model(input_shape=(240, 20), conv_filters=())
    lstm.fit(Xtr_n, ytr, validation_data=(Xval_n, yval),
             epochs=MAX_EPOCHS, batch_size=32, callbacks=[es()], verbose=0)
    p_lstm = lstm.predict(Xte_n, verbose=0).ravel()
    au_l = float(roc_auc_score(yte, p_lstm))
    ap_l = float(average_precision_score(yte, p_lstm))

    row = {
        "seed": s,
        "test_positives": int(yte.sum()),
        "CNN_LSTM_deterministic": {"AUROC": round(au_det, 4), "AUPRC": round(ap_det, 4)},
        "CNN_LSTM_MC":             {"AUROC": round(au_mc, 4),  "AUPRC": round(ap_mc, 4)},
        "LSTM_only":               {"AUROC": round(au_l, 4),   "AUPRC": round(ap_l, 4)},
        "elapsed_sec": round(time.time() - t0, 1),
        "max_epochs": MAX_EPOCHS, "mc_passes": MC_PASSES,
        "determinism_config": {
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "TF_ENABLE_ONEDNN_OPTS": os.environ.get("TF_ENABLE_ONEDNN_OPTS"),
            "TF_DETERMINISTIC_OPS": os.environ.get("TF_DETERMINISTIC_OPS"),
            "intra_op_threads": 1, "inter_op_threads": 1,
            "enable_op_determinism": True,
        },
        "note": ("rerun under fast-sweep config (epochs=15, MC=50); "
                 "NOT the manuscript's primary seed-42 config (epochs=30, MC=100)")
                if s == 42 else None,
    }
    return row


if __name__ == "__main__":
    results = []
    for s in SEEDS:
        print(f"\n===== seed {s} ===== (elapsed clock: {time.strftime('%H:%M:%S')})", flush=True)
        row = run_seed(s)
        results.append(row)
        print(json.dumps(row), flush=True)
        json.dump(results, open(OUT_PATH, "w"), indent=2)

    print(f"\n[done] {len(results)}/{len(SEEDS)} seeds completed. Saved to {OUT_PATH}", flush=True)
