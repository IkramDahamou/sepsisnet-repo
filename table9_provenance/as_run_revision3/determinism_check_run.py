"""Single-seed, single-run helper for the determinism verification test.

Runs the exact same pipeline as run_multiseed_10seed_deterministic.py for
ONE seed, and saves both the rounded metrics and the raw, full-precision
prediction arrays (p_det, p_mc, std, p_lstm) so that two independent
process invocations for the same seed can be compared byte-for-byte, not
just at the rounded-metric level.

Usage: python determinism_check_run.py <seed> <run_tag>
Writes: determinism_check_seed<seed>_<run_tag>.npz  and  .json
"""
import os, sys

assert os.environ.get("PYTHONHASHSEED") == "0", (
    "Run this script with PYTHONHASHSEED=0 set in the environment BEFORE "
    "python starts (e.g. `PYTHONHASHSEED=0 python determinism_check_run.py ...`); "
    "os.execv-based re-exec is unreliable on Windows and is not used here."
)

import json, random, warnings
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

SEED = int(sys.argv[1])
RUN_TAG = sys.argv[2]
MAX_EPOCHS = 15
MC_PASSES = 50

def seed_everything(s):
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)

seed_everything(SEED)
gen = MIMICDataGenerator(500, 240, 20, 0.236, random_seed=SEED)
X, y, _ = gen.generate()
pre = MIMICPreprocessor(random_seed=SEED)
Xtr, Xval, Xte, ytr, yval, yte = pre.split(X, y)
Xtr_n, Xval_n, Xte_n = pre.normalize(Xtr, Xval, Xte)

def es():
    return callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss")

seed_everything(SEED)
full = SepsisNetModel.build_model(input_shape=(240, 20))
full.fit(Xtr_n, ytr, validation_data=(Xval_n, yval),
         epochs=MAX_EPOCHS, batch_size=32, callbacks=[es()], verbose=0)
p_det = full.predict(Xte_n, verbose=0).ravel()
au_det = float(roc_auc_score(yte, p_det)); ap_det = float(average_precision_score(yte, p_det))

mcd = MonteCarloDropout(full, n_iterations=MC_PASSES)
p_mc, std, var = mcd.predict_with_uncertainty(Xte_n)
au_mc = float(roc_auc_score(yte, p_mc)); ap_mc = float(average_precision_score(yte, p_mc))

seed_everything(SEED)
lstm = SepsisNetModel.build_model(input_shape=(240, 20), conv_filters=())
lstm.fit(Xtr_n, ytr, validation_data=(Xval_n, yval),
         epochs=MAX_EPOCHS, batch_size=32, callbacks=[es()], verbose=0)
p_lstm = lstm.predict(Xte_n, verbose=0).ravel()
au_l = float(roc_auc_score(yte, p_lstm)); ap_l = float(average_precision_score(yte, p_lstm))

out_dir = os.path.dirname(os.path.abspath(__file__))
np.savez(os.path.join(out_dir, "..", f"determinism_check_seed{SEED}_{RUN_TAG}.npz"),
         p_det=p_det, p_mc=p_mc, std=std, p_lstm=p_lstm, yte=yte)

metrics = {
    "seed": SEED, "run_tag": RUN_TAG,
    "CNN_LSTM_deterministic": {"AUROC": round(au_det, 6), "AUPRC": round(ap_det, 6)},
    "CNN_LSTM_MC":             {"AUROC": round(au_mc, 6),  "AUPRC": round(ap_mc, 6)},
    "LSTM_only":               {"AUROC": round(au_l, 6),   "AUPRC": round(ap_l, 6)},
}
json.dump(metrics, open(os.path.join(out_dir, "..", f"determinism_check_seed{SEED}_{RUN_TAG}.json"), "w"), indent=2)
print(json.dumps(metrics), flush=True)
