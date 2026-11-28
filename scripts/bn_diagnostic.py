"""Stage 2 / A2: BatchNorm moving-statistic convergence diagnostic (seed 42).

DIAGNOSTIC ONLY. Recalibrated statistics are never written back to
runs/seed42_a and are not part of the method.

Three quantities are kept distinct everywhere:
  stored      : moving_mean / moving_variance in runs/seed42_a/cnn_bilstm.weights.h5
  population  : exact training-set population statistics of each BN layer's
                input (350 training stays x 240 timesteps per channel; biased
                variance, as Keras uses)
  recalibrated: results after writing sequentially recomputed population
                statistics into a COPY of the model

Procedures (Dropout OFF throughout, i.e. training=False; batch size 32;
training-set inputs only, normalized exactly as in training; no labels used):
  A2.2 discrepancy : inputs of BN layer k computed with ALL upstream BN layers
                     in inference mode using their STORED statistics.
  A2.3 recalibration: k = 1..3 sequentially; inputs of BN layer k computed with
                     upstream layers 1..k-1 already using RECALIBRATED statistics.
  Supplementary (labelled, not used for any decision): "training-mode" estimate
                     of BN-k inputs with upstream Dropout active and upstream BN
                     using per-batch statistics (as during training), on a
                     throwaway copy so no statistics are altered.

Usage (released in Revision 5 as scripts/bn_diagnostic.py; paths relative to the release root):
  PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 python scripts/bn_diagnostic.py                       (runs/seed42_a -> diagnostics/bn)
  PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 python scripts/bn_diagnostic.py --run runs/seed42_pinned_a --out-dir diagnostics/bn_pinned --skip-recal
"""
import os
import sys

assert os.environ.get("PYTHONHASHSEED") == "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.dont_write_bytecode = True

import json
import math
import warnings

warnings.filterwarnings("ignore")
REV4 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # Revision 5: release root (script in scripts/)
sys.path.insert(0, os.path.join(REV4, "sepsisnet", "src"))

import numpy as np
import tensorflow as tf
import keras

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.config.experimental.enable_op_determinism()

from data_loader import MIMICDataGenerator, MIMICPreprocessor
from models import SepsisNetModel
from uncertainty import MonteCarloDropout, batchnorm_layers

import argparse as _ap
_p = _ap.ArgumentParser()
_p.add_argument("--run", default="runs/seed42_a", help="run folder relative to the release root")
_p.add_argument("--out-dir", default="diagnostics/bn", help="output folder relative to the release root")
_p.add_argument("--skip-recal", action="store_true", help="A2.1/A2.2 only (no diagnostic recalibration)")
_ARGS = _p.parse_args()
OUT = os.path.join(REV4, _ARGS.out_dir)
RUN = os.path.join(REV4, _ARGS.run)
os.makedirs(OUT, exist_ok=True)
BATCH = 32
SEED = 42

# Pre-declared thresholds (fixed before any A2 number was computed)
THRESHOLDS = {
    "unconverged_if_any_layer_exceeds": {
        "variance_relative_L2": 0.10,
        "median_standardized_mean_shift": 0.10},
    "material_change_corrected_mc_if_any": {
        "abs_change_calibration_in_the_large": 0.05,
        "abs_change_ECE_10bin": 0.03,
        "variance_ratio_relative_change": 0.25,
        "variance_ratio_crosses_1": True,
        "abs_change_AUROC_error_given_sigma": 0.05},
}


def build_loaded():
    keras.utils.set_random_seed(SEED)
    m = SepsisNetModel.build_model(input_shape=(240, 20))
    m.load_weights(os.path.join(RUN, "cnn_bilstm.weights.h5"))
    return m


def bn_input_stats(model, k, X, training=False):
    """Exact per-channel mean and biased variance of BN layer k's input."""
    sub = keras.Model(model.inputs, model.get_layer(f"bn_{k}").input)
    s = None; ss = None; n = 0
    for i in range(0, len(X), BATCH):
        a = sub(X[i:i + BATCH], training=training).numpy().astype(np.float64)
        a = a.reshape(-1, a.shape[-1])
        s = a.sum(0) if s is None else s + a.sum(0)
        ss = (a ** 2).sum(0) if ss is None else ss + (a ** 2).sum(0)
        n += a.shape[0]
    mean = s / n
    var = ss / n - mean ** 2
    return mean, np.maximum(var, 0.0), n


def compare(stored_mean, stored_var, pop_mean, pop_var):
    sd = np.sqrt(pop_var)
    return {
        "mean_relative_L2": float(np.linalg.norm(stored_mean - pop_mean) / np.linalg.norm(pop_mean)),
        "median_standardized_mean_shift": float(np.median(np.abs(stored_mean - pop_mean) / sd)),
        "max_standardized_mean_shift": float(np.max(np.abs(stored_mean - pop_mean) / sd)),
        "variance_relative_L2": float(np.linalg.norm(stored_var - pop_var) / np.linalg.norm(pop_var)),
        "median_abs_variance_ratio_minus_1": float(np.median(np.abs(stored_var / pop_var - 1))),
        "median_variance_ratio_stored_over_population": float(np.median(stored_var / pop_var)),
    }


def main():
    for f in ("bn_stored_vs_population_stats.json", "recalibrated_predictions.npz"):
        if os.path.exists(os.path.join(OUT, f)):
            sys.exit(f"{f} exists; refusing to overwrite")
    S1 = np.load(os.path.join(RUN, "predictions.npz"))
    hist = json.load(open(os.path.join(RUN, "history_cnn_bilstm.json")))

    gen = MIMICDataGenerator(500, 240, 20, 0.236, random_seed=SEED)
    X, y, _ = gen.generate()
    pre = MIMICPreprocessor(random_seed=SEED)
    Xtr, Xval, Xte, ytr, yval, yte = pre.split(X, y)
    Xtr_n, Xval_n, Xte_n = pre.normalize(Xtr, Xval, Xte)
    Xtr_n = Xtr_n.astype("float32"); Xte_n = Xte_n.astype("float32")
    assert np.array_equal(yte, S1["yte"])

    model = build_loaded()
    p_det_check = model.predict(Xte_n, verbose=0).ravel()
    res = {"thresholds_predeclared": THRESHOLDS, "procedure": __doc__}
    res["load_check_p_det_bitwise_equal_stage1"] = bool(np.array_equal(p_det_check, S1["p_det"]))

    # ---- A2.1 ----
    bns = batchnorm_layers(model)
    steps_per_epoch = math.ceil(len(Xtr_n) / 32)
    best0 = int(np.argmin(hist["val_loss"]))
    n_updates = (best0 + 1) * steps_per_epoch
    w_all = model.get_weights()
    res["A2_1"] = {
        "bn_momentum": {l.name: float(l.momentum) for l in bns},
        "bn_epsilon": {l.name: float(l.epsilon) for l in bns},
        "history_epochs_run": hist["_epochs_run"],
        "earlystopping_best_epoch_0_indexed": hist["_best_epoch"],
        "argmin_val_loss_0_indexed": best0,
        "steps_per_epoch": steps_per_epoch,
        "bn_updates_up_to_restored_epoch": n_updates,
        "init_weight_remaining_0.99^n": 0.99 ** n_updates,
        "restore_mechanism": "keras EarlyStopping stores model.get_weights() and calls model.set_weights() (source, Keras 3.14.1)",
        "get_weights_includes_moving_stats": len(w_all) == len(model.trainable_weights) + len(model.non_trainable_weights)
                                              and len(model.non_trainable_weights) == 2 * len(bns),
        "n_weights_total_trainable_nontrainable": [len(w_all), len(model.trainable_weights), len(model.non_trainable_weights)],
        "stored_stats_differ_from_init": {l.name: bool(not (np.allclose(l.moving_mean.numpy(), 0) and np.allclose(l.moving_variance.numpy(), 1)))
                                          for l in bns},
    }

    # ---- A2.2 discrepancy (stored vs training-set population, upstream = stored) ----
    a22 = {}
    supp_model = build_loaded()   # throwaway copy for the supplementary estimate
    tf.random.set_seed(SEED)
    for k in (1, 2, 3):
        l = model.get_layer(f"bn_{k}")
        sm, sv = l.moving_mean.numpy().astype(np.float64), l.moving_variance.numpy().astype(np.float64)
        pm, pv, n = bn_input_stats(model, k, Xtr_n, training=False)
        tm, tv, _ = bn_input_stats(supp_model, k, Xtr_n, training=True)
        a22[f"bn_{k}"] = {
            "n_values_per_channel": n, "channels": int(len(pm)),
            "stored_vs_population": compare(sm, sv, pm, pv),
            "SUPPLEMENTARY_stored_vs_training_mode_estimate": compare(sm, sv, tm, tv),
            "summary": {"stored_mean_abs_median": float(np.median(np.abs(sm))), "population_mean_abs_median": float(np.median(np.abs(pm))),
                        "stored_var_median": float(np.median(sv)), "population_var_median": float(np.median(pv)),
                        "training_mode_var_median": float(np.median(tv))},
        }
        np.savez(os.path.join(OUT, f"bn_{k}_stored_population_trainingmode_stats.npz"),
                 stored_mean=sm, stored_var=sv, population_mean=pm, population_var=pv,
                 SUPPLEMENTARY_training_mode_mean=tm, SUPPLEMENTARY_training_mode_var=tv)
    res["A2_2"] = a22
    unconv = any(v["stored_vs_population"]["variance_relative_L2"] > 0.10 or
                 v["stored_vs_population"]["median_standardized_mean_shift"] > 0.10 for v in a22.values())
    res["A2_2_unconverged_by_predeclared_threshold"] = unconv
    res["run"] = os.path.relpath(RUN, REV4)
    if _ARGS.skip_recal:
        res["A2_3"] = "skipped (--skip-recal)"
        json.dump(res, open(os.path.join(OUT, "bn_stored_vs_population_stats.json"), "w"), indent=2)
        print(json.dumps({k: res[k] for k in ("run", "load_check_p_det_bitwise_equal_stage1", "A2_1",
                                             "A2_2_unconverged_by_predeclared_threshold")}, indent=1))
        for k, v in a22.items():
            print(k, "stored_vs_population", {a: round(b, 4) for a, b in v["stored_vs_population"].items()})
        return

    # ---- A2.3 diagnostic recalibration on a COPY ----
    rec = build_loaded()
    a23 = {}
    for k in (1, 2, 3):
        l = rec.get_layer(f"bn_{k}")
        pm, pv, n = bn_input_stats(rec, k, Xtr_n, training=False)   # upstream already recalibrated
        a23[f"bn_{k}"] = {"recalibrated_vs_stored": compare(l.moving_mean.numpy().astype(np.float64),
                                                             l.moving_variance.numpy().astype(np.float64), pm, pv)}
        l.moving_mean.assign(pm.astype(np.float32)); l.moving_variance.assign(pv.astype(np.float32))
    res["A2_3_recalibration_layer_changes"] = a23
    p_det = rec.predict(Xte_n, verbose=0).ravel()
    mcd = MonteCarloDropout(rec, n_iterations=100)
    keras.utils.set_random_seed(SEED)
    p_c, s_c, v_c, smp_c = mcd.predict_with_uncertainty(Xte_n, bn_mode="inference", seed=SEED, return_samples=True)
    keras.utils.set_random_seed(SEED)
    p_l, s_l, v_l, smp_l = mcd.predict_with_uncertainty(Xte_n, bn_mode="batch", seed=SEED, return_samples=True)
    res["A2_3_legacy_bitwise_equal_stage1"] = bool(np.array_equal(p_l, S1["p_mc_legacy"]) and np.array_equal(s_l, S1["std_legacy"]))
    np.savez(os.path.join(OUT, "recalibrated_predictions.npz"),
             yte=S1["yte"], onset_te=S1["onset_te"], idx_train=S1["idx_train"], idx_val=S1["idx_val"], idx_test=S1["idx_test"],
             p_det=p_det, p_mc_corrected=p_c, std_corrected=s_c, var_corrected=v_c, samples_corrected=smp_c,
             p_mc_legacy=p_l, std_legacy=s_l, var_legacy=v_l, samples_legacy=smp_l,
             p_lstm=S1["p_lstm"], sofa=S1["sofa"], qsofa=S1["qsofa"])
    json.dump(res, open(os.path.join(OUT, "bn_stored_vs_population_stats.json"), "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("load_check_p_det_bitwise_equal_stage1", "A2_1", "A2_2_unconverged_by_predeclared_threshold",
                                         "A2_3_legacy_bitwise_equal_stage1")}, indent=1))
    for k, v in a22.items():
        print(k, "stored_vs_population", {a: round(b, 4) for a, b in v["stored_vs_population"].items()})
        print(k, "SUPPL stored_vs_training_mode", {a: round(b, 4) for a, b in v["SUPPLEMENTARY_stored_vs_training_mode_estimate"].items()})


if __name__ == "__main__":
    main()
