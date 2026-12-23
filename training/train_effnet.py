"""
Stage 5 - EfficientNetB0 transfer learning at 160x160 (float32 by default)

INPUT RULE: raw pixel values in [0, 255] (float32). Do NOT divide by 255.
            keras.applications.EfficientNetB0 already contains its own Rescaling +
            Normalization layers, so scaling outside the model would normalise twice.

Training recipe (two phases)
  Phase 1 (head only)  : ImageNet backbone frozen, train GAP -> Dropout -> Dense(29).
  Phase 2 (fine-tune)  : unfreeze the top N backbone layers (BatchNorm layers stay frozen,
                         and the backbone is always called with training=False so BN uses its
                         ImageNet statistics), continue with a 10x lower learning rate.
Augmentation (same mild settings as the CNN) is inside the model, active only in training.

What this script does
  1. GPU setup, block split from Stage 2, streaming tf.data pipeline (uint8 cache).
  2. Trains phase 1 then phase 2, reloads the BEST checkpoint, evaluates val + test.
  3. Saves model, history/confusion plots, results JSON and the per-image test predictions
     CSV (same columns as train_cnn.py, so both models can be analysed together later).
  4. --timing_check: times 2 epochs of each phase, prints a worst-case total, and exits.

Usage (from the project root):
    python training/train_effnet.py --data_dir dataset --timing_check
    python training/train_effnet.py --data_dir dataset --head_epochs 1 --epochs 1 --run_name eff_smoke
    python training/train_effnet.py --data_dir dataset

Webcam input contract: RGB, 160x160 via tf.image.resize(bilinear, antialias=True),
float32 in [0, 255]. No division by 255.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")
sys.path.append(str(Path(__file__).resolve().parent.parent))   # makes 'utils' importable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

from utils.helpers import PLOTS_DIR, REPORTS_DIR, SEED, SPLITS_DIR, ensure_dirs, find_train_dir

MODELS_DIR = REPORTS_DIR.parent / "models"
AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------------------------------
# GPU + precision + cache
# --------------------------------------------------------------------------
def setup_gpu(use_mixed_precision, allow_cpu):
    """Memory growth (no 4 GB grab at start-up) and the global precision policy."""
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not allow_cpu:
        raise SystemExit("No GPU visible to TensorFlow. Fix the install first "
                         "(or pass --allow_cpu to train on CPU).")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    keras.mixed_precision.set_global_policy("mixed_float16" if (use_mixed_precision and gpus) else "float32")
    print(f"GPUs: {[g.name for g in gpus] or 'none'} | "
          f"policy: {keras.mixed_precision.global_policy().name} | TF {tf.__version__}")


def available_ram_gb():
    """MemAvailable from /proc/meminfo (Linux/WSL). None if unreadable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def choose_cache(requested, n_images, size):
    """160x160 uint8 for all splits is ~6.7 GB (+0.8 GB shuffle buffer): fall back to disk if RAM is short."""
    if requested != "memory":
        return requested
    need = (n_images + 10_000) * size * size * 3 / 1024 ** 3
    avail = available_ram_gb()
    print(f"RAM cache needs ~{need:.1f} GB; available: "
          f"{'unknown' if avail is None else f'{avail:.1f} GB'}")
    if avail is not None and need > 0.7 * avail:
        print("-> not enough free RAM, switching to --cache disk")
        return "disk"
    return "memory"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_split_tables(train_dir):
    """
    Read split_block.csv; return (train_df, val_df, test_df, class_names).
    Train is shuffled once (fixed seed) because the CSV is grouped by class; val/test keep
    CSV order so predictions line up with the rows.
    """
    df = pd.read_csv(SPLITS_DIR / "split_block.csv")
    classes = json.loads((SPLITS_DIR / "label_map.json").read_text())["classes"]
    tables = {}
    for name in ("train", "val", "test"):
        sub = df[df["split"] == name]
        if name == "train":
            sub = sub.sample(frac=1.0, random_state=SEED)
        sub = sub.reset_index(drop=True)
        sub["path"] = [str(train_dir / p) for p in sub["rel_path"]]
        tables[name] = sub
    missing = [p for p in tables["train"]["path"][:200] if not Path(p).exists()]
    if missing:
        raise SystemExit(f"Image files not found, e.g. {missing[0]}\n"
                         f"Check --data_dir and that rel_path is relative to the training folder.")
    print({k: len(v) for k, v in tables.items()}, f"| classes: {len(classes)}")
    return tables["train"], tables["val"], tables["test"], classes


def load_image(path, size):
    """Read + decode + resize one file. Returns uint8 [size, size, 3]."""
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, [size, size], method="bilinear", antialias=True)
    return tf.cast(tf.round(img), tf.uint8)


def make_dataset(df, size, batch_size, training, cache_mode, cache_dir, name):
    """
    files -> uint8 -> (cache) -> shuffle (train only) -> float32 in [0, 255] -> batch.
    NOTE: there is deliberately NO "/ 255.0" here (EfficientNetB0 rescales internally).
    """
    ds = tf.data.Dataset.from_tensor_slices((df["path"].to_numpy(), df["label_id"].to_numpy(np.int32)))
    ds = ds.map(lambda p, y: (load_image(p, size), y), num_parallel_calls=AUTOTUNE)
    if cache_mode == "memory":
        ds = ds.cache()
    elif cache_mode == "disk":
        cache_dir.mkdir(parents=True, exist_ok=True)
        ds = ds.cache(str(cache_dir / f"{name}_{size}"))
    if training:
        ds = ds.shuffle(10_000, seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)   # [0, 255]
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def check_input_range(df, size):
    """Guard against accidental /255: one image must have pixel values well above 1."""
    x = tf.cast(load_image(df["path"][0], size), tf.float32).numpy()
    print(f"input sanity check: min={x.min():.0f} max={x.max():.0f} (must be on the 0-255 scale)")
    assert x.max() > 2.0, "pixel values look scaled to [0, 1]; EfficientNetB0 needs raw [0, 255]"


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def build_augmentation(shift, rot_deg, zoom, brightness, contrast):
    """Mild training-only augmentation for float images in [0, 255]. No flips."""
    return keras.Sequential([
        layers.RandomTranslation(shift, shift, fill_mode="nearest", seed=SEED),
        layers.RandomRotation(rot_deg / 360.0, fill_mode="nearest", seed=SEED),
        layers.RandomZoom(zoom, fill_mode="nearest", seed=SEED),
        layers.RandomBrightness(brightness, value_range=(0.0, 255.0), seed=SEED),
        layers.RandomContrast(contrast, seed=SEED),
    ], name="augment")


def build_effnet(size, num_classes, weights, dropout, aug_cfg):
    """
    [augment] -> EfficientNetB0 backbone (frozen at first) -> GAP -> Dropout -> Dense softmax.
    The backbone is called with training=False so its BatchNorm layers always run in inference
    mode, also during fine-tuning. The output layer is float32 (safe under mixed precision).
    """
    inputs = keras.Input((size, size, 3))
    x = build_augmentation(**aug_cfg)(inputs) if aug_cfg else inputs
    base = keras.applications.EfficientNetB0(include_top=False,
                                             weights=None if weights == "none" else "imagenet",
                                             input_shape=(size, size, 3))
    base.trainable = False
    pre = [l.name for l in base.layers if isinstance(l, (layers.Rescaling, layers.Normalization))]
    print(f"backbone built-in preprocessing layers: {pre or 'NOT FOUND - check your Keras version!'}")
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="efficientnetb0_asl"), base


def set_finetune(base, n_unfreeze):
    """Unfreeze the top n_unfreeze backbone layers (-1 = all), always keeping BatchNorm frozen."""
    base.trainable = True
    if n_unfreeze > 0:
        for l in base.layers[:-n_unfreeze]:
            l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def n_trainable(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))


# --------------------------------------------------------------------------
# Timing check
# --------------------------------------------------------------------------
class EpochTimer(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(round(time.time() - self._t0, 1))


def timing_check(model, base, train_ds, args):
    """
    2 epochs per phase on the SAME dataset object (the cache is filled during the first epoch
    of the head phase, so use the EPOCH-2 numbers). Precision follows --mixed_precision.
    """
    out = {"precision": keras.mixed_precision.global_policy().name, "batch_size": args.batch_size}
    for name, n_unfreeze, lr in (("head_only", 0, args.lr_head), ("fine_tune", args.unfreeze_layers, args.lr_finetune)):
        if n_unfreeze == 0:
            base.trainable = False
        else:
            set_finetune(base, n_unfreeze)
        compile_model(model, lr)
        timer = EpochTimer()
        try:
            tf.config.experimental.reset_memory_stats("GPU:0")
        except Exception:
            pass
        print(f"\n--- timing: {name} (trainable params: {n_trainable(model):,}) ---")
        model.fit(train_ds, epochs=2, callbacks=[timer], verbose=2)
        try:
            peak_gb = round(tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1024 ** 3, 2)
        except Exception:
            peak_gb = None
        out[name] = {"epoch_seconds": timer.times, "steady_epoch_seconds": timer.times[-1],
                     "peak_gpu_memory_gb": peak_gb, "trainable_params": n_trainable(model)}
    worst = (args.head_epochs * out["head_only"]["steady_epoch_seconds"]
             + args.epochs * out["fine_tune"]["steady_epoch_seconds"])
    out["worst_case_total_hours"] = round(worst / 3600, 1)
    out["note"] = (f"Worst case = {args.head_epochs} head epochs + {args.epochs} fine-tune epochs; "
                   f"early stopping (patience {args.patience}) usually ends sooner.")
    with open(REPORTS_DIR / "effnet_timing_check.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n===== TIMING CHECK (EfficientNetB0, Quadro T1000) =====")
    print(json.dumps(out, indent=2))


# --------------------------------------------------------------------------
# Reports and plots
# --------------------------------------------------------------------------
def plot_history(hist, head_epochs, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        ax.plot(hist[key], label="train (augmented)")
        ax.plot(hist[f"val_{key}"], label="val")
        ax.axvline(head_epochs - 0.5, color="gray", linestyle="--", label="start fine-tuning")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_confusion(cm_norm, classes, out_path):
    plt.figure(figsize=(11, 9))
    plt.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(label="fraction of true class")
    plt.xticks(range(len(classes)), classes, rotation=90)
    plt.yticks(range(len(classes)), classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("EfficientNetB0 - normalised confusion matrix (test, block split)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def top_confusions(cm, classes, k=10):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:k]
    return [{"true": classes[i], "pred": classes[j], "count": int(off[i, j])}
            for i, j in (np.unravel_index(f, off.shape) for f in flat) if off[i, j] > 0]


def merge_histories(h1, h2):
    return {k: list(h1[k]) + list(h2.get(k, [])) for k in h1}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    ap.add_argument("--run_name", default="effnetb0_baseline")
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--batch_size", type=int, default=32, help="use 16 if you hit a GPU out-of-memory error")
    ap.add_argument("--head_epochs", type=int, default=4, help="phase 1: frozen backbone")
    ap.add_argument("--epochs", type=int, default=25, help="phase 2: fine-tuning (max)")
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--lr_finetune", type=float, default=1e-4)
    ap.add_argument("--unfreeze_layers", type=int, default=80,
                    help="top N backbone layers to fine-tune (-1 = all; BatchNorm always stays frozen)")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=6, help="early stopping patience (val accuracy), phase 2")
    ap.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    # mild augmentation (same values as the CNN)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--shift", type=float, default=0.04)
    ap.add_argument("--rotation_deg", type=float, default=7.0)
    ap.add_argument("--zoom", type=float, default=0.08)
    ap.add_argument("--brightness", type=float, default=0.15)
    ap.add_argument("--contrast", type=float, default=0.2)
    # system
    ap.add_argument("--mixed_precision", action="store_true", help="fp16 (default is float32)")
    ap.add_argument("--timing_check", action="store_true", help="time 2 epochs per phase, then exit")
    ap.add_argument("--cache", choices=["memory", "disk", "none"], default="memory")
    ap.add_argument("--cache_dir", default=str(Path.home() / ".cache" / "asl_tfdata"))
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()
    if args.unfreeze_layers == 0:
        raise SystemExit("--unfreeze_layers must be > 0, or -1 for all layers")

    ensure_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)
    setup_gpu(args.mixed_precision, args.allow_cpu)

    train_dir = find_train_dir(Path(args.data_dir))
    train_df, val_df, test_df, classes = load_split_tables(train_dir)
    check_input_range(train_df, args.size)
    cache_mode = choose_cache(args.cache, len(train_df) + len(val_df) + len(test_df), args.size)
    common = dict(size=args.size, batch_size=args.batch_size, cache_mode=cache_mode, cache_dir=Path(args.cache_dir))
    train_ds = make_dataset(train_df, training=True, name="train", **common)

    aug_cfg = None if args.no_augment else dict(shift=args.shift, rot_deg=args.rotation_deg, zoom=args.zoom,
                                                 brightness=args.brightness, contrast=args.contrast)
    model, base = build_effnet(args.size, len(classes), args.weights, args.dropout, aug_cfg)

    if args.timing_check:
        timing_check(model, base, train_ds, args)
        return

    val_ds = make_dataset(val_df, training=False, name="val", **common)
    test_ds = make_dataset(test_df, training=False, name="test", **common)
    best_path = MODELS_DIR / f"{args.run_name}_best.keras"
    csv_path = REPORTS_DIR / f"{args.run_name}_history.csv"
    n_total = int(model.count_params())

    # ---------------- Phase 1: head only ----------------
    base.trainable = False
    compile_model(model, args.lr_head)
    trainable_head = n_trainable(model)
    print(f"\n=== PHASE 1: head only ({trainable_head:,} trainable of {n_total:,} params) ===")
    t0 = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, callbacks=[
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max", save_best_only=True),
        keras.callbacks.CSVLogger(csv_path),
    ]).history
    phase1_best = max(h1["val_accuracy"])

    # ---------------- Phase 2: fine-tune top layers ----------------
    set_finetune(base, args.unfreeze_layers)
    compile_model(model, args.lr_finetune)
    trainable_ft = n_trainable(model)
    print(f"\n=== PHASE 2: fine-tune top {args.unfreeze_layers} layers "
          f"({trainable_ft:,} trainable of {n_total:,} params) ===")
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs + args.epochs,
                   initial_epoch=args.head_epochs, callbacks=[
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max", save_best_only=True,
                                        initial_value_threshold=phase1_best),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=args.patience),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        keras.callbacks.CSVLogger(csv_path, append=True),
    ]).history
    train_seconds = time.time() - t0
    hist = merge_histories(h1, h2)
    best_epoch = int(np.argmax(hist["val_accuracy"])) + 1

    model.save(MODELS_DIR / f"{args.run_name}_final.keras")
    model = keras.models.load_model(best_path)          # evaluate the BEST epoch, not the last one

    # ---------------- evaluation ----------------
    val_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)
    test_metrics = model.evaluate(test_ds, return_dict=True, verbose=0)
    probs = model.predict(test_ds, verbose=0)
    y_pred = probs.argmax(axis=1)
    y_true = test_df["label_id"].to_numpy()
    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    rep = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                output_dict=True, zero_division=0)

    pred_df = pd.DataFrame({
        "rel_path": test_df["rel_path"], "label": test_df["label"],
        "pred": [classes[i] for i in y_pred], "confidence": probs.max(axis=1).round(4),
        "correct": y_pred == y_true, "frame_no": test_df["frame_no"],
    })
    pred_df.to_csv(REPORTS_DIR / f"{args.run_name}_test_predictions.csv", index=False)

    plot_history(hist, args.head_epochs, PLOTS_DIR / f"{args.run_name}_history.png")
    plot_confusion(cm_norm, classes, PLOTS_DIR / f"{args.run_name}_confusion.png")

    results = {
        "run_name": args.run_name,
        "args": vars(args),
        "input": {"size": [args.size, args.size], "channels": 3,
                  "scaling": "NONE: raw float32 pixels in [0, 255] (EfficientNetB0 rescales internally)",
                  "resize": "tf.image.resize bilinear, antialias=True, from the 200x200 RGB JPEG",
                  "augmentation": aug_cfg or "none"},
        "precision": keras.mixed_precision.global_policy().name,
        "params_total": n_total,
        "trainable_params": {"phase1_head": trainable_head, "phase2_finetune": trainable_ft},
        "epochs_run": len(hist["loss"]),
        "best_epoch": best_epoch,
        "best_epoch_phase": "head" if best_epoch <= args.head_epochs else "fine-tune",
        "train_accuracy_at_best_epoch_augmented": round(float(hist["accuracy"][best_epoch - 1]), 4),
        "train_seconds": round(train_seconds, 1),
        "val": val_metrics,
        "test": test_metrics,
        "test_macro_f1": round(rep["macro avg"]["f1-score"], 4),
        "per_class_f1": {c: round(rep[c]["f1-score"], 4) for c in classes},
        "worst_5_classes_f1": sorted(((c, round(rep[c]["f1-score"], 4)) for c in classes), key=lambda t: t[1])[:5],
        "top_confusions": top_confusions(cm, classes),
    }
    comparison = {}
    for key, fname in (("ann_fp32", "ann_fp32_results.json"), ("cnn_baseline", "cnn_baseline_results.json")):
        p = REPORTS_DIR / fname
        if p.exists():
            other = json.loads(p.read_text())["test"]["accuracy"]
            comparison[key] = {"test_accuracy": round(other, 4),
                               "delta_points": round((test_metrics["accuracy"] - other) * 100, 2)}
    results["comparison_test_accuracy"] = comparison
    with open(REPORTS_DIR / f"{args.run_name}_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    print(f"\n===== {args.run_name} ({results['precision']}) =====")
    print(f"best epoch {best_epoch} ({results['best_epoch_phase']}) | val acc {val_metrics['accuracy']:.4f} | "
          f"TEST acc {test_metrics['accuracy']:.4f} | macro-F1 {results['test_macro_f1']}")
    print("vs other models (test accuracy, delta in points):", comparison)
    print("worst classes (F1):", results["worst_5_classes_f1"])
    print("top confusions:", results["top_confusions"][:5])
    print(f"Saved model to {MODELS_DIR}, reports to {REPORTS_DIR}, plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
