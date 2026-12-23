"""
Stage 4 - CNN (trained from scratch) at 128x128

What this script does
  1. Configures the GPU (memory growth). Precision is float32 by default.
  2. Streams the BLOCK split from Stage 2 with tf.data (resize to 128x128, uint8 cache).
  3. Builds a small VGG-style CNN. MILD augmentation lives INSIDE the model as Keras
     preprocessing layers, so it runs on the GPU, is active only while training, and is
     automatically switched off for val/test/webcam.
  4. Trains, reloads the BEST checkpoint, evaluates val + test, and saves the model,
     plots, a results JSON, and a per-image test prediction CSV (for inspecting the
     G/H/J, B/E, Z/X confusions afterwards).
  5. --timing_check: instead of training, times 2 epochs in float32 and in mixed_float16
     on the same data and prints the comparison (epoch 2 = steady-state speed).

Usage (from the project root):
    python training/train_cnn.py --data_dir dataset --timing_check     # fp32 vs fp16 timing
    python training/train_cnn.py --data_dir dataset --epochs 1         # smoke test
    python training/train_cnn.py --data_dir dataset                    # full run (fp32)
    python training/train_cnn.py --data_dir dataset --mixed_precision --run_name cnn_fp16

Input contract for the webcam app: RGB, resized to 128x128 with
tf.image.resize(bilinear, antialias=True), scaled to float [0, 1]. No other scaling.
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
# GPU + precision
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
    """MemAvailable from /proc/meminfo (Linux/WSL). None if it cannot be read."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def choose_cache(requested, n_images, size):
    """
    Purpose : A 128x128 uint8 cache of ALL splits is ~4.3 GB (+0.5 GB shuffle buffer).
              If that does not fit comfortably in free RAM, fall back to a disk cache.
    """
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
    Purpose : Read split_block.csv; return (train_df, val_df, test_df, class_names).
    Note    : Train is shuffled once (fixed seed) because the CSV is grouped by class and
              the tf.data shuffle buffer is smaller than the dataset. Val/test keep CSV
              order so predictions line up with the rows.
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
    Pipeline: files -> uint8 128x128 -> (cache) -> shuffle (train only) -> float [0,1] -> batch.
    No augmentation here: it is part of the model (see build_augmentation).
    If a disk cache is ever interrupted, delete ~/.cache/asl_tfdata/<name>_<size>* and rerun.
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
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def build_augmentation(shift, rot_deg, zoom, brightness, contrast):
    """
    Mild, training-only augmentation (input is float [0, 1]).
    shift       : max translation as a fraction of width/height (0.04 = 4 %)
    rot_deg     : max rotation in degrees (Keras expects a fraction of 360)
    zoom        : max zoom in/out fraction
    No flips: mirroring a hand changes which sign it looks like.
    """
    return keras.Sequential([
        layers.RandomTranslation(shift, shift, fill_mode="nearest", seed=SEED),
        layers.RandomRotation(rot_deg / 360.0, fill_mode="nearest", seed=SEED),
        layers.RandomZoom(zoom, fill_mode="nearest", seed=SEED),
        layers.RandomBrightness(brightness, value_range=(0.0, 1.0), seed=SEED),
        layers.RandomContrast(contrast, seed=SEED),
    ], name="augment")


def build_cnn(size, num_classes, filters, dense_units, dropout, aug_cfg):
    """
    Purpose : [augment] -> conv blocks -> GlobalAveragePooling -> Dense -> softmax.
    Blocks  : Conv3x3-BN-ReLU (x1 in the first block to save memory at full resolution,
              x2 afterwards) then MaxPool. 128 -> 64 -> 32 -> 16 -> 8 with 4 blocks.
    Note    : Output layer is float32 so softmax/loss are never computed in fp16.
    """
    inputs = keras.Input((size, size, 3))
    x = build_augmentation(**aug_cfg)(inputs) if aug_cfg else inputs
    for b, f in enumerate(filters):
        for _ in range(1 if b == 0 else 2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="cnn")


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# --------------------------------------------------------------------------
# Timing check (float32 vs mixed_float16)
# --------------------------------------------------------------------------
class EpochTimer(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.times = []

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        self.times.append(round(time.time() - self._t0, 1))


def timing_check(train_ds, args, num_classes, aug_cfg):
    """
    Purpose : 2 epochs per precision on the SAME dataset object.
    Reading  : float32 epoch 1 includes JPEG decoding / cache filling, so compare EPOCH 2
               of float32 with EPOCH 2 of mixed_float16 (both read from the cache).
    """
    out = {}
    for policy in ("float32", "mixed_float16"):
        keras.backend.clear_session()
        keras.mixed_precision.set_global_policy(policy)
        model = compile_model(build_cnn(args.size, num_classes, [int(f) for f in args.filters.split(",")],
                                        args.dense, args.dropout, aug_cfg), args.lr)
        timer = EpochTimer()
        try:
            tf.config.experimental.reset_memory_stats("GPU:0")
        except Exception:
            pass
        print(f"\n--- timing: {policy} ---")
        model.fit(train_ds, epochs=2, callbacks=[timer], verbose=2)
        try:
            peak_gb = round(tf.config.experimental.get_memory_info("GPU:0")["peak"] / 1024 ** 3, 2)
        except Exception:
            peak_gb = None
        out[policy] = {"epoch_seconds": timer.times, "steady_epoch_seconds": timer.times[-1],
                       "peak_gpu_memory_gb": peak_gb}
    speedup = out["float32"]["steady_epoch_seconds"] / out["mixed_float16"]["steady_epoch_seconds"]
    out["fp16_speedup_vs_fp32"] = round(speedup, 2)
    out["note"] = ("Use --mixed_precision only if the speedup is clearly > 1.3x; then confirm that "
                   "test accuracy matches the fp32 run.")
    with open(REPORTS_DIR / "cnn_timing_check.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n===== TIMING CHECK (Quadro T1000) =====")
    print(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------
# Reports and plots
# --------------------------------------------------------------------------
def plot_history(hist, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        ax.plot(hist[key], label="train (augmented)")
        ax.plot(hist[f"val_{key}"], label="val")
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
    plt.title("CNN - normalised confusion matrix (test, block split)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def top_confusions(cm, classes, k=10):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(off, axis=None)[::-1][:k]
    return [{"true": classes[i], "pred": classes[j], "count": int(off[i, j])}
            for i, j in (np.unravel_index(f, off.shape) for f in flat) if off[i, j] > 0]


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    ap.add_argument("--run_name", default="cnn_baseline")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=64, help="use 32 if you hit a GPU out-of-memory error")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--filters", default="32,64,128,256", help="channels per conv block")
    ap.add_argument("--dense", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--patience", type=int, default=10, help="early stopping patience (val accuracy)")
    # mild augmentation (on by default for the CNN)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--shift", type=float, default=0.04, help="max translation (fraction of size)")
    ap.add_argument("--rotation_deg", type=float, default=7.0)
    ap.add_argument("--zoom", type=float, default=0.08)
    ap.add_argument("--brightness", type=float, default=0.15)
    ap.add_argument("--contrast", type=float, default=0.2)
    # system
    ap.add_argument("--mixed_precision", action="store_true", help="fp16 (default is float32)")
    ap.add_argument("--timing_check", action="store_true", help="time 2 epochs fp32 vs fp16, then exit")
    ap.add_argument("--cache", choices=["memory", "disk", "none"], default="memory")
    ap.add_argument("--cache_dir", default=str(Path.home() / ".cache" / "asl_tfdata"))
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)
    setup_gpu(args.mixed_precision and not args.timing_check, args.allow_cpu)

    train_dir = find_train_dir(Path(args.data_dir))
    train_df, val_df, test_df, classes = load_split_tables(train_dir)
    cache_mode = choose_cache(args.cache, len(train_df) + len(val_df) + len(test_df), args.size)
    common = dict(size=args.size, batch_size=args.batch_size, cache_mode=cache_mode, cache_dir=Path(args.cache_dir))
    train_ds = make_dataset(train_df, training=True, name="train", **common)

    aug_cfg = None if args.no_augment else dict(shift=args.shift, rot_deg=args.rotation_deg, zoom=args.zoom,
                                                 brightness=args.brightness, contrast=args.contrast)
    filters = [int(f) for f in args.filters.split(",")]

    if args.timing_check:
        timing_check(train_ds, args, len(classes), aug_cfg)
        return

    val_ds = make_dataset(val_df, training=False, name="val", **common)
    test_ds = make_dataset(test_df, training=False, name="test", **common)

    model = compile_model(build_cnn(args.size, len(classes), filters, args.dense, args.dropout, aug_cfg), args.lr)
    model.summary()

    best_path = MODELS_DIR / f"{args.run_name}_best.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=args.patience,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        keras.callbacks.CSVLogger(REPORTS_DIR / f"{args.run_name}_history.csv"),
    ]

    t0 = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    train_seconds = time.time() - t0
    hist = history.history
    best_epoch = int(np.argmax(hist["val_accuracy"])) + 1

    model.save(MODELS_DIR / f"{args.run_name}_final.keras")
    model = keras.models.load_model(best_path)          # evaluate the BEST epoch, not the last one

    # ---- evaluation ----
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

    # per-image predictions -> used later to look at the G/H/J, B/E, Z/X confusions
    pred_df = pd.DataFrame({
        "rel_path": test_df["rel_path"], "label": test_df["label"],
        "pred": [classes[i] for i in y_pred], "confidence": probs.max(axis=1).round(4),
        "correct": y_pred == y_true, "frame_no": test_df["frame_no"],
    })
    pred_df.to_csv(REPORTS_DIR / f"{args.run_name}_test_predictions.csv", index=False)

    plot_history(hist, PLOTS_DIR / f"{args.run_name}_history.png")
    plot_confusion(cm_norm, classes, PLOTS_DIR / f"{args.run_name}_confusion.png")

    results = {
        "run_name": args.run_name,
        "args": vars(args),
        "input": {"size": [args.size, args.size], "channels": 3, "scaling": "pixel / 255.0 -> [0, 1]",
                  "resize": "tf.image.resize bilinear, antialias=True, from the 200x200 RGB JPEG",
                  "augmentation": aug_cfg or "none (augmentation layers are inside the model, inactive at inference)"},
        "precision": keras.mixed_precision.global_policy().name,
        "params": int(model.count_params()),
        "epochs_run": len(hist["loss"]),
        "best_epoch": best_epoch,
        "train_accuracy_at_best_epoch_augmented": round(float(hist["accuracy"][best_epoch - 1]), 4),
        "train_seconds": round(train_seconds, 1),
        "val": val_metrics,
        "test": test_metrics,
        "test_macro_f1": round(rep["macro avg"]["f1-score"], 4),
        "per_class_f1": {c: round(rep[c]["f1-score"], 4) for c in classes},
        "worst_5_classes_f1": sorted(((c, round(rep[c]["f1-score"], 4)) for c in classes), key=lambda t: t[1])[:5],
        "top_confusions": top_confusions(cm, classes),
    }
    ann_path = REPORTS_DIR / "ann_fp32_results.json"
    if ann_path.exists():
        ann = json.loads(ann_path.read_text())
        results["vs_ann_fp32"] = {
            "ann_test_accuracy": round(ann["test"]["accuracy"], 4),
            "cnn_test_accuracy": round(test_metrics["accuracy"], 4),
            "delta_points": round((test_metrics["accuracy"] - ann["test"]["accuracy"]) * 100, 2),
        }
    with open(REPORTS_DIR / f"{args.run_name}_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    print(f"\n===== {args.run_name} ({results['precision']}) =====")
    print(f"best epoch {best_epoch} | val acc {val_metrics['accuracy']:.4f} | "
          f"TEST acc {test_metrics['accuracy']:.4f} | macro-F1 {results['test_macro_f1']}")
    if "vs_ann_fp32" in results:
        print("vs ANN fp32:", results["vs_ann_fp32"])
    print("worst classes (F1):", results["worst_5_classes_f1"])
    print("top confusions:", results["top_confusions"][:5])
    print(f"Saved model to {MODELS_DIR}, reports to {REPORTS_DIR}, plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
