"""
Stage 3 - ANN (fully connected) baseline

What this script does
  1. Configures the GPU (memory growth) and mixed precision (fp16).
  2. Reads the BLOCK split CSV from Stage 2 and builds streaming tf.data pipelines
     (files are read from disk, decoded, resized to 64x64, kept as small uint8 tensors).
  3. Builds and trains a fully connected network (Flatten -> Dense blocks -> softmax).
  4. Evaluates the BEST epoch on val and test, saves the model, history plot,
     confusion matrix, per-class report and a JSON with all numbers.

Usage (from the project root):
    python training/train_ann.py --data_dir dataset
    python training/train_ann.py --data_dir dataset --epochs 1      # quick smoke test
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")         # hide TF info spam
sys.path.append(str(Path(__file__).resolve().parent.parent))   # makes 'utils' importable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from utils.helpers import PLOTS_DIR, REPORTS_DIR, SEED, SPLITS_DIR, ensure_dirs, find_train_dir

MODELS_DIR = REPORTS_DIR.parent / "models"
AUTOTUNE = tf.data.AUTOTUNE


# --------------------------------------------------------------------------
# GPU + precision
# --------------------------------------------------------------------------
def setup_gpu(use_mixed_precision, allow_cpu):
    """
    Purpose : Make TensorFlow use the GPU politely and (optionally) enable fp16.
    Why     : Memory growth stops TF from grabbing all 4 GB at start-up.
              Mixed precision = fp16 compute with fp32 weights; the final softmax
              layer is forced to float32 in build_ann() for numerical safety.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not allow_cpu:
        raise SystemExit("No GPU visible to TensorFlow. Fix the install first "
                         "(or pass --allow_cpu to train on CPU).")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    if use_mixed_precision and gpus:
        keras.mixed_precision.set_global_policy("mixed_float16")
    print(f"GPUs: {[g.name for g in gpus] or 'none'} | "
          f"policy: {keras.mixed_precision.global_policy().name} | TF {tf.__version__}")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_split_tables(train_dir):
    """
    Purpose : Read split_block.csv and return (train_df, val_df, test_df, class_names).
    Note    : The train table is shuffled ONCE here with a fixed seed, because the CSV
              is grouped by class and tf.data's shuffle buffer is smaller than the
              dataset. Val/test keep their CSV order (needed to match predictions).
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
    """Read + decode + resize one file. Returns uint8 [size, size, 3] (small, cacheable)."""
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.image.resize(img, [size, size], method="bilinear", antialias=True)
    return tf.cast(tf.round(img), tf.uint8)


def augment(x):
    """Light augmentation for float images in [0,1]. No flips (they would change the sign)."""
    size = x.shape[0]
    x = tf.image.random_brightness(x, 0.15)
    x = tf.image.random_contrast(x, 0.8, 1.2)
    pad = size // 8
    x = tf.image.resize_with_crop_or_pad(x, size + 2 * pad, size + 2 * pad)
    x = tf.image.random_crop(x, [size, size, 3])
    return tf.clip_by_value(x, 0.0, 1.0)


def make_dataset(df, size, batch_size, training, use_augment, cache_mode, cache_dir, name):
    """
    Purpose : Streaming pipeline: files -> uint8 64x64 -> (cache) -> shuffle -> scale -> batch.
    Cache   : 'memory' keeps the resized uint8 images in RAM (~0.75 GB for train at 64x64),
              so only epoch 1 touches the disk. 'disk' stores them in a cache file,
              'none' decodes the JPEGs again every epoch.
    Order   : val/test are NOT shuffled and map() is deterministic, so predictions line
              up with df row by row.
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

    def finalize(x, y):
        x = tf.cast(x, tf.float32) / 255.0                 # scaling rule for the ANN: [0, 1]
        if training and use_augment:
            x = augment(x)
        return x, y

    ds = ds.map(finalize, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def build_ann(size, num_classes, units, dropout, l2):
    """
    Purpose : Flatten -> [Dense -> BatchNorm -> ReLU -> Dropout] x N -> softmax.
    Note    : The output layer uses dtype='float32' so softmax/loss are not computed in fp16.
    """
    reg = regularizers.l2(l2) if l2 > 0 else None
    inputs = keras.Input((size, size, 3))
    x = layers.Flatten()(inputs)
    for u in units:
        x = layers.Dense(u, use_bias=False, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="ann")


# --------------------------------------------------------------------------
# Reports and plots
# --------------------------------------------------------------------------
def plot_history(hist, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        ax.plot(hist[key], label="train")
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
    plt.title("ANN - normalised confusion matrix (test, block split)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def top_confusions(cm, classes, k=10):
    """Largest off-diagonal cells of the raw confusion matrix."""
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
    ap.add_argument("--run_name", default="ann_baseline")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--units", default="1024,512,256", help="comma separated hidden sizes")
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--l2", type=float, default=1e-5)
    ap.add_argument("--patience", type=int, default=10, help="early stopping patience (val accuracy)")
    ap.add_argument("--augment", action="store_true", help="light augmentation on the train split only")
    ap.add_argument("--cache", choices=["memory", "disk", "none"], default="memory")
    ap.add_argument("--cache_dir", default=str(Path.home() / ".cache" / "asl_tfdata"))
    ap.add_argument("--no_mixed_precision", action="store_true")
    ap.add_argument("--allow_cpu", action="store_true")
    args = ap.parse_args()

    ensure_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)
    setup_gpu(not args.no_mixed_precision, args.allow_cpu)

    train_dir = find_train_dir(Path(args.data_dir))
    train_df, val_df, test_df, classes = load_split_tables(train_dir)
    cache_dir = Path(args.cache_dir)
    common = dict(size=args.size, batch_size=args.batch_size, cache_mode=args.cache, cache_dir=cache_dir)
    train_ds = make_dataset(train_df, training=True, use_augment=args.augment, name="train", **common)
    val_ds = make_dataset(val_df, training=False, use_augment=False, name="val", **common)
    test_ds = make_dataset(test_df, training=False, use_augment=False, name="test", **common)

    units = [int(u) for u in args.units.split(",")]
    model = build_ann(args.size, len(classes), units, args.dropout, args.l2)
    model.compile(optimizer=keras.optimizers.Adam(args.lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    best_path = MODELS_DIR / f"{args.run_name}_best.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=args.patience,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        keras.callbacks.CSVLogger(REPORTS_DIR / f"{args.run_name}_history.csv"),
    ]

    t0 = time.time()
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    train_seconds = time.time() - t0
    hist = history.history
    best_epoch = int(np.argmax(hist["val_accuracy"])) + 1

    # ---- final evaluation (weights of the best epoch were restored) ----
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

    plot_history(hist, PLOTS_DIR / f"{args.run_name}_history.png")
    plot_confusion(cm_norm, classes, PLOTS_DIR / f"{args.run_name}_confusion.png")

    results = {
        "run_name": args.run_name,
        "args": vars(args),
        "input": {"size": [args.size, args.size], "channels": 3, "scaling": "pixel / 255.0 -> [0, 1]",
                  "resize": "tf.image.resize bilinear, antialias=True, from the 200x200 RGB JPEG"},
        "params": int(model.count_params()),
        "epochs_run": len(hist["loss"]),
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 1),
        "val": val_metrics,
        "test": test_metrics,
        "test_macro_f1": round(rep["macro avg"]["f1-score"], 4),
        "per_class_f1": {c: round(rep[c]["f1-score"], 4) for c in classes},
        "worst_5_classes_f1": sorted(((c, round(rep[c]["f1-score"], 4)) for c in classes), key=lambda t: t[1])[:5],
        "top_confusions": top_confusions(cm, classes),
        "mixed_precision": keras.mixed_precision.global_policy().name,
    }
    with open(REPORTS_DIR / f"{args.run_name}_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    model.save(MODELS_DIR / f"{args.run_name}_final.keras")

    print(f"\n===== {args.run_name} =====")
    print(f"best epoch {best_epoch} | val acc {val_metrics['accuracy']:.4f} | "
          f"TEST acc {test_metrics['accuracy']:.4f} | macro-F1 {results['test_macro_f1']}")
    print("worst classes (F1):", results["worst_5_classes_f1"])
    print("top confusions:", results["top_confusions"][:5])
    print(f"Saved model to {MODELS_DIR}, report to {REPORTS_DIR}, plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
