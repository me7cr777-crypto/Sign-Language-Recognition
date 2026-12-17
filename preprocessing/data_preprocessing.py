"""
Stage 2 - Data Preprocessing (splitting part)

What this script does
  1. Builds (or loads) the image index (path, label, frame number, fingerprint).
  2. Creates the label mapping (class name <-> integer id).
  3. Creates the BLOCK-BASED stratified split  (used by ALL final models).
  4. Creates a RANDOM stratified split         (only for the leakage comparison).
  5. Verifies both splits.
  6. Measures leakage: how close is each test image to its nearest training image?
  7. Saves split CSVs, label map, preprocessing config, report and plots.

Usage: python preprocessing/data_preprocessing.py --data_dir dataset
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))   # makes 'utils' importable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from utils.helpers import (BLOCK_SIZE, PLOTS_DIR, REPORTS_DIR, SEED, SPLIT_RATIOS,
                           SPLITS_DIR, build_image_index, ensure_dirs, find_train_dir,
                           hex_to_uint64, min_hamming_distance)


# --------------------------------------------------------------------------
# Label encoding
# --------------------------------------------------------------------------
def make_label_map(df):
    """
    Purpose : Give every class name an integer id (A=0, B=1, ... space=28).
    Input   : DataFrame with a 'label' column.
    Output  : (list of class names, dict name -> id)
    Why     : Neural networks need numbers, not letters. Sorted order keeps the
              mapping identical in every script, including the webcam app.
    """
    classes = sorted(df["label"].unique())
    return classes, {c: i for i, c in enumerate(classes)}


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def _split_sizes(n_items, ratios=SPLIT_RATIOS):
    """Return (n_train, n_val, n_test) for n_items, following the 70/15/15 ratios."""
    n_val = int(round(ratios["val"] * n_items))
    n_test = int(round(ratios["test"] * n_items))
    return n_items - n_val - n_test, n_val, n_test


def block_split(df, block_size=BLOCK_SIZE, seed=SEED):
    """
    Purpose : Stratified split that keeps consecutive frames TOGETHER.
    How     : Per class: sort by frame number -> cut into blocks of 50 frames ->
              shuffle the blocks (fixed seed) -> first 42 blocks = train,
              next 9 = validation, last 9 = test.
    Output  : copy of df with new columns 'split' and 'block_id'.
    Why     : Neighbouring frames are almost identical. A random image-level split
              would put twins in train AND test (data leakage).
    """
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["split"], df["block_id"] = "", -1
    for label in sorted(df["label"].unique()):            # sorted -> reproducible
        idx = df[df["label"] == label].sort_values("frame_no").index.to_numpy()
        blocks = [idx[i:i + block_size] for i in range(0, len(idx), block_size)]
        n_train, n_val, n_test = _split_sizes(len(blocks))
        order = rng.permutation(len(blocks))               # random block order
        assignment = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        for block_no, split_name in zip(order, assignment):
            df.loc[blocks[block_no], "split"] = split_name
            df.loc[blocks[block_no], "block_id"] = block_no
    return df


def random_split(df, seed=SEED):
    """
    Purpose : Normal stratified random split (image level). Used ONLY to show
              how much leakage a naive split causes. Never used for final models.
    Output  : copy of df with a 'split' column.
    """
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["split"] = ""
    for label in sorted(df["label"].unique()):
        idx = df[df["label"] == label].index.to_numpy()
        n_train, n_val, n_test = _split_sizes(len(idx))
        idx = rng.permutation(idx)
        df.loc[idx[:n_train], "split"] = "train"
        df.loc[idx[n_train:n_train + n_val], "split"] = "val"
        df.loc[idx[n_train + n_val:], "split"] = "test"
    return df


def verify_split(df, name):
    """
    Purpose : Prove the split is valid (no overlap, all classes everywhere, correct sizes).
    Output  : dict with totals and per-class counts. Raises AssertionError if invalid.
    """
    assert df["split"].isin(["train", "val", "test"]).all(), "unassigned images"
    assert df["rel_path"].is_unique, "an image appears twice"
    table = pd.crosstab(df["label"], df["split"])[["train", "val", "test"]]
    assert (table > 0).all().all(), "a class is missing from a split"
    totals = table.sum()
    print(f"\n--- Split check: {name} ---")
    print(f"train={totals['train']}  val={totals['val']}  test={totals['test']}  "
          f"(fractions: {(totals / totals.sum()).round(3).to_dict()})")
    print(f"images per class per split: min={table.min().to_dict()}  max={table.max().to_dict()}")
    return {"totals": {k: int(v) for k, v in totals.items()},
            "per_class": table.to_dict(orient="index")}


# --------------------------------------------------------------------------
# Leakage measurement
# --------------------------------------------------------------------------
def leakage_check(df, name):
    """
    Purpose : For every TEST image, measure the Hamming distance between its
              fingerprint and the closest TRAINING image's fingerprint.
    Output  : (distances array, summary dict)
    Why     : Distance 0 or very small = the model has seen an almost identical
              image during training = optimistic test accuracy.
    Note    : dHash is a coarse fingerprint, so absolute numbers are indicative;
              the COMPARISON between splits is what matters.
    """
    h = hex_to_uint64(df["dhash_hex"])
    train_h = h[(df["split"] == "train").to_numpy()]
    test_h = h[(df["split"] == "test").to_numpy()]
    d = min_hamming_distance(test_h, train_h)
    summary = {
        "split_name": name,
        "n_test_images": int(len(d)),
        "pct_identical_fingerprint_in_train": round(float((d == 0).mean() * 100), 2),
        "pct_distance_le_2": round(float((d <= 2).mean() * 100), 2),
        "pct_distance_le_5": round(float((d <= 5).mean() * 100), 2),
        "median_distance": float(np.median(d)),
    }
    print(f"[leakage] {name}: {summary}")
    return d, summary


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def plot_leakage_comparison(d_block, d_random, out_path):
    """Bar chart: distribution of 'distance to nearest training image' for both splits."""
    def pct(d):
        return np.bincount(np.minimum(d, 12), minlength=13) / len(d) * 100
    x = np.arange(13)
    plt.figure(figsize=(11, 5))
    plt.bar(x - 0.2, pct(d_random), 0.4, label="Random split (leaky)", color="tab:red")
    plt.bar(x + 0.2, pct(d_block), 0.4, label="Block split (ours)", color="tab:green")
    plt.xticks(x, [str(i) for i in range(12)] + ["12+"])
    plt.xlabel("Hamming distance to the most similar TRAINING image (0 = identical)")
    plt.ylabel("% of test images")
    plt.title("Leakage comparison: random split vs block split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_block_layout(df, out_path, wanted=("A", "H", "Z", "nothing")):
    """Colour strip per class: which 50-frame block went to train / val / test."""
    code = {"train": 0, "val": 1, "test": 2}
    colors = ["tab:blue", "tab:orange", "tab:green"]
    classes = [c for c in wanted if c in set(df["label"])] or sorted(df["label"].unique())[:3]
    fig, axes = plt.subplots(len(classes), 1, figsize=(12, 1.1 * len(classes) + 1.2), squeeze=False)
    for ax, c in zip(axes[:, 0], classes):
        g = df[df["label"] == c].sort_values("frame_no")
        ax.imshow(g["split"].map(code).to_numpy()[None, :], aspect="auto",
                  cmap=ListedColormap(colors), vmin=0, vmax=2, interpolation="nearest")
        ax.set_yticks([])
        ax.set_ylabel(c, rotation=0, labelpad=25)
    axes[-1, 0].set_xlabel("Frame order inside the class (each colour run = whole blocks)")
    fig.legend(handles=[Patch(color=col, label=n) for col, n in zip(colors, code)],
               loc="upper right", ncol=3)
    fig.suptitle("Block-based split layout", x=0.1, ha="left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# Saved configuration
# --------------------------------------------------------------------------
def build_preprocessing_config(classes):
    """
    Purpose : Record every preprocessing decision in one JSON file so that training,
              evaluation and the webcam app use EXACTLY the same settings.
    Note    : Input sizes are PROPOSALS for a 4 GB GPU; we confirm them in Stages 3-5.
    """
    return {
        "seed": SEED,
        "num_classes": len(classes),
        "classes": classes,
        "split": {"method": "block-based stratified", "block_size": BLOCK_SIZE,
                  "ratios": SPLIT_RATIOS},
        "original_image": {"size": [200, 200], "channels": 3, "format": "JPEG RGB"},
        "loading": "tf.data pipeline reading files from disk in batches "
                   "(whole dataset is ~10 GB as uint8, so it is NOT loaded into RAM)",
        "augmentation": "training split only (defined in Stages 4-5); never on val/test",
        "models": {
            "ann": {"input_size_proposed": [64, 64], "scaling": "pixel / 255.0 -> [0, 1]"},
            "cnn": {"input_size_proposed": [128, 128], "scaling": "pixel / 255.0 -> [0, 1]"},
            "efficientnetb0": {
                "input_size_proposed": [160, 160],
                "scaling": "NONE outside the model: feed raw float pixels in [0, 255]. "
                           "Keras EfficientNetB0 already contains its own rescaling/"
                           "normalization layers, so dividing by 255 would normalize twice.",
            },
        },
        "webcam_rule": "same resize + same scaling as the chosen model, RGB channel order "
                       "(OpenCV gives BGR, so convert BGR -> RGB first)",
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--rebuild_index", action="store_true", help="ignore the cached index")
    parser.add_argument("--skip_leakage_check", action="store_true", help="faster, no leakage numbers")
    args = parser.parse_args()
    ensure_dirs()

    train_dir = find_train_dir(Path(args.data_dir))
    print(f"Training folder: {train_dir}")
    df = build_image_index(train_dir, force=args.rebuild_index)

    # Sanity check on file numbering (the block split relies on frame order)
    per_class = df.groupby("label")["frame_no"].agg(["count", "min", "max", "nunique"])
    assert (per_class["count"] == per_class["nunique"]).all(), "duplicate frame numbers in a class"
    print("\nFrame numbering per class (first 5 classes):")
    print(per_class.head().to_string())
    gaps = per_class[(per_class["max"] - per_class["min"] + 1) != per_class["count"]]
    print("Classes with gaps in numbering:", gaps.index.tolist() or "none")

    classes, label_to_id = make_label_map(df)
    if len(classes) != 29:
        print(f"WARNING: expected 29 classes, found {len(classes)}")
    df["label_id"] = df["label"].map(label_to_id)

    df_block = block_split(df)
    df_random = random_split(df)
    report = {"block_split": verify_split(df_block, "BLOCK split (final)"),
              "random_split": verify_split(df_random, "RANDOM split (comparison only)")}
    if len(classes) == 29 and (df.groupby("label").size() == 3000).all():
        t = df_block.groupby(["label", "split"]).size().unstack()
        assert (t["train"] == 2100).all() and (t["val"] == 450).all() and (t["test"] == 450).all()
        print("\nOK: every class has exactly 2100 / 450 / 450 images (block split).")

    cols = ["rel_path", "label", "label_id", "frame_no", "block_id", "split"]
    df_block[cols].to_csv(SPLITS_DIR / "split_block.csv", index=False)
    df_random[[c for c in cols if c != "block_id"]].to_csv(SPLITS_DIR / "split_random_comparison.csv", index=False)
    with open(SPLITS_DIR / "label_map.json", "w") as f:
        json.dump({"classes": classes, "label_to_id": label_to_id}, f, indent=2)
    with open(SPLITS_DIR / "preprocessing_config.json", "w") as f:
        json.dump(build_preprocessing_config(classes), f, indent=2)

    plot_block_layout(df_block, PLOTS_DIR / "block_split_layout.png")

    if not args.skip_leakage_check:
        print("\nMeasuring leakage (takes a few minutes)...")
        d_block, s_block = leakage_check(df_block, "block split")
        d_random, s_random = leakage_check(df_random, "random split")
        report["leakage"] = {"block_split": s_block, "random_split": s_random}
        plot_leakage_comparison(d_block, d_random, PLOTS_DIR / "leakage_comparison.png")

    with open(REPORTS_DIR / "split_verification_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nDone. Files are in {SPLITS_DIR}, {REPORTS_DIR} and {PLOTS_DIR}")


if __name__ == "__main__":
    main()
