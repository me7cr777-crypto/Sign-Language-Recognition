"""
Stage 1 - Dataset Inspection
Purpose : Inspect the REAL dataset (nothing is assumed) and save a report,
          a class-count table, a class distribution chart and a sample grid.
Usage   : python preprocessing/dataset_inspection.py --data_dir dataset
"""
import argparse
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
RESULTS_DIR = Path("results")


# ---------------------------------------------------------------------------
# 1) Folder structure
# ---------------------------------------------------------------------------
def scan_image_files(data_dir):
    """
    Purpose : Find every image file under data_dir.
    Input   : data_dir (Path) - dataset root.
    Output  : list of Path objects.
    Why     : We must count real files, not trust the proposal.
    """
    return [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def find_train_root(files):
    """
    Purpose : Locate the folder whose SUB-folders are the class folders.
    How     : Group images by the grandparent folder (root/class/image.jpg)
              and choose the grandparent holding the most images.
    Output  : (train_root Path, list of image Paths inside it)
    Why     : The Kaggle download has nested folders and also a small test
              folder, so we detect the training part automatically.
    """
    groups = defaultdict(list)
    for f in files:
        groups[f.parent.parent].append(f)
    train_root = max(groups, key=lambda k: len(groups[k]))
    return train_root, groups[train_root]


def folder_tree(data_dir, max_depth=3, max_children=8):
    """Return a short text view of the folder structure (for the report)."""
    lines = []

    def walk(path, depth):
        if depth > max_depth:
            return
        children = sorted(path.iterdir())
        dirs = [c for c in children if c.is_dir()]
        files = [c for c in children if c.is_file()]
        for d in dirs[:max_children]:
            lines.append("  " * depth + f"[DIR] {d.name}/")
            walk(d, depth + 1)
        if len(dirs) > max_children:
            lines.append("  " * depth + f"... and {len(dirs) - max_children} more folders")
        if files:
            lines.append("  " * depth + f"({len(files)} files, e.g. {files[0].name})")

    lines.append(f"{data_dir}/")
    walk(data_dir, 1)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2) Per-image inspection
# ---------------------------------------------------------------------------
def difference_hash(img):
    """
    Purpose : Tiny 'fingerprint' of an image (dHash) used to find NEAR-duplicates.
    How     : Convert to grayscale, shrink to 9x8, compare neighbouring pixels.
    Output  : 64-bit integer. Identical value => visually almost identical image.
    """
    small = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def inspect_images(files):
    """
    Purpose : Open each image once and collect size, mode, format, hashes.
    Output  : (records list of dicts, list of corrupted file paths)
    Why     : Detects corrupted images, mixed sizes/formats and duplicates.
    """
    records, corrupted = [], []
    for path in tqdm(files, desc="Inspecting images"):
        try:
            raw = path.read_bytes()
            img = Image.open(io.BytesIO(raw))
            img.load()                                   # forces full decode
            records.append({
                "path": str(path),
                "label": path.parent.name,
                "width": img.size[0],
                "height": img.size[1],
                "mode": img.mode,                        # RGB, L (gray), RGBA...
                "format": img.format,                    # JPEG, PNG...
                "md5": hashlib.md5(raw).hexdigest(),     # exact duplicates
                "dhash": difference_hash(img),           # near duplicates
            })
        except Exception as e:                           # unreadable image
            corrupted.append(f"{path} ({type(e).__name__})")
    return records, corrupted


# ---------------------------------------------------------------------------
# 3) Analysis helpers
# ---------------------------------------------------------------------------
def duplicate_report(df, column):
    """
    Purpose : Count groups of images sharing the same hash.
    Output  : dict with number of groups, extra copies and cross-class groups.
    Why     : Cross-class duplicates = label conflicts; duplicates in general
              can leak between train and test after a random split.
    """
    groups = df.groupby(column)
    dup_groups = [g for _, g in groups if len(g) > 1]
    return {
        "groups_with_duplicates": len(dup_groups),
        "extra_copies": int(sum(len(g) - 1 for g in dup_groups)),
        "groups_spanning_multiple_classes": int(sum(g["label"].nunique() > 1 for g in dup_groups)),
        "example_group": dup_groups[0]["path"].tolist()[:4] if dup_groups else [],
    }


def imbalance_report(counts):
    """Purpose: summarise class imbalance (min, max, ratio, std)."""
    return {
        "min_images": int(counts.min()), "min_class": counts.idxmin(),
        "max_images": int(counts.max()), "max_class": counts.idxmax(),
        "imbalance_ratio_max_over_min": round(float(counts.max() / counts.min()), 3),
        "mean": round(float(counts.mean()), 1),
        "std": round(float(counts.std()), 1),
    }


# ---------------------------------------------------------------------------
# 4) Visualisations
# ---------------------------------------------------------------------------
def plot_class_distribution(counts, out_path):
    """Bar chart of images per class."""
    plt.figure(figsize=(14, 5))
    plt.bar(counts.index, counts.values, color="steelblue")
    plt.axhline(counts.mean(), color="red", linestyle="--", label=f"mean = {counts.mean():.0f}")
    plt.xticks(rotation=60)
    plt.ylabel("Number of images")
    plt.title("Class distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_sample_grid(df, out_path, per_class=1):
    """Grid with random sample image(s) from every class."""
    rng = random.Random(SEED)
    classes = sorted(df["label"].unique())
    n = len(classes) * per_class
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes = np.array(axes).reshape(-1)
    k = 0
    for c in classes:
        paths = df[df["label"] == c]["path"].tolist()
        for p in rng.sample(paths, min(per_class, len(paths))):
            axes[k].imshow(Image.open(p))
            axes[k].set_title(c, fontsize=10)
            k += 1
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# 5) Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset", help="dataset root folder")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    (RESULTS_DIR / "plots").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "reports").mkdir(parents=True, exist_ok=True)

    all_files = scan_image_files(data_dir)
    if not all_files:
        raise SystemExit(f"No images found under {data_dir}. Check the path.")

    train_root, train_files = find_train_root(all_files)
    other_files = [f for f in all_files if f not in set(train_files)]

    records, corrupted = inspect_images(train_files)
    df = pd.DataFrame(records)

    counts = df["label"].value_counts().sort_index()
    counts.rename_axis("class").reset_index(name="num_images").to_csv(
        RESULTS_DIR / "reports" / "class_counts.csv", index=False)

    report = {
        "dataset_root": str(data_dir),
        "training_root_detected": str(train_root),
        "total_image_files_found_anywhere": len(all_files),
        "training_images_readable": len(df),
        "training_images_corrupted": len(corrupted),
        "corrupted_examples": corrupted[:10],
        "num_classes": int(counts.shape[0]),
        "class_names": counts.index.tolist(),
        "image_sizes": {f"{w}x{h}": int(c) for (w, h), c in
                        Counter(zip(df["width"], df["height"])).items()},
        "color_modes": df["mode"].value_counts().to_dict(),
        "file_formats": df["format"].value_counts().to_dict(),
        "file_extensions": Counter(Path(p).suffix.lower() for p in df["path"]),
        "other_image_files_outside_train": {
            "count": len(other_files),
            "example_names": [f.name for f in other_files[:5]],
        },
        "exact_duplicates_md5": duplicate_report(df, "md5"),
        "near_duplicates_dhash": duplicate_report(df, "dhash"),
        "class_imbalance": imbalance_report(counts),
    }

    # Compare with proposal expectations (reported, never forced)
    expected = {"images": 87000, "classes": 29, "size": "200x200"}
    report["comparison_with_proposal"] = {
        "expected": expected,
        "actual_images": len(df),
        "actual_classes": report["num_classes"],
        "actual_sizes": report["image_sizes"],
    }

    with open(RESULTS_DIR / "reports" / "dataset_inspection_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    plot_class_distribution(counts, RESULTS_DIR / "plots" / "class_distribution.png")
    plot_sample_grid(df, RESULTS_DIR / "plots" / "sample_grid.png")

    print("\n===== FOLDER STRUCTURE =====")
    print(folder_tree(data_dir))
    print("\n===== REPORT =====")
    print(json.dumps(report, indent=2, default=str))
    print("\n===== IMAGES PER CLASS =====")
    print(counts.to_string())
    print("\nSaved to results/: reports/dataset_inspection_report.json, "
          "reports/class_counts.csv, plots/class_distribution.png, plots/sample_grid.png")


if __name__ == "__main__":
    main()
