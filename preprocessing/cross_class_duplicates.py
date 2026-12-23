"""
Stage 2 - Inspection of cross-class near-duplicate groups

Question : The inspection found 598 groups of images with the SAME fingerprint (dHash)
           but DIFFERENT class labels. Are they label errors or coarse-hash false matches?
How      : For each group, compare two images of different classes pixel by pixel
           (mean absolute difference on 32x32 grayscale, 0-255 scale).
             small value  -> images really look the same  -> possible label noise
             large value  -> images look different         -> coarse-hash false match
Outputs  : results/reports/cross_class_groups.csv, cross_class_summary.json
           results/plots/cross_class_most_similar.png, cross_class_random.png

Usage: python preprocessing/cross_class_duplicates.py --data_dir dataset
"""
import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from utils.helpers import PLOTS_DIR, REPORTS_DIR, SEED, build_image_index, ensure_dirs, find_train_dir

SIMILAR_MAD = 4.0      # heuristic thresholds (we judge by eye as well)
DIFFERENT_MAD = 12.0


def load_gray(path, size=32):
    """Load an image as a small grayscale float array (used for pixel comparison)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float32)


def analyse_groups(df, train_dir):
    """
    Purpose : Find all fingerprint groups containing more than one class and
              measure how similar their images really are.
    Output  : DataFrame, one row per group.
    """
    rows = []
    for h, g in df.groupby("dhash_hex"):
        if g["label"].nunique() < 2:
            continue
        reps = g.drop_duplicates("label")                  # first image of each class
        a, b = reps.iloc[0], reps.iloc[1]
        mad = float(np.abs(load_gray(train_dir / a["rel_path"]) -
                           load_gray(train_dir / b["rel_path"])).mean())
        verdict = ("visually similar (check label noise)" if mad < SIMILAR_MAD else
                   "different images (coarse-hash false match)" if mad > DIFFERENT_MAD else
                   "borderline")
        rows.append({"dhash": h, "n_images": len(g), "n_classes": g["label"].nunique(),
                     "labels": "|".join(sorted(g["label"].unique())),
                     "mad_example": round(mad, 2), "verdict": verdict,
                     "example_paths": "|".join(reps["rel_path"].tolist()[:3])})
    return pd.DataFrame(rows)


def plot_groups(groups, train_dir, title, out_path, n=8):
    """Show up to 3 images (different classes) for each of n groups, one group per row."""
    groups = groups.head(n)
    fig, axes = plt.subplots(len(groups), 3, figsize=(7, 2.3 * len(groups)), squeeze=False)
    for r, (_, row) in enumerate(groups.iterrows()):
        paths = row["example_paths"].split("|")
        for c in range(3):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(paths):
                ax.imshow(Image.open(train_dir / paths[c]))
                ax.set_title(f"{paths[c].split('/')[0]}   (diff={row['mad_example']})", fontsize=9)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset")
    args = parser.parse_args()
    ensure_dirs()

    train_dir = find_train_dir(Path(args.data_dir))
    df = build_image_index(train_dir)                      # uses the cache if it exists
    groups = analyse_groups(df, train_dir)
    if groups.empty:
        print("No cross-class fingerprint groups found.")
        return
    groups = groups.sort_values("mad_example").reset_index(drop=True)
    groups.to_csv(REPORTS_DIR / "cross_class_groups.csv", index=False)

    pair_counter = Counter()
    for labels in groups["labels"]:
        for pair in combinations(labels.split("|"), 2):
            pair_counter[pair] += 1
    summary = {
        "n_groups": int(len(groups)),
        "n_images_involved": int(groups["n_images"].sum()),
        "verdict_counts": groups["verdict"].value_counts().to_dict(),
        "mad_median": float(groups["mad_example"].median()),
        "groups_containing_nothing": int(groups["labels"].str.contains(r"(?:^|\|)nothing(?:\||$)").sum()),
        "top_class_pairs": [[f"{a}-{b}", c] for (a, b), c in pair_counter.most_common(10)],
    }
    with open(REPORTS_DIR / "cross_class_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    plot_groups(groups, train_dir, "Cross-class groups: MOST similar pairs",
                PLOTS_DIR / "cross_class_most_similar.png")
    plot_groups(groups.sample(frac=1, random_state=SEED), train_dir,
                "Cross-class groups: RANDOM sample", PLOTS_DIR / "cross_class_random.png")
    print(f"\nSaved CSV + summary in {REPORTS_DIR} and figures in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
