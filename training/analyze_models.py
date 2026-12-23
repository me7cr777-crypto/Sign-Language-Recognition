"""
Stage 6 - Cross-model diagnostics (CNN vs EfficientNetB0)

Questions this script answers, using only files that already exist:
  1. LEAKAGE: is test accuracy still ~99% for test images that are FAR (in dHash distance)
     from every training image? If yes, the score is not a leakage artifact.
  2. CLUMPING: are the errors spread over many frames, or do they come from one or two
     50-frame blocks (which would make a pair like R->U or M->N a single-block accident)?
  3. OVERLAP: which errors do both models make (-> ambiguous/mislabelled frames) and which
     are model-specific?
  4. MONTAGE: a picture of the top confusion pairs for each model, with a reference image
     of the true class and of the predicted class next to the errors.

Inputs  : results/splits/split_block.csv, the image index cache from Stage 2,
          results/reports/<run>_test_predictions.csv (written by train_cnn.py / train_effnet.py)
Outputs : results/reports/model_analysis.json, leakage_buckets.csv, test_nn_distance.csv (cache)
          results/plots/leakage_bucket_accuracy.png, error_montage_<run>.png

Usage (from the project root):
    python training/analyze_models.py --data_dir dataset
    python training/analyze_models.py --data_dir dataset --runs cnn_baseline,effnetb0_baseline

Note: train_ann.py did not save per-image predictions, so the ANN is not included.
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
from PIL import Image

from utils.helpers import (PLOTS_DIR, REPORTS_DIR, SPLITS_DIR, build_image_index, ensure_dirs,
                           find_train_dir, hex_to_uint64, min_hamming_distance)

BUCKET_LABELS = ["0", "1-2", "3-5", "6-8", "9+"]
BUCKET_BINS = [-1, 0, 2, 5, 8, 10 ** 9]


# --------------------------------------------------------------------------
# Distance of every test image to its nearest TRAINING image (same dHash as Stage 2)
# --------------------------------------------------------------------------
def nn_distances(train_dir, recompute):
    cache = REPORTS_DIR / "test_nn_distance.csv"
    if cache.exists() and not recompute:
        print(f"using cached distances: {cache}")
        return pd.read_csv(cache)
    print("computing nearest-training-image distances (a few minutes)...")
    idx = build_image_index(train_dir, force=False)
    split = pd.read_csv(SPLITS_DIR / "split_block.csv")
    df = split.merge(idx[["rel_path", "dhash_hex"]], on="rel_path", how="left")
    assert df["dhash_hex"].notna().all(), "some images have no fingerprint; rebuild the Stage 2 index"
    h = hex_to_uint64(df["dhash_hex"])
    is_train = (df["split"] == "train").to_numpy()
    is_test = (df["split"] == "test").to_numpy()
    d = min_hamming_distance(h[is_test], h[is_train])
    out = df.loc[is_test, ["rel_path", "block_id"]].copy()
    out["nn_distance"] = np.asarray(d).astype(int)
    out.to_csv(cache, index=False)
    return out


def load_predictions(runs, dist):
    preds = {}
    for run in runs:
        p = REPORTS_DIR / f"{run}_test_predictions.csv"
        if not p.exists():
            print(f"skipping {run}: {p.name} not found")
            continue
        df = pd.read_csv(p).merge(dist, on="rel_path", how="left", validate="one_to_one")
        assert df["nn_distance"].notna().all(), f"{run}: some test images have no distance"
        df["correct"] = df["correct"].astype(bool)
        preds[run] = df
    if not preds:
        raise SystemExit("no prediction CSVs found in results/reports/")
    return preds


# --------------------------------------------------------------------------
# 1) Leakage buckets
# --------------------------------------------------------------------------
def bucket_table(preds):
    rows = []
    for run, df in preds.items():
        b = pd.cut(df["nn_distance"], bins=BUCKET_BINS, labels=BUCKET_LABELS)
        for name in BUCKET_LABELS:
            sub = df[b == name]
            n, e = len(sub), int((~sub["correct"]).sum())
            rows.append({"run": run, "bucket": name, "n_images": n, "errors": e,
                         "accuracy": round(1 - e / n, 4) if n else None})
    return pd.DataFrame(rows)


def plot_buckets(table, out_path):
    runs = list(table["run"].unique())
    x = np.arange(len(BUCKET_LABELS))
    w = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, run in enumerate(runs):
        t = table[table["run"] == run].set_index("bucket").loc[BUCKET_LABELS]
        pos = x - 0.4 + w * (i + 0.5)
        ax.bar(pos, t["accuracy"].astype(float), w, label=run)
        for px, acc, err in zip(pos, t["accuracy"].astype(float), t["errors"]):
            ax.text(px, acc + 0.0005, f"{int(err)} err", ha="center", va="bottom", fontsize=7)
    n_per = table[table["run"] == runs[0]].set_index("bucket").loc[BUCKET_LABELS]["n_images"]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\nn={n}" for b, n in zip(BUCKET_LABELS, n_per)])
    ax.set_xlabel("Hamming distance to the most similar TRAINING image (0 = identical)")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(max(0.0, float(table["accuracy"].astype(float).min()) - 0.02), 1.005)
    ax.set_title("Test accuracy by similarity to the training set")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# --------------------------------------------------------------------------
# 2) Error pairs, clumping, overlap
# --------------------------------------------------------------------------
def pair_table(df, k=10):
    """Top (true -> pred) error pairs with: errors, distinct 50-frame blocks involved, worst block."""
    err = df[~df["correct"]]
    if err.empty:
        return pd.DataFrame(columns=["label", "pred", "errors", "blocks", "max_in_one_block", "mean_conf"])
    per_block = err.groupby(["label", "pred", "block_id"]).size().rename("n").reset_index()
    t = per_block.groupby(["label", "pred"]).agg(
        errors=("n", "sum"), blocks=("n", "size"), max_in_one_block=("n", "max")).reset_index()
    conf = err.groupby(["label", "pred"])["confidence"].mean().round(3).rename("mean_conf").reset_index()
    return t.merge(conf, on=["label", "pred"]).sort_values("errors", ascending=False).head(k).reset_index(drop=True)


def overlap(preds):
    names = list(preds)
    if len(names) < 2:
        return None
    a, b = names[0], names[1]
    ea = set(preds[a].loc[~preds[a]["correct"], "rel_path"])
    eb = set(preds[b].loc[~preds[b]["correct"], "rel_path"])
    return {"models": [a, b], f"only_{a}": len(ea - eb), f"only_{b}": len(eb - ea), "both": len(ea & eb)}


# --------------------------------------------------------------------------
# 3) Montage
# --------------------------------------------------------------------------
def pick_pairs(preds, per_model):
    pairs = []
    for df in preds.values():
        for r in pair_table(df, per_model).itertuples():
            if (r.label, r.pred) not in pairs:
                pairs.append((r.label, r.pred))
    return pairs


def montage(df, run, pairs, train_dir, n_examples, out_path):
    rows = []
    for t, p in pairs:
        err = df[(df["label"] == t) & (df["pred"] == p) & (~df["correct"])].sort_values("frame_no")
        if len(err):
            rows.append((t, p, err))
    if not rows:
        return
    ncols = 2 + n_examples
    fig, axes = plt.subplots(len(rows), ncols, figsize=(1.9 * ncols + 1.2, 2.2 * len(rows) + 0.8), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    def show(ax, rel_path, title):
        ax.imshow(Image.open(train_dir / rel_path).convert("RGB"))
        ax.set_title(title, fontsize=7)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])

    for r, (t, p, err) in enumerate(rows):
        ref_t = df[(df["label"] == t) & df["correct"]].nlargest(1, "confidence")
        ref_p = df[(df["label"] == p) & df["correct"]].nlargest(1, "confidence")
        if len(ref_t):
            show(axes[r, 0], ref_t["rel_path"].iloc[0], f"ref {t} (correct)")
        if len(ref_p):
            show(axes[r, 1], ref_p["rel_path"].iloc[0], f"ref {p} (correct)")
        pick = np.unique(np.linspace(0, len(err) - 1, min(n_examples, len(err))).round().astype(int))
        for c, i in enumerate(pick):
            row = err.iloc[i]
            show(axes[r, 2 + c], row["rel_path"], f"{t}->{p}  f{int(row['frame_no'])}  c={row['confidence']:.2f}")
        axes[r, 0].text(-0.08, 0.5, f"{t} -> {p}\n{len(err)} errors\n{err['block_id'].nunique()} blocks",
                        transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle(f"{run}: top confusion pairs (errors are spread evenly over frame order)", fontsize=10)
    plt.subplots_adjust(left=0.1, wspace=0.08, hspace=0.35, top=0.93)
    plt.savefig(out_path, dpi=140)
    plt.close()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="dataset")
    ap.add_argument("--runs", default="cnn_baseline,effnetb0_baseline")
    ap.add_argument("--examples", type=int, default=6, help="error images per pair in the montage")
    ap.add_argument("--pairs_per_model", type=int, default=4, help="top pairs taken from each model")
    ap.add_argument("--recompute", action="store_true", help="recompute the nearest-training-image distances")
    args = ap.parse_args()
    ensure_dirs()

    train_dir = find_train_dir(Path(args.data_dir))
    dist = nn_distances(train_dir, args.recompute)
    preds = load_predictions([r.strip() for r in args.runs.split(",")], dist)

    # 1) leakage buckets
    table = bucket_table(preds)
    table.to_csv(REPORTS_DIR / "leakage_buckets.csv", index=False)
    plot_buckets(table, PLOTS_DIR / "leakage_bucket_accuracy.png")
    share = (pd.cut(dist["nn_distance"], bins=BUCKET_BINS, labels=BUCKET_LABELS)
             .value_counts(normalize=True).reindex(BUCKET_LABELS).mul(100).round(1).to_dict())
    print("\n=== Test accuracy by distance to nearest TRAINING image ===")
    print(f"share of test images per bucket (%): {share}")
    print(table.to_string(index=False))

    # 2) error pairs / clumping / overlap
    pair_tables = {run: pair_table(df) for run, df in preds.items()}
    for run, t in pair_tables.items():
        print(f"\n=== {run}: top error pairs (blocks = distinct 50-frame test blocks involved) ===")
        print(t.to_string(index=False))
    ov = overlap(preds)
    if ov:
        print(f"\n=== error overlap: {ov} ===")

    # 3) montages
    pairs = pick_pairs(preds, args.pairs_per_model)
    for run, df in preds.items():
        out = PLOTS_DIR / f"error_montage_{run}.png"
        montage(df, run, pairs, train_dir, args.examples, out)
        print(f"saved {out}")

    summary = {
        "n_test_images": int(len(dist)),
        "share_of_test_images_by_distance_bucket_pct": share,
        "accuracy_by_distance_bucket": table.to_dict(orient="records"),
        "top_error_pairs": {run: t.to_dict(orient="records") for run, t in pair_tables.items()},
        "error_overlap": ov,
        "pairs_in_montage": [f"{t}->{p}" for t, p in pairs],
    }
    with open(REPORTS_DIR / "model_analysis.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved: {REPORTS_DIR / 'model_analysis.json'}, {REPORTS_DIR / 'leakage_buckets.csv'}, plots in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
