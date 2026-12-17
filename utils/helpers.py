"""
utils/helpers.py
Shared constants and helper functions used by all stages.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# --------------------------------------------------------------------------
# Global settings (change them here only, so all scripts stay consistent)
# --------------------------------------------------------------------------
SEED = 42                                    # reproducibility
BLOCK_SIZE = 50                              # consecutive frames kept together
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
FRAME_RE = re.compile(r"(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)   # A78.jpg -> 78

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
PLOTS_DIR = RESULTS_DIR / "plots"
SPLITS_DIR = RESULTS_DIR / "splits"
INDEX_CSV = SPLITS_DIR / "image_index.csv"


def ensure_dirs():
    """Create the output folders if they do not exist."""
    for d in (REPORTS_DIR, PLOTS_DIR, SPLITS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def find_train_dir(dataset_dir=DATASET_DIR):
    """
    Purpose : Locate the folder that directly contains the class folders (A, B, ...).
    Input   : dataset_dir (Path)
    Output  : Path of the training folder.
    Why     : The Kaggle zip has nested folders; this avoids hard-coding the path.
    """
    dataset_dir = Path(dataset_dir)
    candidates = [
        dataset_dir / "asl_alphabet_train" / "asl_alphabet_train",
        dataset_dir / "asl_alphabet_train",
        dataset_dir,
    ]
    for c in candidates:
        if (c / "A").is_dir() and (c / "del").is_dir():
            return c
    for a in dataset_dir.rglob("A"):                     # fallback search
        if a.is_dir() and (a.parent / "del").is_dir():
            return a.parent
    raise FileNotFoundError(f"Could not find the class folders under {dataset_dir}")


def difference_hash(img):
    """
    Purpose : 64-bit visual 'fingerprint' (dHash). Near-identical images get
              identical or very close fingerprints.
    How     : grayscale -> resize to 9x8 -> compare each pixel with its right neighbour.
    Output  : Python int in [0, 2**64).
    """
    small = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def build_image_index(train_dir, cache_csv=INDEX_CSV, force=False):
    """
    Purpose : Make a table with one row per image:
              rel_path, label, frame_no, dhash_hex.
    Input   : train_dir (Path), cache_csv (Path), force (bool) to rebuild.
    Output  : pandas DataFrame sorted by (label, frame_no).
    Why     : Reading 87,000 images takes minutes, so the table is cached.
              Paths are stored RELATIVE (e.g. 'H/H78.jpg') so the same CSV
              works on Windows and later inside WSL.
    """
    cache_csv = Path(cache_csv)
    if cache_csv.exists() and not force:
        print(f"[index] Loading cached index: {cache_csv}")
        return pd.read_csv(cache_csv, dtype={"dhash_hex": str})

    train_dir = Path(train_dir)
    files = [(d.name, f) for d in sorted(train_dir.iterdir()) if d.is_dir()
             for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    rows, skipped = [], []
    for label, f in tqdm(files, desc="Building image index"):
        m = FRAME_RE.search(f.name)
        if m is None:
            skipped.append(f"{f} (no frame number in name)")
            continue
        try:
            with Image.open(f) as img:
                img.load()
                h = difference_hash(img)
        except Exception as e:                           # unreadable image
            skipped.append(f"{f} ({type(e).__name__})")
            continue
        rows.append({"rel_path": f"{label}/{f.name}", "label": label,
                     "frame_no": int(m.group(1)), "dhash_hex": f"{h:016x}"})
    if skipped:
        print(f"[index] WARNING: skipped {len(skipped)} files, e.g. {skipped[:3]}")
    df = pd.DataFrame(rows).sort_values(["label", "frame_no"]).reset_index(drop=True)
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    print(f"[index] Saved index with {len(df)} images -> {cache_csv}")
    return df


def hex_to_uint64(series):
    """Convert a column of hex strings to a numpy uint64 array."""
    return np.array([int(h, 16) for h in series], dtype=np.uint64)


def popcount64(x):
    """Number of 1-bits in every uint64 of an array (= Hamming weight)."""
    if hasattr(np, "bitwise_count"):                     # NumPy >= 2.0
        return np.bitwise_count(x).astype(np.int16)
    m1, m2, m4, h01 = (np.uint64(0x5555555555555555), np.uint64(0x3333333333333333),
                       np.uint64(0x0F0F0F0F0F0F0F0F), np.uint64(0x0101010101010101))
    x = x - ((x >> np.uint64(1)) & m1)
    x = (x & m2) + ((x >> np.uint64(2)) & m2)
    x = (x + (x >> np.uint64(4))) & m4
    return ((x * h01) >> np.uint64(56)).astype(np.int16)


def min_hamming_distance(query, reference, chunk=256):
    """
    Purpose : For every query hash, find the smallest Hamming distance (number of
              differing bits, 0..64) to ANY hash in `reference`.
    Output  : int array, same length as query. 0 = identical fingerprint,
              small = visually very similar image exists in the reference set.
    Why     : Measures leakage: how similar is each test image to the closest
              training image?
    """
    reference = np.unique(reference)
    out = np.empty(len(query), dtype=np.int16)
    for i in range(0, len(query), chunk):
        q = query[i:i + chunk, None]
        out[i:i + chunk] = popcount64(q ^ reference[None, :]).min(axis=1)
    return out
