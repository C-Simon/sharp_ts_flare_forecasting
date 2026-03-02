#!/usr/bin/env python3
"""
Print table of dataset stats for clean and full (ablation) datasets:
per-fold train/val, test once, then all train + all test (chronological split).
"""

import h5py
import numpy as np
from pathlib import Path

N_FOLDS = 5

def _decode_y(Y):
    """Y can be bytes or string."""
    out = []
    for y in Y:
        if hasattr(y, "decode"):
            out.append(y.decode().strip().upper() == "YES")
        else:
            out.append(str(y).strip().upper() == "YES")
    return np.array(out)

def stats_for_split(path: Path):
    """Single split: total, positives, negatives, unique HARPNUMs."""
    out = {"total": 0, "positives": 0, "negatives": 0, "unique_harpnums": 0}
    if not path.exists():
        return out
    with h5py.File(path, "r") as f:
        Y = f["Y"][:]
        n = len(Y)
        pos = int(_decode_y(Y).sum())
        out["total"] = n
        out["positives"] = pos
        out["negatives"] = n - pos
        if "HARPNUM" in f:
            out["unique_harpnums"] = len(np.unique(f["HARPNUM"][:].ravel()))
    return out

def stats_for_paths(paths: list):
    """Combined stats from multiple H5 files (e.g. all train = train+val for one fold)."""
    out = {"total": 0, "positives": 0, "negatives": 0, "unique_harpnums": set()}
    for path in paths:
        if not path.exists():
            continue
        with h5py.File(path, "r") as f:
            Y = f["Y"][:]
            n = len(Y)
            pos = int(_decode_y(Y).sum())
            out["total"] += n
            out["positives"] += int(pos)
            out["negatives"] += n - int(pos)
            if "HARPNUM" in f:
                out["unique_harpnums"].update(f["HARPNUM"][:].ravel().tolist())
    out["unique_harpnums"] = len(out["unique_harpnums"])
    return out

def main():
    root = Path("data/dataset_splits")
    clean_dir = root / "sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct" / "splits"
    full_dir = root / "sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct" / "splits"
    clean_prefix = "sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct"
    full_prefix = "sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct"

    def row(s, c, f):
        pr_c = 100 * c["positives"] / c["total"] if c["total"] > 0 else 0
        pr_f = 100 * f["positives"] / f["total"] if f["total"] > 0 else 0
        print(f"{s:<12} {'Total samples':<20} {c['total']:>12,} {f['total']:>12,}")
        print(f"{'':12} {'Positives (YES)':<20} {c['positives']:>12,} {f['positives']:>12,}")
        print(f"{'':12} {'Negatives (NO)':<20} {c['negatives']:>12,} {f['negatives']:>12,}")
        print(f"{'':12} {'Unique HARPNUMs':<20} {c['unique_harpnums']:>12,} {f['unique_harpnums']:>12,}")
        print(f"{'':12} {'Positive rate (%)':<20} {pr_c:>11.2f}% {pr_f:>11.2f}%")
        print()

    # ----- Per-fold stats (train and val for each fold; test once) -----
    print("\nPer-fold stats (chronological split)\n")
    print(f"{'Split':<12} {'Metric':<20} {'Clean':>12} {'Full':>12}")
    print("-" * 58)

    for k in range(N_FOLDS):
        clean_train = stats_for_split(clean_dir / f"{clean_prefix}_cv_{k}_train.h5")
        clean_val = stats_for_split(clean_dir / f"{clean_prefix}_cv_{k}_val.h5")
        full_train = stats_for_split(full_dir / f"{full_prefix}_cv_{k}_train.h5")
        full_val = stats_for_split(full_dir / f"{full_prefix}_cv_{k}_val.h5")
        row(f"Fold {k} train", clean_train, full_train)
        row(f"Fold {k} val", clean_val, full_val)

    clean_test = stats_for_split(clean_dir / f"{clean_prefix}_test.h5")
    full_test = stats_for_split(full_dir / f"{full_prefix}_test.h5")
    print("Test (same for all folds)")
    row("", clean_test, full_test)

    # ----- All train (train+val combined = 80%) + All test (20%) -----
    # All train = train+val for fold 0 (80% of data; same 80% regardless of fold)
    clean_all_train = stats_for_paths([clean_dir / f"{clean_prefix}_cv_0_train.h5", clean_dir / f"{clean_prefix}_cv_0_val.h5"])
    full_all_train = stats_for_paths([full_dir / f"{full_prefix}_cv_0_train.h5", full_dir / f"{full_prefix}_cv_0_val.h5"])

    print("\nAll train (80%) + All test (20%)\n")
    print(f"{'Split':<12} {'Metric':<20} {'Clean':>12} {'Full':>12}")
    print("-" * 58)
    row("All train", clean_all_train, full_all_train)
    row("All test", clean_test, full_test)

if __name__ == "__main__":
    main()
