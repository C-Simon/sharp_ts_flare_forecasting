"""
Baseline Capacity Study — Fold-Paired Improvements vs LSTM
- Builds seed-averaged, per-fold tables for each Transformer configuration
- Compares each config to an LSTM baseline via:
    (a) symmetrized % change per fold (mean ± 95% t-CI, p_perm)
    (b) absolute delta per fold (mean ± SD)
- Plots mean ± 95% t-CI with per-fold dots and permutation-test p-values
- Also plots absolute delta (mean ± SD) in the same barplot style
- Produces figures for TSS and HSS, plus a 3-panel capacity plot for TSS
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# Set presentation-ready style
plt.style.use('default')
plt.rcParams.update({
    'font.size': 16,
    'axes.titlesize': 20,
    'axes.labelsize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'figure.titlesize': 22,
    'lines.linewidth': 2,
    'axes.linewidth': 1.5,
    'grid.alpha': 0.3,
    'axes.grid': True,
    'axes.spines.top': False,
    'axes.spines.right': False
})


# ------------------------------- ARGUMENT PARSING --------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze attention heads ablation results")
    parser.add_argument("--dataset", choices=["filtered", "full"], default="full",
                       help="Dataset type: 'filtered' for 17-feature filtered dataset, 'full' for 22-feature original dataset")
    return parser.parse_args()


# ------------------------------- I/O SETTINGS --------------------------------

_BASE_DIR = os.environ.get("SHARP_FLARE_BASE", os.path.dirname(os.path.abspath(__file__)))
RESULTS_BASE = Path(_BASE_DIR)
SCRIPT_DIR = Path(__file__).resolve().parent  # ablation/


def get_dataset_paths(dataset_type):
    """Get the appropriate paths based on dataset type. Output is written to this repo (ablation/analysis/)."""
    if dataset_type == "filtered":
        return {
            "results_dir": str(RESULTS_BASE / "results/ablation_clean/ablation_clean_heads"),
            "output_dir": str(SCRIPT_DIR / "analysis/ablation_filtered"),
            "lstm_dirs": [
                str(RESULTS_BASE / "results/lstm_clean_s0/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
                str(RESULTS_BASE / "results/lstm_clean_s1/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
                str(RESULTS_BASE / "results/lstm_clean_s2/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
            ]
        }
    else:  # full
        return {
            "results_dir": str(RESULTS_BASE / "results/ablation/ablation_heads"),
            "output_dir": str(SCRIPT_DIR / "analysis/ablation_full"),
            "lstm_dirs": [
                str(RESULTS_BASE / "results/lstm_s0_2layers_maskconcat/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
                str(RESULTS_BASE / "results/lstm_s1_2layers_maskconcat/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
                str(RESULTS_BASE / "results/lstm_s2_2layers_maskconcat/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
            ]
        }


# Parse arguments and set paths
args = parse_args()
paths = get_dataset_paths(args.dataset)
RESULTS_DIR = paths["results_dir"]
OUTPUT_DIR = paths["output_dir"]
LSTM_DIRS = paths["lstm_dirs"]


# ---------------------------- DATA BUILDING UTILS -----------------------------

def _extract_seed_from_path(p: Path, fallback: int) -> int:
    """Extract seed ID from path using regex pattern _s(\\d+), fallback to provided value."""
    m = re.search(r"_s(\d+)", str(p))
    return int(m.group(1)) if m else fallback

def build_transformer_fold_table(results_dir: str) -> pd.DataFrame:
    """
    Return one row per (config, seed, fold) with metrics, then we can average across seeds per fold.
    Columns: [model_dim, num_layers, learning_rate, seed, fold, TSS, AUC, F1, HSS, MCC]
    """
    rows = []
    for run_dir in Path(results_dir).glob("TRANSFORMER_ATTENTION_baseline_*"):
        if not run_dir.is_dir():
            continue
        rn = run_dir.name
        try:
            dim = int(rn.split("dim", 1)[1].split("_", 1)[0])
            L   = int(rn.split("_layers", 1)[1].split("_heads", 1)[0])
            heads = int(rn.split("_heads", 1)[1].split("_lr", 1)[0])
            lr  = float(rn.split("_lr", 1)[1].split("_s", 1)[0])
            sd  = int(rn.split("_s", 1)[1])
        except Exception:
            continue

        jf = run_dir / "metrics" / "M+_metrics_transformer.json"
        if not jf.exists():
            continue

        try:
            data = json.load(open(jf, "r"))
            folds = data.get("24h", {}).get("folds", [])
            for fi, fd in enumerate(folds):
                vm = fd.get("val_metrics_best_epoch", {})
                rows.append({
                    "model_dim": dim,
                    "num_layers": L,
                    "num_heads": heads,
                    "learning_rate": lr,
                    "seed": sd,
                    "fold": fi,
                    "TSS": vm.get("TSS", 0.0),
                    "AUC": vm.get("AUC", 0.0),
                    "F1" : vm.get("F1", 0.0),
                    "HSS": vm.get("HSS", 0.0),
                    "MCC": vm.get("MCC", 0.0),
                })
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Average across seeds per (config, fold) - include num_heads to preserve attention head configurations
    grp = ["model_dim", "num_layers", "num_heads", "learning_rate", "fold"]
    df_fold = df.groupby(grp, as_index=False).mean(numeric_only=True)
    return df_fold


def build_lstm_fold_table(lstm_dirs: list[str]) -> pd.DataFrame:
    """
    Build LSTM baseline fold table averaged across seeds per fold.
    Columns: [fold, TSS, AUC, F1, HSS, MCC]
    """
    rows = []
    for seed, d in enumerate(lstm_dirs):
        jf = Path(d) / "metrics" / "M+_metrics_transformer.json"
        if not jf.exists():
            alt = Path(d) / "metrics" / "M+_metrics_lstm.json"
            jf = alt if alt.exists() else jf
        if not jf.exists():
            continue

        try:
            data = json.load(open(jf, "r"))
            for fi, fd in enumerate(data.get("24h", {}).get("folds", [])):
                vm = fd.get("val_metrics_best_epoch", {})
                rows.append({
                    "seed": seed,
                    "fold": fi,
                    "TSS": vm.get("TSS", 0.0),
                    "AUC": vm.get("AUC", 0.0),
                    "F1" : vm.get("F1", 0.0),
                    "HSS": vm.get("HSS", 0.0),
                    "MCC": vm.get("MCC", 0.0),
                })
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df.groupby("fold", as_index=False).mean(numeric_only=True)


def build_transformer_seedfold_table(results_dir: str) -> pd.DataFrame:
    """
    One row per (config, seed, fold) with raw fold metrics (no seed averaging).
    Columns: [model_dim, num_layers, num_heads, learning_rate, seed, fold, TSS, AUC, F1, HSS, MCC]
    """
    rows = []
    for run_dir in Path(results_dir).glob("TRANSFORMER_ATTENTION_baseline_*"):
        if not run_dir.is_dir():
            continue
        rn = run_dir.name
        try:
            dim = int(rn.split("dim", 1)[1].split("_", 1)[0])
            L   = int(rn.split("_layers", 1)[1].split("_heads", 1)[0])
            heads = int(rn.split("_heads", 1)[1].split("_lr", 1)[0])
            lr  = float(rn.split("_lr", 1)[1].split("_s", 1)[0])
            sd  = int(rn.split("_s", 1)[1])
        except Exception:
            continue

        jf = run_dir / "metrics" / "M+_metrics_transformer.json"
        if not jf.exists():
            continue

        try:
            data = json.load(open(jf, "r"))
            folds = data.get("24h", {}).get("folds", [])
            for fi, fd in enumerate(folds):
                vm = fd.get("val_metrics_best_epoch", {})
                rows.append({
                    "model_dim": dim, "num_layers": L, "num_heads": heads, "learning_rate": lr,
                    "seed": sd, "fold": fi,
                    "TSS": vm.get("TSS", 0.0),
                    "AUC": vm.get("AUC", 0.0),
                    "F1" : vm.get("F1", 0.0),
                    "HSS": vm.get("HSS", 0.0),
                    "MCC": vm.get("MCC", 0.0),
                })
        except Exception:
            continue

    return pd.DataFrame(rows)


def build_lstm_seedfold_table(lstm_dirs: list[str]) -> pd.DataFrame:
    """
    One row per (seed, fold) for LSTM baseline.
    Columns: [seed, fold, TSS, AUC, F1, HSS, MCC]
    """
    rows = []
    for i, d in enumerate(lstm_dirs):
        seed = _extract_seed_from_path(Path(d), fallback=i)
        jf = Path(d) / "metrics" / "M+_metrics_transformer.json"
        if not jf.exists():
            alt = Path(d) / "metrics" / "M+_metrics_lstm.json"
            jf = alt if alt.exists() else jf
        if not jf.exists():
            continue

        try:
            data = json.load(open(jf, "r"))
            for fi, fd in enumerate(data.get("24h", {}).get("folds", [])):
                vm = fd.get("val_metrics_best_epoch", {})
                rows.append({
                    "seed": seed, "fold": fi,
                    "TSS": vm.get("TSS", 0.0),
                    "AUC": vm.get("AUC", 0.0),
                    "F1" : vm.get("F1", 0.0),
                    "HSS": vm.get("HSS", 0.0),
                    "MCC": vm.get("MCC", 0.0),
                })
        except Exception:
            continue

    return pd.DataFrame(rows)


def summarise_configs_over_folds(df_fold: pd.DataFrame, metric: str = "TSS") -> pd.DataFrame:
    """
    Seed-averaged per fold is already in df_fold; now aggregate across folds.
    Returns per-config mean, std, se, 95% t-CI across folds.
    """
    def _summ(g):
        v = g[metric].values
        K = len(v)
        mu = np.mean(v)
        sd = np.std(v, ddof=1) if K > 1 else 0.0
        se = sd / np.sqrt(K) if K > 0 else 0.0
        t975 = stats.t.ppf(0.975, df=K-1) if K > 1 else 0.0
        return pd.Series({
            f"{metric}_mean": mu,
            f"{metric}_std": sd,
            f"{metric}_se": se,
            f"{metric}_ci95_lo": mu - t975 * se,
            f"{metric}_ci95_hi": mu + t975 * se,
            "fold_count": K,
        })

    cfg = ["model_dim", "num_layers", "num_heads", "learning_rate"]
    out = df_fold.groupby(cfg, as_index=False).apply(_summ, include_groups=False)
    return out.sort_values(f"{metric}_mean", ascending=False).reset_index(drop=True)


# --------------------------- PAIRED STATS & TESTS ----------------------------

def paired_standard_improvement_vs_baseline(df_cfg_fold: pd.DataFrame,
                                           df_base_fold: pd.DataFrame,
                                           metric: str) -> dict:
    """
    Compute standard % improvement vs baseline (not symmetrized).
    Returns mean, std, and fold-level values.
    """
    # Merge on fold
    merged = pd.merge(df_cfg_fold, df_base_fold, on="fold", suffixes=("_tf", "_lstm"))
    
    # Standard % improvement: 100 * (tf - lstm) / lstm
    tf_vals = merged[f"{metric}_tf"].values
    lstm_vals = merged[f"{metric}_lstm"].values
    
    # Avoid division by zero
    eps = 1e-6
    lstm_vals = np.maximum(lstm_vals, eps)
    
    improvements = 100 * (tf_vals - lstm_vals) / lstm_vals
    
    return {
        "mean": float(np.mean(improvements)),
        "std": float(np.std(improvements)),
        "fold_values": improvements,
        "fold_ids": merged["fold"].values,
    }


def compute_absolute_performance(df_cfg_fold: pd.DataFrame, metric: str) -> dict:
    """
    Compute absolute performance metrics for a configuration.
    Returns mean, std, and fold-level values.
    """
    values = df_cfg_fold[metric].values
    
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "fold_values": values,
        "fold_ids": df_cfg_fold["fold"].values,
    }


def paired_sym_improvement_vs_baseline(df_cfg_fold: pd.DataFrame,
                                       df_base_fold: pd.DataFrame,
                                       metric: str) -> dict:
    """
    Compute per-fold symmetrized % change, plus mean, 95% t-CI, SE.
    Returns also per-fold values and fold IDs (for plotting dots).
    """
    eps = 1e-6
    merged = pd.merge(df_cfg_fold[["fold", metric]],
                      df_base_fold[["fold", metric]],
                      on="fold", suffixes=("_cfg", "_base"))
    if merged.empty:
        raise ValueError("No overlapping folds for paired comparison.")
    
    # Warn if denominators are very small
    denom = merged[f"{metric}_cfg"] + merged[f"{metric}_base"]
    if (denom.abs() < 1e-6).any():
        print(f"[WARN] Very small {metric} sum for sym% denominator; results may be unstable.")
    
    v = 200.0 * (merged[f"{metric}_cfg"] - merged[f"{metric}_base"]) / (denom + eps)
    K = len(v)
    mu = v.mean()
    sd = v.std(ddof=1) if K > 1 else 0.0
    se = sd / np.sqrt(K) if K > 0 else 0.0
    t975 = stats.t.ppf(0.975, df=K-1) if K > 1 else 0.0
    return {
        "mean": float(mu),
        "ci95_lower": float(mu - t975 * se),
        "ci95_upper": float(mu + t975 * se),
        "se": float(se),
        "fold_values": v.values.astype(float),
        "fold_ids": merged["fold"].astype(int).values,
    }


def paired_absolute_delta_vs_baseline(df_cfg_fold: pd.DataFrame,
                                      df_base_fold: pd.DataFrame,
                                      metric: str) -> dict:
    """
    Compute per-fold absolute delta (cfg - baseline), plus mean and SD across folds.
    Returns: mean, sd, fold_values (the per-fold deltas) and fold_ids.
    """
    merged = pd.merge(df_cfg_fold[["fold", metric]],
                      df_base_fold[["fold", metric]],
                      on="fold", suffixes=("_cfg", "_base"))
    if merged.empty:
        raise ValueError("No overlapping folds for paired comparison.")
    d = merged[f"{metric}_cfg"] - merged[f"{metric}_base"]
    mu = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    return {
        "mean": mu,
        "sd": sd,
        "fold_values": d.values.astype(float),
        "fold_ids": merged["fold"].astype(int).values,
    }


def exact_permutation_test_signflip(fold_values: np.ndarray,
                                    alternative: str = "two-sided") -> float:
    """
    Exact paired sign-flip permutation test on the mean of fold_values.
    alternative: 'two-sided' | 'greater' | 'less'
    """
    from itertools import product
    v = np.asarray(fold_values, dtype=float)
    obs = v.mean()
    N = 2 ** len(v)
    null_means = np.fromiter(
        (np.mean(v * np.array(s)) for s in product([-1, 1], repeat=len(v))),
        dtype=float, count=N
    )
    if alternative == "greater":
        k = (null_means >= obs).sum()
    elif alternative == "less":
        k = (null_means <= obs).sum()
    else:
        k = (np.abs(null_means) >= abs(obs)).sum()
    return (k + 1) / (N + 1)


def seedwise_signflip_pvalue(seed_values: np.ndarray, alternative: str = "greater") -> float:
    """
    Exact sign-flip permutation test on seed-wise percentage improvements.
    alternative: 'two-sided' | 'greater' | 'less'
    """
    from itertools import product
    v = np.asarray(seed_values, dtype=float)
    if v.size == 0:
        return float("nan")
    obs = v.mean()
    N = 2 ** len(v)
    null_means = np.fromiter(
        (np.mean(v * np.array(s)) for s in product([-1, 1], repeat=len(v))),
        dtype=float, count=N
    )
    if alternative == "greater":
        k = (null_means >= obs).sum()
    elif alternative == "less":
        k = (null_means <= obs).sum()
    else:
        k = (np.abs(null_means) >= abs(obs)).sum()
    return (k + 1) / (N + 1)


def seedwise_pct_improvement(df_tf_seedfold: pd.DataFrame,
                             df_lstm_seedfold: pd.DataFrame,
                             cfg: tuple,
                             metric: str,
                             eps: float = 1e-6) -> dict:
    """
    For one config (model_dim, num_layers, num_heads, learning_rate):
      - average metric across folds per seed for TF and LSTM
      - align common seeds
      - compute 100 * (TF_seed - LSTM_seed) / (LSTM_seed + eps) per seed
      - return mean, t-based 95% CI across seeds + the seed-level values
    """
    if len(cfg) == 4:
        dim, L, heads, lr = cfg
        # TF: fold->seed mean per config (safer float matching for lr)
        m = (
            (df_tf_seedfold.model_dim == dim) &
            (df_tf_seedfold.num_layers == L) &
            (df_tf_seedfold.num_heads == heads) &
            (np.isclose(df_tf_seedfold.learning_rate, lr))
        )
    else:
        # Backward compatibility for 3-tuple
        dim, L, lr = cfg
        m = (
            (df_tf_seedfold.model_dim == dim) &
            (df_tf_seedfold.num_layers == L) &
            (np.isclose(df_tf_seedfold.learning_rate, lr))
        )
    tf_seed = (
        df_tf_seedfold.loc[m]
        .groupby("seed", as_index=False)[metric].mean()
        .rename(columns={metric: f"{metric}_tf"})
    )

    # LSTM: fold->seed mean
    lstm_seed = df_lstm_seedfold.groupby("seed", as_index=False)[metric].mean() \
                                .rename(columns={metric: f"{metric}_lstm"})

    merged = pd.merge(tf_seed, lstm_seed, on="seed")
    if merged.empty:
        raise ValueError("No overlapping seeds between TF config and LSTM baseline.")

    pct = 100.0 * (merged[f"{metric}_tf"] - merged[f"{metric}_lstm"]) / (merged[f"{metric}_lstm"] + eps)
    S = len(pct)
    mu = float(pct.mean())
    sd = float(pct.std(ddof=1)) if S > 1 else 0.0
    se = sd / np.sqrt(S) if S > 0 else 0.0
    t975 = stats.t.ppf(0.975, df=S-1) if S > 1 else 0.0

    return {
        "mean": mu,
        "ci95_lower": float(mu - t975 * se),
        "ci95_upper": float(mu + t975 * se),
        "seed_values": pct.values.astype(float),
        "seed_ids": merged["seed"].astype(int).values,
        "n_seeds": S,
    }


# --------------------------------- PLOTTING ----------------------------------

def plot_capacity_optimization_four_panels(df_fold: pd.DataFrame,
                                            output_dir: str,
                                            filename: str = "capacity_optimization_4panels.png") -> None:
    """
    Create a 4-panel figure to inspect capacity optimization:
      (A) TSS vs model_dim
      (B) TSS vs num_layers
      (C) TSS vs num_heads
      (D) TSS vs learning_rate (categorical)
    Uses seed-averaged, per-fold data; shows boxplots (with means) + jittered fold dots.
    """
    if df_fold.empty:
        return
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 4, figsize=(24, 5), sharey=True)
    rng = np.random.default_rng(123)

    # Panel A: model_dim
    ax = axes[0]
    dims = sorted(df_fold["model_dim"].unique())
    data_dim = [df_fold.loc[df_fold.model_dim == d, "TSS"].values for d in dims]
    ax.boxplot(
        data_dim, tick_labels=[str(d) for d in dims],
        showmeans=True,
        meanprops={"marker": "D", "markeredgecolor": "black", "markerfacecolor": "black", "markersize": 4},
        patch_artist=True
    )
    for i, y in enumerate(data_dim, start=1):
        jitter = (np.random.random(len(y)) - 0.5) * 0.20
        ax.scatter(np.full_like(y, i, dtype=float) + jitter, y, s=18, alpha=0.6)
    ax.set_title("TSS by Model Dimension")
    ax.set_xlabel("model_dim")
    ax.set_ylabel("TSS")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel B: num_layers
    ax = axes[1]
    layers = sorted(df_fold["num_layers"].unique())
    data_layers = [df_fold.loc[df_fold.num_layers == L, "TSS"].values for L in layers]
    ax.boxplot(
        data_layers, tick_labels=[str(L) for L in layers],
        showmeans=True,
        meanprops={"marker": "D", "markeredgecolor": "black", "markerfacecolor": "black", "markersize": 4},
        patch_artist=True
    )
    for i, y in enumerate(data_layers, start=1):
        jitter = (np.random.random(len(y)) - 0.5) * 0.20
        ax.scatter(np.full_like(y, i, dtype=float) + jitter, y, s=18, alpha=0.6)
    ax.set_title("TSS by Number of Layers")
    ax.set_xlabel("num_layers")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel C: num_heads
    ax = axes[2]
    heads = sorted(df_fold["num_heads"].unique())
    data_heads = [df_fold.loc[df_fold.num_heads == h, "TSS"].values for h in heads]
    ax.boxplot(
        data_heads, tick_labels=[str(h) for h in heads],
        showmeans=True,
        meanprops={"marker": "D", "markeredgecolor": "black", "markerfacecolor": "black", "markersize": 4},
        patch_artist=True
    )
    for i, y in enumerate(data_heads, start=1):
        jitter = (np.random.random(len(y)) - 0.5) * 0.20
        ax.scatter(np.full_like(y, i, dtype=float) + jitter, y, s=18, alpha=0.6)
    ax.set_title("TSS by Number of Attention Heads")
    ax.set_xlabel("num_heads")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel D: learning_rate (categorical)
    ax = axes[3]
    lrs = sorted(df_fold["learning_rate"].unique())
    data_lr = [df_fold.loc[np.isclose(df_fold.learning_rate, lr), "TSS"].values for lr in lrs]
    lr_labels = [f"{lr:.0e}" for lr in lrs]
    ax.boxplot(
        data_lr, tick_labels=lr_labels,
        showmeans=True,
        meanprops={"marker": "D", "markeredgecolor": "black", "markerfacecolor": "black", "markersize": 4},
        patch_artist=True
    )
    for i, y in enumerate(data_lr, start=1):
        jitter = (np.random.random(len(y)) - 0.5) * 0.20
        ax.scatter(np.full_like(y, i, dtype=float) + jitter, y, s=18, alpha=0.6)
    ax.set_title("TSS by Learning Rate")
    ax.set_xlabel("learning_rate")
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    outpath = os.path.join(output_dir, filename)
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {outpath}")


def _plot_metric_with_dots(rows: list[dict], metric: str, outfile: str, baseline_label: str):
    """
    rows: list of dicts with keys:
      - label (str), mean (float), ci_lo (float), ci_hi (float),
        fold_values (np.ndarray), p_perm (float)
    Saves a single figure.
    """
    rows = sorted(rows, key=lambda d: d["mean"], reverse=True)

    means = np.array([d["mean"] for d in rows])
    ci_lo = np.array([d["ci_lo"] for d in rows])
    ci_hi = np.array([d["ci_hi"] for d in rows])
    labels = [d["label"] for d in rows]
    includes_zero = (ci_lo <= 0) & (ci_hi >= 0)

    yerr = np.vstack([means - ci_lo, ci_hi - means])
    x = np.arange(len(rows))

    fill = np.where(includes_zero, "#c7c7c7", "#1f77b4")
    edge = np.where(includes_zero, "#888888", "#1b3552")

    plt.figure(figsize=(max(16, 0.7 * len(rows)), 8))
    plt.bar(x, means, yerr=yerr, capsize=4, linewidth=1.2,
            edgecolor=edge, color=fill, alpha=0.95)

    rng = np.random.default_rng(123)
    for i, d in enumerate(rows):
        vals = np.asarray(d["fold_values"], float)
        jitter = (rng.random(len(vals)) - 0.5) * 0.15
        plt.scatter(np.full_like(vals, i, dtype=float) + jitter, vals,
                    s=26, alpha=0.8, zorder=3, color="#d62728")

    plt.axhline(0, color="red", lw=1.5, ls="--", alpha=0.8, label=f"{baseline_label} (0%)")
    plt.ylabel(f"{metric} improvement vs baseline (%)")
    plt.xlabel("Configuration")
    plt.title(f"Fold-paired sym. % change (mean ± 95% CI) with per-fold values — {metric}")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()

    for i, d in enumerate(rows):
        y_top = ci_hi[i]
        plt.text(i, y_top + 0.1, f"p_perm={d['p_perm']:.5f}",
                 ha="center", va="bottom", fontsize=8, color="#d62728", fontweight="bold")

    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def _plot_absolute_delta_with_sd(rows: list[dict], metric: str, outfile: str, baseline_label: str):
    """
    rows: list of dicts with keys:
      - label (str), mean (float), sd (float), fold_values (np.ndarray)
    Barplot of absolute delta mean with SD error bars and per-fold dots.
    """
    rows = sorted(rows, key=lambda d: d["mean"], reverse=True)

    means = np.array([d["mean"] for d in rows])
    sds   = np.array([d["sd"]   for d in rows])
    labels = [d["label"] for d in rows]

    x = np.arange(len(rows))
    yerr = sds

    plt.figure(figsize=(max(16, 0.7 * len(rows)), 8))
    plt.bar(x, means, yerr=yerr, capsize=4, linewidth=1.2,
            edgecolor="#1b3552", color="#1f77b4", alpha=0.95)

    rng = np.random.default_rng(123)
    for i, d in enumerate(rows):
        vals = np.asarray(d["fold_values"], float)
        jitter = (rng.random(len(vals)) - 0.5) * 0.15
        plt.scatter(np.full_like(vals, i, dtype=float) + jitter, vals,
                    s=26, alpha=0.8, zorder=3, color="#d62728")

    plt.axhline(0, color="red", lw=1.5, ls="--", alpha=0.8, label=f"{baseline_label} (Δ=0)")
    plt.ylabel(f"Absolute Δ{metric} vs baseline")
    plt.xlabel("Configuration")
    plt.title(f"Fold-paired absolute delta (mean ± SD) with per-fold values — {metric}")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def _plot_standard_pct_improvement(rows: list[dict], metric: str, outfile: str, baseline_label: str):
    """
    Plot standard % improvement with error bars showing std dev across folds.
    rows: list of dicts with keys:
      - label (str), mean (float), std (float), fold_values (np.ndarray)
    """
    rows = sorted(rows, key=lambda d: d["mean"], reverse=True)
    
    means = np.array([d["mean"] for d in rows])
    stds = np.array([d["std"] for d in rows])
    labels = [d["label"] for d in rows]
    
    x = np.arange(len(rows))
    
    fig, ax = plt.subplots(figsize=(max(16, 0.7 * len(rows)), 8))
    
    # Determine colors based on dataset type (inferred from output directory)
    if "ablation_filtered" in outfile:
        # Filtered dataset - light blue
        bar_color = "#87CEEB"  # Light blue
        edge_color = "#4682B4"  # Steel blue
        dot_color = "#4169E1"  # Royal blue
    else:
        # Full dataset - orange
        bar_color = "#FF8C00"  # Orange
        edge_color = "#FF4500"  # Red orange
        dot_color = "#FF6347"  # Tomato
    
    bars = ax.bar(x, means, yerr=stds, capsize=8, 
                  color=bar_color, edgecolor=edge_color, alpha=0.8, linewidth=1.5)
    
    # Add fold-level dots
    for i, row in enumerate(rows):
        fold_vals = row["fold_values"]
        jitter = np.random.normal(0, 0.1, len(fold_vals))
        ax.scatter(np.full(len(fold_vals), i) + jitter, fold_vals, 
                  s=40, alpha=0.7, color=dot_color, zorder=3)
    
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.7, linewidth=2)
    ax.set_ylabel(f"{metric} Improvement (%)", fontweight='bold')
    dataset_suffix = " (Filtered dataset)" if "ablation_filtered" in outfile else " (Full dataset)"
    ax.set_title(f"{metric} Improvement vs {baseline_label}{dataset_suffix}", fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + std + 1,
                f'{mean:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def _plot_standard_pct_improvement_minimal(rows: list[dict], metric: str, outfile: str, baseline_label: str):
    """
    Plot standard % improvement with minimal styling - no box, worst to best order.
    rows: list of dicts with keys:
      - label (str), mean (float), std (float), fold_values (np.ndarray)
    """
    # Sort from worst to best (ascending order)
    rows = sorted(rows, key=lambda d: d["mean"], reverse=False)
    
    means = np.array([d["mean"] for d in rows])
    stds = np.array([d["std"] for d in rows])
    labels = [d["label"] for d in rows]
    
    x = np.arange(len(rows))
    
    fig, ax = plt.subplots(figsize=(max(16, 0.7 * len(rows)), 8))
    
    # Determine colors based on dataset type (inferred from output directory)
    if "ablation_filtered" in outfile:
        # Filtered dataset - light blue
        bar_color = "#87CEEB"  # Light blue
        edge_color = "#4682B4"  # Steel blue
        dot_color = "#4169E1"  # Royal blue
    else:
        # Full dataset - orange
        bar_color = "#FF8C00"  # Orange
        edge_color = "#FF4500"  # Red orange
        dot_color = "#FF6347"  # Tomato
    
    bars = ax.bar(x, means, yerr=stds, capsize=8, 
                  color=bar_color, edgecolor=edge_color, alpha=0.8, linewidth=1.5)
    
    # Add fold-level dots
    for i, row in enumerate(rows):
        fold_vals = row["fold_values"]
        jitter = np.random.normal(0, 0.1, len(fold_vals))
        ax.scatter(np.full(len(fold_vals), i) + jitter, fold_vals, 
                  s=40, alpha=0.7, color=dot_color, zorder=3)
    
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.7, linewidth=2)
    ax.set_ylabel(f"{metric} Improvement (%)", fontweight='bold')
    dataset_suffix = " (Filtered dataset)" if "ablation_filtered" in outfile else " (Full dataset)"
    ax.set_title(f"{metric} Improvement vs {baseline_label}{dataset_suffix} (Worst to Best)", fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + std + 1,
                f'{mean:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Remove top and right spines for minimal look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Keep only left and bottom spines
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def _plot_standard_pct_improvement_minimal_combined(rows_tss: list[dict], rows_hss: list[dict], outfile: str, baseline_label: str):
    """
    Plot both TSS and HSS improvement with minimal styling - no box, worst to best order.
    Shows both metrics for each configuration using different visual styles.
    """
    # Sort from worst to best (ascending order) based on TSS
    rows_tss = sorted(rows_tss, key=lambda d: d["mean"], reverse=False)
    rows_hss = sorted(rows_hss, key=lambda d: d["mean"], reverse=False)
    
    means_tss = np.array([d["mean"] for d in rows_tss])
    stds_tss = np.array([d["std"] for d in rows_tss])
    means_hss = np.array([d["mean"] for d in rows_hss])
    stds_hss = np.array([d["std"] for d in rows_hss])
    labels = [d["label"] for d in rows_tss]
    
    x = np.arange(len(rows_tss))
    width = 0.35  # Width of bars
    
    fig, ax = plt.subplots(figsize=(max(16, 0.7 * len(rows_tss)), 8))
    
    # Determine colors based on dataset type (inferred from output directory)
    if "ablation_filtered" in outfile:
        # Filtered dataset - light blue
        tss_color = "#87CEEB"  # Light blue
        tss_edge = "#4682B4"   # Steel blue
        hss_color = "#4169E1"  # Darker blue
        hss_edge = "#1E3A8A"   # Dark blue
    else:
        # Full dataset - orange
        tss_color = "#FF8C00"  # Orange
        tss_edge = "#FF4500"   # Red orange
        hss_color = "#CC5500"  # Darker orange
        hss_edge = "#8B2C00"   # Dark orange
    
    # Plot TSS bars
    bars_tss = ax.bar(x - width/2, means_tss, width, yerr=stds_tss, capsize=3, 
                      color=tss_color, edgecolor=tss_edge, alpha=0.8, label="TSS")
    
    # Plot HSS bars
    bars_hss = ax.bar(x + width/2, means_hss, width, yerr=stds_hss, capsize=3, 
                      color=hss_color, edgecolor=hss_edge, alpha=0.8, 
                      label="HSS")
    
    # Add fold-level dots for TSS
    for i, row in enumerate(rows_tss):
        fold_vals = row["fold_values"]
        jitter = np.random.normal(0, 0.05, len(fold_vals))
        ax.scatter(np.full(len(fold_vals), i - width/2) + jitter, fold_vals, 
                  s=25, alpha=0.7, color=tss_edge, zorder=3)
    
    # Add fold-level dots for HSS
    for i, row in enumerate(rows_hss):
        fold_vals = row["fold_values"]
        jitter = np.random.normal(0, 0.05, len(fold_vals))
        ax.scatter(np.full(len(fold_vals), i + width/2) + jitter, fold_vals, 
                  s=25, alpha=0.7, color=hss_edge, zorder=3)
    
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)
    ax.set_ylabel("Improvement (%)")
    dataset_suffix = " (Filtered dataset)" if "ablation_filtered" in outfile else " (Full dataset)"
    ax.set_title(f"TSS and HSS Improvement vs {baseline_label}{dataset_suffix} (Worst to Best)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    
    # Remove top and right spines for minimal look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Keep only left and bottom spines
    ax.spines['left'].set_linewidth(0.8)
    ax.spines['bottom'].set_linewidth(0.8)
    
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def _plot_absolute_performance_with_baseline(rows: list[dict], baseline_data: dict, metric: str, outfile: str):
    """
    Plot absolute performance with LSTM baseline as 10th bar.
    rows: list of dicts with keys:
      - label (str), mean (float), std (float), fold_values (np.ndarray)
    baseline_data: dict with keys:
      - mean (float), std (float), fold_values (np.ndarray)
    """
    # Sort transformer configs by performance
    rows = sorted(rows, key=lambda d: d["mean"], reverse=True)
    
    # Take top 9 transformer configs
    top_9 = rows[:9]
    
    # Prepare data for plotting
    means = np.array([d["mean"] for d in top_9] + [baseline_data["mean"]])
    stds = np.array([d["std"] for d in top_9] + [baseline_data["std"]])
    labels = [d["label"] for d in top_9] + ["LSTM Baseline"]
    
    x = np.arange(len(means))
    
    plt.figure(figsize=(max(16, 0.7 * len(means)), 8))
    
    # Determine colors based on dataset type (inferred from output directory)
    if "ablation_filtered" in outfile:
        # Filtered dataset - light blue
        tf_color = "#87CEEB"  # Light blue
        tf_edge = "#4682B4"   # Steel blue
        tf_dot = "#4169E1"    # Royal blue
    else:
        # Full dataset - orange
        tf_color = "#FF8C00"  # Orange
        tf_edge = "#FF4500"   # Red orange
        tf_dot = "#FF6347"    # Tomato
    
    # LSTM baseline - dark grey
    lstm_color = "#696969"    # Dim grey
    lstm_edge = "#2F2F2F"     # Dark grey
    lstm_dot = "#000000"      # Black
    
    # Plot transformer configs
    bars = plt.bar(x[:-1], means[:-1], yerr=stds[:-1], capsize=5, 
                   color=tf_color, edgecolor=tf_edge, alpha=0.8, label="Transformer")
    
    # Plot LSTM baseline in dark grey
    lstm_bar = plt.bar(x[-1], means[-1], yerr=stds[-1], capsize=5, 
                       color=lstm_color, edgecolor=lstm_edge, alpha=0.8, label="LSTM Baseline")
    
    # Add fold-level dots for transformer configs
    for i, row in enumerate(top_9):
        fold_vals = row["fold_values"]
        jitter = np.random.normal(0, 0.1, len(fold_vals))
        plt.scatter(np.full(len(fold_vals), i) + jitter, fold_vals, 
                   s=30, alpha=0.7, color=tf_dot, zorder=3)
    
    # Add fold-level dots for LSTM baseline
    lstm_fold_vals = baseline_data["fold_values"]
    jitter = np.random.normal(0, 0.1, len(lstm_fold_vals))
    plt.scatter(np.full(len(lstm_fold_vals), len(means)-1) + jitter, lstm_fold_vals, 
               s=30, alpha=0.7, color=lstm_dot, zorder=3)
    
    plt.ylabel(f"{metric} Score")
    plt.title(f"Absolute {metric} Performance (Top 9 Transformer Configs vs LSTM Baseline)")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def make_absolute_performance_plots(df_fold: pd.DataFrame,
                                   lstm_fold: pd.DataFrame,
                                   cfg_sorted: pd.DataFrame,
                                   output_dir: str,
                                   metrics=("TSS", "HSS"),
                                   top_k: int = 9):
    """
    Create absolute performance plots with LSTM baseline as 10th bar.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Select top_k by TSS mean (fold-aggregated)
    topk = cfg_sorted.head(top_k).copy()

    for met in metrics:
        # Prepare transformer config data
        rows_abs = []
        for _, r in topk.iterrows():
            key = f"dim={int(r['model_dim'])}, layers={int(r['num_layers'])}, heads={int(r['num_heads'])}, lr={r['learning_rate']:.0e}"
            df_cfg_fold = df_fold[
                (df_fold.model_dim == r["model_dim"]) &
                (df_fold.num_layers == r["num_layers"]) &
                (df_fold.num_heads == r["num_heads"]) &
                (np.isclose(df_fold.learning_rate, r["learning_rate"]))
            ]
            
            abs_perf = compute_absolute_performance(df_cfg_fold, met)
            rows_abs.append({
                "label": key.replace(", ", "\n"),
                "mean": abs_perf["mean"],
                "std": abs_perf["std"],
                "fold_values": abs_perf["fold_values"]
            })
        
        # Prepare LSTM baseline data
        lstm_abs = compute_absolute_performance(lstm_fold, met)
        baseline_data = {
            "mean": lstm_abs["mean"],
            "std": lstm_abs["std"],
            "fold_values": lstm_abs["fold_values"]
        }
        
        # Create plot
        outfile_abs = os.path.join(output_dir, f"baseline_{met.lower()}_absolute_performance_plot.png")
        _plot_absolute_performance_with_baseline(rows_abs, baseline_data, met, outfile_abs)
        print(f"Saved: {outfile_abs}")


def _plot_seedwise_pct_with_dots(rows: list[dict], metric: str, outfile: str, baseline_label: str):
    """
    rows: list of dicts with keys:
      - label (str), mean (float), ci_lo (float), ci_hi (float), seed_values (np.ndarray)
      - n_seeds (int), p_perm (float) - optional
    """
    rows = sorted(rows, key=lambda d: d["mean"], reverse=True)

    means = np.array([d["mean"] for d in rows])
    ci_lo = np.array([d["ci_lo"] for d in rows])
    ci_hi = np.array([d["ci_hi"] for d in rows])
    labels = [d["label"] for d in rows]
    includes_zero = (ci_lo <= 0) & (ci_hi >= 0)

    yerr = np.vstack([means - ci_lo, ci_hi - means])
    x = np.arange(len(rows))

    fill = np.where(includes_zero, "#c7c7c7", "#1f77b4")
    edge = np.where(includes_zero, "#888888", "#1b3552")

    plt.figure(figsize=(max(16, 0.7 * len(rows)), 8))
    plt.bar(x, means, yerr=yerr, capsize=4, linewidth=1.2,
            edgecolor=edge, color=fill, alpha=0.95)

    rng = np.random.default_rng(42)
    for i, d in enumerate(rows):
        vals = np.asarray(d["seed_values"], float)
        jitter = (rng.random(len(vals)) - 0.5) * 0.15
        plt.scatter(np.full_like(vals, i, dtype=float) + jitter, vals,
                    s=28, alpha=0.85, zorder=3, color="#d62728")

    plt.axhline(0, color="red", lw=1.5, ls="--", alpha=0.8, label=f"{baseline_label} (0%)")
    plt.ylabel(f"{metric} improvement vs baseline (%)")
    plt.xlabel("Configuration")
    plt.title(f"Seed-wise % improvement (mean ± 95% CI) with per-seed dots — {metric}")
    plt.xticks(x, labels, rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()

    # Annotate with sample size and p-values
    for i, d in enumerate(rows):
        y_top = ci_hi[i]
        txt = f"S={d.get('n_seeds', np.nan)}"
        if "p_perm" in d and d["p_perm"] == d["p_perm"]:
            txt += f"\n p_perm={d['p_perm']:.5f}"
        plt.text(i, y_top + 0.1, txt, ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()


def make_paired_plots_for_metrics(df_fold: pd.DataFrame,
                                  lstm_fold: pd.DataFrame,
                                  cfg_sorted: pd.DataFrame,
                                  output_dir: str,
                                  metrics=("TSS", "HSS"),
                                  top_k: int = 10):
    """
    For the top_k configs by TSS (fold-aggregated), build paired stats vs LSTM and
    create:
      - sym% improvement plots (mean ± 95% t-CI, with p_perm)
      - absolute delta plots (mean ± SD)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Select top_k by TSS mean (fold-aggregated)
    topk = cfg_sorted.head(top_k).copy()

    paired = {}  # key -> metric -> dict of stats
    for _, r in topk.iterrows():
        # Now each row in topk includes num_heads, so we can use it directly
        key = f"dim={int(r['model_dim'])}, layers={int(r['num_layers'])}, heads={int(r['num_heads'])}, lr={r['learning_rate']:.0e}"
        df_cfg_fold = df_fold[
            (df_fold.model_dim == r["model_dim"]) &
            (df_fold.num_layers == r["num_layers"]) &
            (df_fold.num_heads == r["num_heads"]) &
            (np.isclose(df_fold.learning_rate, r["learning_rate"]))
        ]

        paired[key] = {}
        for met in metrics:
            s_pct = paired_sym_improvement_vs_baseline(df_cfg_fold[["fold", met]], lstm_fold[["fold", met]], metric=met)
            s_pct["p_perm"] = exact_permutation_test_signflip(s_pct["fold_values"], alternative="greater")
            paired[key][met] = s_pct

            s_std = paired_standard_improvement_vs_baseline(df_cfg_fold[["fold", met]], lstm_fold[["fold", met]], metric=met)
            paired[key][f"{met}_std"] = s_std

            s_abs = paired_absolute_delta_vs_baseline(df_cfg_fold[["fold", met]], lstm_fold[["fold", met]], metric=met)
            paired[key][f"{met}_absdelta"] = s_abs

    # Build and save plots for each metric
    rows_std_tss = []
    rows_std_hss = []
    
    for met in metrics:
        # Sym% rows
        rows_pct = []
        for _, r in topk.iterrows():
            key = f"dim={int(r['model_dim'])}, layers={int(r['num_layers'])}, heads={int(r['num_heads'])}, lr={r['learning_rate']:.0e}"
            stats_m = paired[key][met]
            rows_pct.append({
                "label": key.replace(", ", "\n"),
                "mean": stats_m["mean"],
                "ci_lo": stats_m["ci95_lower"],
                "ci_hi": stats_m["ci95_upper"],
                "fold_values": stats_m["fold_values"],
                "fold_ids": stats_m["fold_ids"],     # <-- keep real fold ids
                "p_perm": stats_m["p_perm"],
            })

        uniq_ps = sorted({round(r["p_perm"], 5) for r in rows_pct})
        print(f"[{met}] unique p_perm (rounded 5dp): {uniq_ps}")

        outfile_pct = os.path.join(output_dir, f"baseline_{met.lower()}_paired_plot.png")
        _plot_metric_with_dots(rows_pct, met, outfile_pct, baseline_label="LSTM baseline")

        # Absolute delta rows (mean ± SD)
        rows_abs = []
        for _, r in topk.iterrows():
            key = f"dim={int(r['model_dim'])}, layers={int(r['num_layers'])}, heads={int(r['num_heads'])}, lr={r['learning_rate']:.0e}"
            d = paired[key][f"{met}_absdelta"]
            rows_abs.append({
                "label": key.replace(", ", "\n"),
                "mean": d["mean"],
                "sd": d["sd"],
                "fold_values": d["fold_values"],
                "fold_ids": d["fold_ids"],           # <-- keep real fold ids
            })

        outfile_abs = os.path.join(output_dir, f"baseline_{met.lower()}_absolute_delta_plot.png")
        _plot_absolute_delta_with_sd(rows_abs, met, outfile_abs, baseline_label="LSTM baseline")

        # Standard % improvement plot
        rows_std = []
        for _, r in topk.iterrows():
            key = f"dim={int(r['model_dim'])}, layers={int(r['num_layers'])}, heads={int(r['num_heads'])}, lr={r['learning_rate']:.0e}"
            d = paired[key][f"{met}_std"]
            rows_std.append({
                "label": key.replace(", ", "\n"),
                "mean": d["mean"],
                "std": d["std"],
                "fold_values": d["fold_values"],
                "fold_ids": d["fold_ids"],
            })

        outfile_std = os.path.join(output_dir, f"baseline_{met.lower()}_standard_improvement_plot.png")
        _plot_standard_pct_improvement(rows_std, met, outfile_std, baseline_label="LSTM baseline")
        
        # Also create minimal version
        outfile_std_minimal = os.path.join(output_dir, f"baseline_{met.lower()}_standard_improvement_plot_minimal.png")
        _plot_standard_pct_improvement_minimal(rows_std, met, outfile_std_minimal, baseline_label="LSTM baseline")
        
        # Store for combined plot
        if met == "TSS":
            rows_std_tss = rows_std
        elif met == "HSS":
            rows_std_hss = rows_std

        # Export per-fold values for audit (using real fold IDs)
        audit_rows_pct = []
        for r in rows_pct:
            for fid, fv in zip(r["fold_ids"], r["fold_values"]):
                audit_rows_pct.append({
                    "config": r["label"].replace("\n", ", "),
                    "metric": met,
                    "fold_id": int(fid),             # <-- real id
                    "improvement_pct": float(fv)
                })
        pd.DataFrame(audit_rows_pct).to_csv(
            os.path.join(output_dir, f"paired_improvements_per_fold_{met.lower()}.csv"), index=False
        )

        audit_rows_abs = []
        for r in rows_abs:
            for fid, fv in zip(r["fold_ids"], r["fold_values"]):
                audit_rows_abs.append({
                    "config": r["label"].replace("\n", ", "),
                    "metric": met,
                    "fold_id": int(fid),             # <-- real id
                    "absolute_delta": float(fv)
                })
        pd.DataFrame(audit_rows_abs).to_csv(
            os.path.join(output_dir, f"absolute_delta_per_fold_{met.lower()}.csv"), index=False
        )
    
    # Create combined TSS+HSS minimal plot
    if rows_std_tss and rows_std_hss:
        outfile_combined = os.path.join(output_dir, "baseline_tss_hss_combined_minimal.png")
        _plot_standard_pct_improvement_minimal_combined(rows_std_tss, rows_std_hss, outfile_combined, baseline_label="LSTM baseline")


def make_seedwise_pct_plots(df_tf_seedfold: pd.DataFrame,
                            lstm_seedfold: pd.DataFrame,
                            cfg_sorted: pd.DataFrame,
                            output_dir: str,
                            df_original: pd.DataFrame = None,
                            metrics=("TSS", "HSS"),
                            top_k: int = 10):
    """
    For the top_k configs by TSS (from cfg_sorted), compute seed-wise % improvements
    and plot mean ± 95% CI with per-seed dots. Also export CSV audits.
    """
    os.makedirs(output_dir, exist_ok=True)
    topk = cfg_sorted.head(top_k).copy()

    # Create a mapping from (dim, layers, lr) to heads for label creation
    heads_mapping = {}
    if df_original is not None and 'num_heads' in df_original.columns:
        for _, row in df_original.iterrows():
            key = (int(row['model_dim']), int(row['num_layers']), float(row['learning_rate']))
            if key not in heads_mapping:
                heads_mapping[key] = set()
            heads_mapping[key].add(int(row['num_heads']))
    else:
        # Default fallback - just show heads=1
        heads_mapping = {}

    for met in metrics:
        rows = []
        audit = []  # for CSV

        for _, r in topk.iterrows():
            cfg = (int(r["model_dim"]), int(r["num_layers"]), int(r["num_heads"]), float(r["learning_rate"]))
            key = f"dim={cfg[0]}, layers={cfg[1]}, heads={cfg[2]}, lr={cfg[3]:.0e}"

            s = seedwise_pct_improvement(df_tf_seedfold, lstm_seedfold, cfg, metric=met)
            p_seed = seedwise_signflip_pvalue(s["seed_values"], alternative="greater")
            
            rows.append({
                "label": key.replace(", ", "\n"),
                "mean": s["mean"],
                "ci_lo": s["ci95_lower"],
                "ci_hi": s["ci95_upper"],
                "seed_values": s["seed_values"],
                "n_seeds": s["n_seeds"],
                "p_perm": p_seed,
            })

            for sid, val in zip(s["seed_ids"], s["seed_values"]):
                audit.append({
                    "config": key,
                    "metric": met,
                    "seed": int(sid),
                    "pct_improvement": float(val)
                })

        outfile = os.path.join(output_dir, f"baseline_{met.lower()}_seedwise_pct_plot.png")
        _plot_seedwise_pct_with_dots(rows, met, outfile, baseline_label="LSTM baseline")

        # Export detailed per-seed data
        pd.DataFrame(audit).to_csv(
            os.path.join(output_dir, f"seedwise_pct_improvements_{met.lower()}.csv"),
            index=False
        )

        # Export compact summary table
        summary_rows = [{
            "config": r["label"].replace("\n", ", "),
            "metric": met,
            "mean_pct": float(r["mean"]),
            "ci95_lo": float(r["ci_lo"]),
            "ci95_hi": float(r["ci_hi"]),
            "n_seeds": int(r.get("n_seeds", np.nan)),
            "p_perm": float(r.get("p_perm", np.nan)),
        } for r in rows]

        pd.DataFrame(summary_rows).to_csv(
            os.path.join(output_dir, f"seedwise_pct_summary_{met.lower()}.csv"),
            index=False
        )


def print_final_summary(df_fold: pd.DataFrame, lstm_fold: pd.DataFrame, cfg_sum: pd.DataFrame):
    """
    Print final summary with best Transformer configuration and LSTM baseline performance.
    """
    print("\n" + "="*80)
    print("FINAL PERFORMANCE SUMMARY")
    print("="*80)
    
    # Get best Transformer configuration
    best_tf = cfg_sum.iloc[0]  # Already sorted by TSS_mean
    
    # Get LSTM baseline performance
    lstm_tss = compute_absolute_performance(lstm_fold, "TSS")
    lstm_hss = compute_absolute_performance(lstm_fold, "HSS")
    
    # Get best Transformer performance
    best_tf_fold = df_fold[
        (df_fold.model_dim == best_tf["model_dim"]) &
        (df_fold.num_layers == best_tf["num_layers"]) &
        (df_fold.num_heads == best_tf["num_heads"]) &
        (np.isclose(df_fold.learning_rate, best_tf["learning_rate"]))
    ]
    
    best_tf_tss = compute_absolute_performance(best_tf_fold, "TSS")
    best_tf_hss = compute_absolute_performance(best_tf_fold, "HSS")
    
    print(f"\n🏆 BEST TRANSFORMER CONFIGURATION:")
    print(f"   Model Dim: {int(best_tf['model_dim'])}")
    print(f"   Layers: {int(best_tf['num_layers'])}")
    print(f"   Attention Heads: {int(best_tf['num_heads'])}")
    print(f"   Learning Rate: {best_tf['learning_rate']:.0e}")
    print(f"   TSS: {best_tf_tss['mean']:.4f} ± {best_tf_tss['std']:.4f}")
    print(f"   HSS: {best_tf_hss['mean']:.4f} ± {best_tf_hss['std']:.4f}")
    
    print(f"\n📊 LSTM BASELINE:")
    print(f"   TSS: {lstm_tss['mean']:.4f} ± {lstm_tss['std']:.4f}")
    print(f"   HSS: {lstm_hss['mean']:.4f} ± {lstm_hss['std']:.4f}")
    
    # Calculate improvements
    tss_improvement = ((best_tf_tss['mean'] - lstm_tss['mean']) / lstm_tss['mean']) * 100
    hss_improvement = ((best_tf_hss['mean'] - lstm_hss['mean']) / lstm_hss['mean']) * 100
    
    print(f"\n📈 IMPROVEMENTS:")
    print(f"   TSS: {tss_improvement:+.2f}%")
    print(f"   HSS: {hss_improvement:+.2f}%")
    
    print("="*80)


# ----------------------------------- MAIN ------------------------------------

def main():
    print(f"Analyzing {args.dataset} dataset ablation results...")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"LSTM baseline directories: {LSTM_DIRS}")
    print()
    
    print("Building Transformer fold-level table...")
    df_fold = build_transformer_fold_table(RESULTS_DIR)
    if df_fold.empty:
        print("No Transformer baseline data found.")
        return
    print(f"Fold-table rows: {len(df_fold)}")

    print("Summarising configurations across folds (TSS)...")
    cfg_sum = summarise_configs_over_folds(df_fold, metric="TSS")

    print("Loading LSTM baseline (fold-level, seed-averaged)...")
    lstm_fold = build_lstm_fold_table(LSTM_DIRS)
    if lstm_fold.empty:
        print("No LSTM baseline data found.")
        return

    # --- NEW: seed-level pipeline ---
    print("Building seed-level tables (no seed averaging)...")
    df_tf_seedfold = build_transformer_seedfold_table(RESULTS_DIR)
    df_lstm_seedfold = build_lstm_seedfold_table(LSTM_DIRS)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cfg_sum.to_csv(os.path.join(OUTPUT_DIR, "baseline_configuration_summary.csv"), index=False)
    df_fold.to_csv(os.path.join(OUTPUT_DIR, "baseline_fold_level_seed_averaged.csv"), index=False)

    if df_tf_seedfold.empty or df_lstm_seedfold.empty:
        print("WARNING: Missing data for seed-wise analysis; skipping seed-wise plots.")
    else:
        # Optional: export the raw seed-fold tables for audit
        df_tf_seedfold.to_csv(os.path.join(OUTPUT_DIR, "baseline_transformer_seedfold.csv"), index=False)
        df_lstm_seedfold.to_csv(os.path.join(OUTPUT_DIR, "baseline_lstm_seedfold.csv"), index=False)

        print("Creating SEED-wise % improvement plots (mean ± 95% CI)...")
        make_seedwise_pct_plots(
            df_tf_seedfold, df_lstm_seedfold, cfg_sum,
            OUTPUT_DIR, df_original=df_fold, metrics=("TSS", "HSS"), top_k=5
        )

    print("Creating paired plots for TSS and HSS (sym% and absolute Δ)...")
    make_paired_plots_for_metrics(df_fold, lstm_fold, cfg_sum, OUTPUT_DIR, metrics=("TSS", "HSS"), top_k=5)

    print("Creating absolute performance plots (Top 5 Transformer vs LSTM Baseline)...")
    make_absolute_performance_plots(df_fold, lstm_fold, cfg_sum, OUTPUT_DIR, metrics=("TSS", "HSS"), top_k=5)

    print("Creating capacity optimization 4-panel plot...")
    plot_capacity_optimization_four_panels(df_fold, OUTPUT_DIR, filename="capacity_optimization_4panels.png")

    # Print final summary
    print_final_summary(df_fold, lstm_fold, cfg_sum)

    print("Done.")


if __name__ == "__main__":
    main()