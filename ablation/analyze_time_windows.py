"""
Time Window Ablation Study Analysis
- Extracts best validation epoch TSS scores for each time window
- Compares performance across different time windows (ss, 3h, 6h, 12h, 24h)
- Creates barplots showing absolute performance and improvements
- Analyzes both filtered (17f) and full (22f) datasets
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
    parser = argparse.ArgumentParser(description="Analyze time window ablation results")
    parser.add_argument("--dataset", choices=["filtered", "full"], default="filtered",
                       help="Dataset type: 'filtered' for 17-feature filtered dataset, 'full' for 22-feature original dataset")
    return parser.parse_args()


# ------------------------------- I/O SETTINGS --------------------------------

_BASE_DIR = os.environ.get("SHARP_FLARE_BASE", os.path.dirname(os.path.abspath(__file__)))
RESULTS_BASE = Path(_BASE_DIR)
SCRIPT_DIR = Path(__file__).resolve().parent  # ablation/


def get_dataset_paths(dataset_type):
    """Get the appropriate paths based on dataset type. Results read from sharp_flare_forecasting; output written here."""
    if dataset_type == "filtered":
        return {
            "results_dir": str(RESULTS_BASE / "results/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
            "output_dir": str(SCRIPT_DIR / "analysis/time_windows_filtered"),
            "lstm_dirs": [
                str(RESULTS_BASE / "results/lstm_clean_s0/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
                str(RESULTS_BASE / "results/lstm_clean_s1/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
                str(RESULTS_BASE / "results/lstm_clean_s2/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
            ]
        }
    else:  # full
        return {
            "results_dir": str(RESULTS_BASE / "results/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
            "output_dir": str(SCRIPT_DIR / "analysis/time_windows_full"),
            "lstm_dirs": [
                str(RESULTS_BASE / "results/lstm_s0_2layers_maskconcat/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
                str(RESULTS_BASE / "results/lstm_s1_2layers_maskconcat/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
                str(RESULTS_BASE / "results/lstm_s2_2layers_maskconcat/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"),
            ]
        }


# ------------------------------- DATA LOADING --------------------------------

def load_metrics_file(filepath):
    """Load metrics from JSON file."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None


def extract_time_window_metrics(metrics_data, metric="TSS"):
    """Extract best validation epoch scores for each time window."""
    time_windows = ["ss", "3h", "6h", "12h", "24h"]
    window_metrics = {}
    
    for window in time_windows:
        if window in metrics_data:
            window_data = metrics_data[window]
            fold_scores = []
            
            for fold_data in window_data.get("folds", []):
                # Get best validation epoch metrics
                val_metrics_best = fold_data.get("val_metrics_best_epoch", {})
                score = val_metrics_best.get(metric, None)
                if score is not None:
                    fold_scores.append(score)
            
            if fold_scores:
                window_metrics[window] = {
                    "scores": np.array(fold_scores),
                    "mean": np.mean(fold_scores),
                    "std": np.std(fold_scores),
                    "n_folds": len(fold_scores)
                }
    
    return window_metrics




# ------------------------------- ANALYSIS FUNCTIONS --------------------------------

def compute_absolute_performance(window_metrics, metric="TSS"):
    """Compute absolute performance statistics."""
    scores = window_metrics["scores"]
    return {
        "mean": np.mean(scores),
        "std": np.std(scores),
        "fold_values": scores
    }


def plot_time_window_performance(window_metrics_tss, window_metrics_hss, output_dir, dataset_type):
    """Plot time window performance comparison for both TSS and HSS."""
    time_windows = ["ss", "3h", "6h", "12h", "24h"]
    window_labels = ["Single\nSnapshot", "3-Hour\nWindow", "6-Hour\nWindow", "12-Hour\nWindow", "24-Hour\nWindow"]
    
    # Set colors based on dataset type
    if dataset_type == "filtered":
        tss_color = '#87CEEB'  # Light blue for TSS
        hss_color = '#4169E1'  # Royal blue for HSS (matching attention heads plot)
        tss_dot_color = '#4682B4'  # Steel blue for TSS dots
        hss_dot_color = '#4169E1'  # Royal blue for HSS dots
    else:  # full
        tss_color = '#FF8C00'  # Orange for TSS
        hss_color = '#CC5500'  # Darker orange for HSS (matching attention heads plot)
        tss_dot_color = '#FF8C00'  # Orange for TSS dots
        hss_dot_color = '#CC5500'  # Darker orange for HSS dots
    
    # Create figure with 2 subplots (absolute performance and improvement)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))
    
    # Prepare data for both TSS and HSS
    tss_means = []
    tss_stds = []
    tss_scores = []
    hss_means = []
    hss_stds = []
    hss_scores = []
    
    for window in time_windows:
        # TSS data
        if window in window_metrics_tss:
            data = window_metrics_tss[window]
            tss_means.append(data["mean"])
            tss_stds.append(data["std"])
            tss_scores.append(data["scores"])
        else:
            tss_means.append(0)
            tss_stds.append(0)
            tss_scores.append(np.array([]))
        
        # HSS data
        if window in window_metrics_hss:
            data = window_metrics_hss[window]
            hss_means.append(data["mean"])
            hss_stds.append(data["std"])
            hss_scores.append(data["scores"])
        else:
            hss_means.append(0)
            hss_stds.append(0)
            hss_scores.append(np.array([]))
    
    # Plot 1: Absolute Performance (TSS and HSS side by side)
    x = np.arange(len(time_windows))
    width = 0.35
    
    # TSS bars
    bars1 = ax1.bar(x - width/2, tss_means, width, yerr=tss_stds, 
                    capsize=8, color=tss_color, alpha=0.8, label='TSS',
                    edgecolor='black', linewidth=1.5)
    
    # HSS bars
    bars2 = ax1.bar(x + width/2, hss_means, width, yerr=hss_stds, 
                    capsize=8, color=hss_color, alpha=0.8, label='HSS',
                    edgecolor='black', linewidth=1.5)
    
    # Add fold-level dots for TSS
    for i, scores in enumerate(tss_scores):
        if len(scores) > 0:
            jitter = np.random.normal(0, 0.05, len(scores))
            ax1.scatter(np.full(len(scores), i - width/2) + jitter, scores, 
                       s=30, alpha=0.6, color=tss_dot_color, zorder=3)
    
    # Add fold-level dots for HSS
    for i, scores in enumerate(hss_scores):
        if len(scores) > 0:
            jitter = np.random.normal(0, 0.05, len(scores))
            ax1.scatter(np.full(len(scores), i + width/2) + jitter, scores, 
                       s=30, alpha=0.6, color=hss_dot_color, zorder=3)
    
    ax1.set_xlabel('Time Window', fontweight='bold')
    ax1.set_ylabel('Score', fontweight='bold')
    ax1.set_title(f'Time Window Ablation - Performance ({dataset_type.title()} Dataset)', 
                  fontweight='bold', pad=20)
    ax1.set_xticks(x)
    ax1.set_xticklabels(window_labels)
    ax1.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bars, means, stds in [(bars1, tss_means, tss_stds), (bars2, hss_means, hss_stds)]:
        for bar, mean, std in zip(bars, means, stds):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, height + std + 0.005,
                    f'{mean:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Plot 2: Performance Improvement vs Single Snapshot (excluding ss itself)
    tss_improvements = []
    tss_improvement_stds = []
    hss_improvements = []
    hss_improvement_stds = []
    improvement_labels = []
    
    for window in time_windows:
        if window != "ss":
            # TSS improvements
            if window in window_metrics_tss and "ss" in window_metrics_tss:
                tf_scores = window_metrics_tss[window]["scores"]
                ss_scores = window_metrics_tss["ss"]["scores"]
                min_folds = min(len(tf_scores), len(ss_scores))
                if min_folds > 0:
                    fold_improvements = []
                    for i in range(min_folds):
                        improvement = ((tf_scores[i] - ss_scores[i]) / ss_scores[i]) * 100
                        fold_improvements.append(improvement)
                    tss_improvements.append(np.mean(fold_improvements))
                    tss_improvement_stds.append(np.std(fold_improvements))
                else:
                    tss_improvements.append(0)
                    tss_improvement_stds.append(0)
            else:
                tss_improvements.append(0)
                tss_improvement_stds.append(0)
            
            # HSS improvements
            if window in window_metrics_hss and "ss" in window_metrics_hss:
                tf_scores = window_metrics_hss[window]["scores"]
                ss_scores = window_metrics_hss["ss"]["scores"]
                min_folds = min(len(tf_scores), len(ss_scores))
                if min_folds > 0:
                    fold_improvements = []
                    for i in range(min_folds):
                        improvement = ((tf_scores[i] - ss_scores[i]) / ss_scores[i]) * 100
                        fold_improvements.append(improvement)
                    hss_improvements.append(np.mean(fold_improvements))
                    hss_improvement_stds.append(np.std(fold_improvements))
                else:
                    hss_improvements.append(0)
                    hss_improvement_stds.append(0)
            else:
                hss_improvements.append(0)
                hss_improvement_stds.append(0)
            
            improvement_labels.append(window_labels[time_windows.index(window)])
    
    x_improve = np.arange(len(improvement_labels))
    
    # TSS improvement bars
    bars3 = ax2.bar(x_improve - width/2, tss_improvements, width, yerr=tss_improvement_stds, 
                    capsize=8, color=tss_color, alpha=0.8, label='TSS % Improvement',
                    edgecolor='black', linewidth=1.5)
    
    # HSS improvement bars
    bars4 = ax2.bar(x_improve + width/2, hss_improvements, width, yerr=hss_improvement_stds, 
                    capsize=8, color=hss_color, alpha=0.8, label='HSS % Improvement',
                    edgecolor='black', linewidth=1.5)
    
    ax2.set_xlabel('Time Window', fontweight='bold')
    ax2.set_ylabel('% Improvement vs Single Snapshot', fontweight='bold')
    ax2.set_title(f'Time Window Ablation - Improvement vs Single Snapshot ({dataset_type.title()} Dataset)', 
                  fontweight='bold', pad=20)
    ax2.set_xticks(x_improve)
    ax2.set_xticklabels(improvement_labels)
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.7, linewidth=2)
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
    
    # Add value labels on improvement bars
    for bars, means, stds in [(bars3, tss_improvements, tss_improvement_stds), 
                              (bars4, hss_improvements, hss_improvement_stds)]:
        for bar, mean, std in zip(bars, means, stds):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, height + std + 1,
                    f'{mean:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"time_window_ablation_{dataset_type}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Time window ablation plot saved to: {output_file}")


def plot_individual_metric(window_metrics, metric, output_dir, dataset_type):
    """Plot individual metric (TSS or HSS) performance."""
    time_windows = ["ss", "3h", "6h", "12h", "24h"]
    window_labels = ["Single\nSnapshot", "3-Hour\nWindow", "6-Hour\nWindow", "12-Hour\nWindow", "24-Hour\nWindow"]
    
    # Set colors based on dataset type
    if dataset_type == "filtered":
        color = '#87CEEB' if metric == "TSS" else '#4169E1'  # Light blue for TSS, Royal blue for HSS
        dot_color = '#4682B4' if metric == "TSS" else '#4169E1'  # Steel blue for TSS, Royal blue for HSS
    else:  # full
        color = '#FF8C00' if metric == "TSS" else '#CC5500'  # Orange for TSS, Darker orange for HSS
        dot_color = '#FF8C00' if metric == "TSS" else '#CC5500'  # Orange for TSS, Darker orange for HSS
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Prepare data
    means = []
    stds = []
    scores = []
    
    for window in time_windows:
        if window in window_metrics:
            data = window_metrics[window]
            means.append(data["mean"])
            stds.append(data["std"])
            scores.append(data["scores"])
        else:
            means.append(0)
            stds.append(0)
            scores.append(np.array([]))
    
    # Plot bars
    x = np.arange(len(time_windows))
    bars = ax.bar(x, means, yerr=stds, capsize=8, color=color, alpha=0.8,
                  edgecolor='black', linewidth=1.5)
    
    # Add fold-level dots
    for i, scores_array in enumerate(scores):
        if len(scores_array) > 0:
            jitter = np.random.normal(0, 0.05, len(scores_array))
            ax.scatter(np.full(len(scores_array), i) + jitter, scores_array, 
                      s=40, alpha=0.6, color=dot_color, zorder=3)
    
    # Formatting
    ax.set_xlabel('Time Window', fontweight='bold')
    ax.set_ylabel(f'{metric} Score', fontweight='bold')
    ax.set_title(f'Time Window Ablation - {metric} Performance ({dataset_type.title()} Dataset)', 
                 fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(window_labels)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + std + 0.005,
                f'{mean:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"time_window_ablation_{metric.lower()}_{dataset_type}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Time window {metric} ablation plot saved to: {output_file}")


def print_time_window_summary(window_metrics, dataset_type):
    """Print summary of time window performance."""
    print(f"\n{'='*80}")
    print(f"TIME WINDOW ABLATION SUMMARY - {dataset_type.upper()} DATASET")
    print(f"{'='*80}")
    
    time_windows = ["ss", "3h", "6h", "12h", "24h"]
    window_labels = ["Single Snapshot", "3-Hour Window", "6-Hour Window", "12-Hour Window", "24-Hour Window"]
    
    print(f"\nTRANSFORMER PERFORMANCE BY TIME WINDOW:")
    print("-" * 60)
    
    best_window = None
    best_tss = -1
    
    for i, window in enumerate(time_windows):
        if window in window_metrics:
            data = window_metrics[window]
            print(f"{window_labels[i]:<20}: TSS = {data['mean']:.4f} ± {data['std']:.4f} (n={data['n_folds']})")
            if data['mean'] > best_tss:
                best_tss = data['mean']
                best_window = window_labels[i]
        else:
            print(f"{window_labels[i]:<20}: No data available")
    
    if best_window:
        print(f"\nBEST TIME WINDOW: {best_window} (TSS = {best_tss:.4f})")
    
    # Single snapshot baseline
    if "ss" in window_metrics:
        ss_data = window_metrics["ss"]
        print(f"\nSINGLE SNAPSHOT BASELINE:")
        print(f"   TSS = {ss_data['mean']:.4f} ± {ss_data['std']:.4f} (n={ss_data['n_folds']})")
        
        # Calculate improvements vs single snapshot
        print(f"\nIMPROVEMENTS vs SINGLE SNAPSHOT:")
        for i, window in enumerate(time_windows):
            if window in window_metrics and window != "ss":
                tf_mean = window_metrics[window]['mean']
                improvement = ((tf_mean - ss_data['mean']) / ss_data['mean']) * 100
                print(f"   {window_labels[i]:<20}: {improvement:+.2f}%")
    
    print(f"{'='*80}")


# ------------------------------- MAIN FUNCTION --------------------------------

def main():
    args = parse_args()
    dataset_type = args.dataset
    
    print(f"Analyzing time window ablation results for {dataset_type} dataset...")
    
    # Get paths
    paths = get_dataset_paths(dataset_type)
    results_dir = paths["results_dir"]
    output_dir = paths["output_dir"]
    
    # Load Transformer metrics
    metrics_file = os.path.join(results_dir, "metrics", "M+_metrics_transformer.json")
    if not os.path.exists(metrics_file):
        print(f"Metrics file not found: {metrics_file}")
        return
    
    print(f"Loading metrics from: {metrics_file}")
    metrics_data = load_metrics_file(metrics_file)
    if not metrics_data:
        print("Failed to load metrics data")
        return
    
    # Extract time window metrics for both TSS and HSS
    print("Extracting time window metrics...")
    window_metrics_tss = extract_time_window_metrics(metrics_data, "TSS")
    window_metrics_hss = extract_time_window_metrics(metrics_data, "HSS")
    
    if not window_metrics_tss and not window_metrics_hss:
        print("No time window metrics found")
        return
    
    # Print summary for TSS
    if window_metrics_tss:
        print_time_window_summary(window_metrics_tss, dataset_type)
    
    # Create plots
    print("Generating plots...")
    plot_time_window_performance(window_metrics_tss, window_metrics_hss, output_dir, dataset_type)
    
    # Generate individual metric plots
    if window_metrics_tss:
        plot_individual_metric(window_metrics_tss, "TSS", output_dir, dataset_type)
    if window_metrics_hss:
        plot_individual_metric(window_metrics_hss, "HSS", output_dir, dataset_type)
    
    # Generate TSS-only improvement plots
    if window_metrics_tss:
        plot_tss_improvement_only(window_metrics_tss, output_dir, dataset_type)
    
    print("Analysis complete!")


def plot_tss_improvement_only(window_metrics_tss, output_dir, dataset_type):
    """Plot TSS-only improvement vs Single Snapshot baseline."""
    time_windows = ["ss", "3h", "6h", "12h", "24h"]
    window_labels = ["Single\nSnapshot", "3-Hour\nWindow", "6-Hour\nWindow", "12-Hour\nWindow", "24-Hour\nWindow"]
    
    # Set colors based on dataset type
    if dataset_type == "filtered":
        tss_color = '#87CEEB'  # Light blue for TSS
        tss_dot_color = '#4682B4'  # Steel blue for TSS dots
    else:  # full
        tss_color = '#FF8C00'  # Orange for TSS
        tss_dot_color = '#FF8C00'  # Orange for TSS dots
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Prepare data
    tss_means = []
    tss_stds = []
    tss_scores = []
    
    for window in time_windows:
        if window in window_metrics_tss:
            data = window_metrics_tss[window]
            tss_means.append(data["mean"])
            tss_stds.append(data["std"])
            tss_scores.append(data["scores"])
        else:
            tss_means.append(0)
            tss_stds.append(0)
            tss_scores.append(np.array([]))
    
    # Calculate improvements vs single snapshot (excluding ss itself)
    improvements = []
    improvement_stds = []
    improvement_scores = []
    time_windows_filtered = []
    window_labels_filtered = []
    
    if "ss" in window_metrics_tss and window_metrics_tss["ss"]["mean"] > 0:
        ss_mean = window_metrics_tss["ss"]["mean"]
        ss_scores = window_metrics_tss["ss"]["scores"]
        
        for i, window in enumerate(time_windows):
            if window != "ss" and window in window_metrics_tss:  # Skip single snapshot
                data = window_metrics_tss[window]
                # Calculate percentage improvement
                improvement = ((data["mean"] - ss_mean) / ss_mean) * 100
                improvements.append(improvement)
                
                # Calculate std for improvement using fold-level improvements
                if len(data["scores"]) > 0 and len(ss_scores) > 0:
                    # Calculate improvement for each fold (one-to-one mapping)
                    fold_improvements = []
                    min_len = min(len(data["scores"]), len(ss_scores))
                    for j in range(min_len):
                        if ss_scores[j] > 0:
                            fold_improvement = ((data["scores"][j] - ss_scores[j]) / ss_scores[j]) * 100
                            fold_improvements.append(fold_improvement)
                    improvement_stds.append(np.std(fold_improvements) if fold_improvements else 0)
                    improvement_scores.append(np.array(fold_improvements))
                else:
                    improvement_stds.append(0)
                    improvement_scores.append(np.array([]))
                
                # Add to filtered lists
                time_windows_filtered.append(window)
                window_labels_filtered.append(window_labels[i])
    else:
        # If no single snapshot data, show absolute values (excluding ss)
        for i, window in enumerate(time_windows):
            if window != "ss" and window in window_metrics_tss:
                data = window_metrics_tss[window]
                improvements.append(data["mean"])
                improvement_stds.append(data["std"])
                improvement_scores.append(data["scores"])
                time_windows_filtered.append(window)
                window_labels_filtered.append(window_labels[i])
    
    # Create bars
    x = np.arange(len(time_windows_filtered))
    bars = ax.bar(x, improvements, yerr=improvement_stds, capsize=8, 
                  color=tss_color, alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add fold-level dots
    for i, scores in enumerate(improvement_scores):
        if len(scores) > 0:
            jitter = np.random.normal(0, 0.05, len(scores))
            ax.scatter(np.full(len(scores), i) + jitter, scores, 
                      s=40, alpha=0.6, color=tss_dot_color, zorder=3)
    
    # Add horizontal line at 0% improvement
    ax.axhline(y=0, color='black', linestyle='-', linewidth=2, alpha=0.7)
    
    # Customize plot
    dataset_label = "Full dataset" if dataset_type == "full" else "Filtered dataset"
    ax.set_xlabel('Time Window', fontweight='bold')
    if "ss" in window_metrics_tss and window_metrics_tss["ss"]["mean"] > 0:
        ax.set_ylabel('TSS Improvement (%)', fontweight='bold')
        ax.set_title(f'Time Window Ablation - TSS ({dataset_label})', fontweight='bold', pad=20)
    else:
        ax.set_ylabel('TSS Score', fontweight='bold')
        ax.set_title(f'Time Window Ablation - TSS ({dataset_label})', fontweight='bold', pad=20)
    
    ax.set_xticks(x)
    ax.set_xticklabels(window_labels_filtered)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on top of error bars
    for i, (bar, val, std) in enumerate(zip(bars, improvements, improvement_stds)):
        height = bar.get_height()
        # Position label on top of error bar (bar height + error bar height + small offset)
        label_y = height + std + 1.0  # 1.0% offset above error bar
        ax.text(bar.get_x() + bar.get_width()/2, label_y,
                f'{val:.1f}%' if "ss" in window_metrics_tss and window_metrics_tss["ss"]["mean"] > 0 else f'{val:.3f}',
                ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    
    # Save plot
    if "ss" in window_metrics_tss and window_metrics_tss["ss"]["mean"] > 0:
        output_file = os.path.join(output_dir, f"time_window_ablation_tss_improvement_{dataset_type}.png")
    else:
        output_file = os.path.join(output_dir, f"time_window_ablation_tss_only_{dataset_type}.png")
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"TSS improvement plot saved to: {output_file}")


if __name__ == "__main__":
    main()
