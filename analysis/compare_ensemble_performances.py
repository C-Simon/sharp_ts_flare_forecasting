"""
Compare Ensemble Performances: Full Dataset vs Filtered Dataset
- Loads ensemble results from both datasets
- Compares performance metrics across time windows
- Creates professional comparison plots
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np
import argparse
import seaborn as sns
from pathlib import Path
from sklearn.metrics import confusion_matrix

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


def load_ensemble_results(results_dir):
    """Load ensemble results from a results directory."""
    metrics_file = Path(results_dir) / "metrics" / "M+_ensemble_calibrated_transformer.json"
    
    if not metrics_file.exists():
        print(f"Warning: Ensemble results not found at {metrics_file}")
        return None
    
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    
    return data


def extract_window_metrics(ensemble_data, window):
    """Extract metrics for a specific time window."""
    if not ensemble_data or window not in ensemble_data:
        return None
    
    window_data = ensemble_data[window]
    
    # Look for ensemble strategies
    if 'ensemble_strategies' in window_data:
        strategies = window_data['ensemble_strategies']
        
        # Prefer average_calibrated_probabilities, fallback to average_raw_probabilities
        if 'average_calibrated_probabilities' in strategies:
            return strategies['average_calibrated_probabilities']
        elif 'average_raw_probabilities' in strategies:
            return strategies['average_raw_probabilities']
        
        # Fallback: use any available strategy
        for strategy_name, strategy_data in strategies.items():
            if isinstance(strategy_data, dict) and 'TSS' in strategy_data:
                return strategy_data
    
    return None


def extract_confusion_matrix(ensemble_data, window):
    """Extract confusion matrix for a specific time window."""
    if not ensemble_data or window not in ensemble_data:
        return None
    
    window_data = ensemble_data[window]
    
    # Look for ensemble strategies
    if 'ensemble_strategies' in window_data:
        strategies = window_data['ensemble_strategies']
        
        # Prefer average_calibrated_probabilities, fallback to average_raw_probabilities
        for strategy_name in ['average_calibrated_probabilities', 'average_raw_probabilities', 'majority_vote_calibrated']:
            if strategy_name in strategies:
                strategy_data = strategies[strategy_name]
                if 'confusion_matrix' in strategy_data:
                    return np.array(strategy_data['confusion_matrix'])
        
        # Fallback: use any available strategy with confusion matrix
        for strategy_name, strategy_data in strategies.items():
            if isinstance(strategy_data, dict) and 'confusion_matrix' in strategy_data:
                return np.array(strategy_data['confusion_matrix'])
    
    return None


def create_confusion_matrix_plot(cm, title, save_path, dataset_name="", window="", use_percentages=False, dataset_type="filtered"):
    """Create a professional confusion matrix plot."""
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Choose colors based on dataset type
    if dataset_type == "filtered":
        cmap = 'Blues'
        color = '#3498db'  # Blue for filtered dataset
    else:
        cmap = 'Reds'
        color = '#e74c3c'  # Red for full dataset
    
    # Calculate percentages (vertical normalization - each column sums to 100%)
    cm_percent = cm.astype('float') / cm.sum(axis=0)[np.newaxis, :] * 100
    
    # Prepare data for display
    if use_percentages:
        # Show only percentages
        annot_data = cm_percent
        fmt = '.1f'
        suffix = '%'
    else:
        # Show both raw numbers and percentages
        annot_data = cm
        fmt = 'd'
        suffix = ''
    
    # Create heatmap
    sns.heatmap(annot_data, annot=True, fmt=fmt, cmap=cmap, 
                xticklabels=['No Flare', 'Flare'], 
                yticklabels=['No Flare', 'Flare'],
                ax=ax, cbar_kws={'shrink': 0.8})
    
    # Add percentage annotations if showing raw numbers
    if not use_percentages:
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                text = ax.texts[i * cm.shape[1] + j]
                text.set_text(f'{cm[i, j]}\n({cm_percent[i, j]:.1f}%)')
    
    # Customize plot with shorter title
    short_title = f'Confusion Matrix - {dataset_name}'
    ax.set_title(f'{short_title}\n{window}', fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Label', fontweight='bold')
    ax.set_ylabel('True Label', fontweight='bold')
    
    # No metrics text box for cleaner appearance
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def create_comparison_plot(full_results, clean_results, output_dir, metrics_to_plot=None):
    """Create comparison plot between full and filtered dataset performances."""
    if metrics_to_plot is None:
        metrics_to_plot = ['TSS', 'HSS', 'F1', 'AUC', 'MCC']
    
    time_windows = ['ss', '3h', '6h', '12h', '24h']
    window_labels = {
        'ss': 'Single\nSnapshot',
        '3h': '3-Hour\nWindow', 
        '6h': '6-Hour\nWindow',
        '12h': '12-Hour\nWindow',
        '24h': '24-Hour\nWindow'
    }
    
    # Extract data for each window and metric
    full_data = {}
    clean_data = {}
    
    for window in time_windows:
        full_metrics = extract_window_metrics(full_results, window)
        clean_metrics = extract_window_metrics(clean_results, window)
        
        if full_metrics and clean_metrics:
            full_data[window] = full_metrics
            clean_data[window] = clean_metrics
    
    if not full_data or not clean_data:
        print("No valid data found for comparison")
        return
    
    # Create subplots for each metric
    n_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6*n_metrics, 8))
    if n_metrics == 1:
        axes = [axes]
    
    colors = {'filtered': '#3498db', 'full': '#e74c3c'}
    
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        
        full_values = []
        clean_values = []
        
        for window in time_windows:
            if window in full_data and window in clean_data:
                full_val = full_data[window].get(metric, 0.0)
                clean_val = clean_data[window].get(metric, 0.0)
                full_values.append(full_val)
                clean_values.append(clean_val)
            else:
                full_values.append(0.0)
                clean_values.append(0.0)
        
        x = np.arange(len(time_windows)) * 1.8  # Add more space between bars
        width = 0.7
        
        # Create bars with solid colors and better styling
        bars1 = ax.bar(x - width/2, clean_values, width, label='Filtered Dataset', 
                       color=colors['filtered'], alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, full_values, width, label='Full Dataset', 
                       color=colors['full'], alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax.set_xlabel('Time Window', fontweight='bold')
        ax.set_ylabel(f'{metric} Score', fontweight='bold')
        ax.set_title(f'{metric} Performance Comparison', fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels([window_labels.get(w, w) for w in time_windows])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars with better styling
        for bar, val in zip(bars1, clean_values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                       f'{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
        
        for bar, val in zip(bars2, full_values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, 
                       f'{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Create a single legend for all subplots at the bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.05), 
               ncol=2, frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)  # Make room for the legend
    
    # Save plot
    os.makedirs(output_dir, exist_ok=True)
    metrics_str = '_'.join(metrics_to_plot)
    output_file = os.path.join(output_dir, f"ensemble_performance_comparison_{metrics_str.lower()}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Ensemble performance comparison plot saved to: {output_file}")


def generate_confusion_matrices(full_results, clean_results, output_dir):
    """Generate confusion matrices for both datasets across all time windows."""
    print("Generating confusion matrices...")
    
    time_windows = ['ss', '3h', '6h', '12h', '24h']
    window_labels = {
        'ss': 'Single Snapshot',
        '3h': '3-Hour Window', 
        '6h': '6-Hour Window',
        '12h': '12-Hour Window',
        '24h': '24-Hour Window'
    }
    
    # Create confusion matrices directory
    cm_dir = os.path.join(output_dir, "confusion_matrices")
    os.makedirs(cm_dir, exist_ok=True)
    
    for window in time_windows:
        print(f"Processing {window} window confusion matrices...")
        
        # Extract confusion matrix for filtered dataset
        clean_cm = extract_confusion_matrix(clean_results, window)
        if clean_cm is not None:
            # Count + percentages confusion matrix (no metrics box)
            create_confusion_matrix_plot(
                clean_cm, 
                "Ensemble Confusion Matrix - Filtered Dataset",
                os.path.join(cm_dir, f"ensemble_filtered_{window}_confusion_matrix.png"),
                "Filtered Dataset (17 features)", window_labels[window],
                use_percentages=False, dataset_type="filtered"
            )
        
        # Extract confusion matrix for full dataset
        full_cm = extract_confusion_matrix(full_results, window)
        if full_cm is not None:
            # Count + percentages confusion matrix (no metrics box)
            create_confusion_matrix_plot(
                full_cm,
                "Ensemble Confusion Matrix - Full Dataset", 
                os.path.join(cm_dir, f"ensemble_full_{window}_confusion_matrix.png"),
                "Full Dataset (22 features)", window_labels[window],
                use_percentages=False, dataset_type="full"
            )
    
    print(f"Confusion matrices saved to: {cm_dir}")


def print_performance_summary(full_results, clean_results):
    """Print a summary of the performance comparison."""
    print("\n" + "="*80)
    print("ENSEMBLE PERFORMANCE COMPARISON")
    print("="*80)
    print("Comparing ensemble performances:")
    print("- Filtered Dataset (17 features) on filtered test set")
    print("- Full Dataset (22 features) on full test set")
    print("="*80)
    
    time_windows = ['ss', '3h', '6h', '12h', '24h']
    window_labels = ['Single Snapshot', '3-Hour Window', '6-Hour Window', '12-Hour Window', '24-Hour Window']
    
    for i, window in enumerate(time_windows):
        full_metrics = extract_window_metrics(full_results, window)
        clean_metrics = extract_window_metrics(clean_results, window)
        
        if not full_metrics or not clean_metrics:
            continue
        
        print(f"\n{window_labels[i].upper()}:")
        print("-" * 50)
        
        print(f"   Filtered Dataset (17f):")
        print(f"     TSS: {clean_metrics.get('TSS', 0.0):.4f}")
        print(f"     HSS: {clean_metrics.get('HSS', 0.0):.4f}")
        print(f"     F1:  {clean_metrics.get('F1', 0.0):.4f}")
        print(f"     AUC: {clean_metrics.get('AUC', 0.0):.4f}")
        print(f"     MCC: {clean_metrics.get('MCC', 0.0):.4f}")
        
        print(f"   Full Dataset (22f):")
        print(f"     TSS: {full_metrics.get('TSS', 0.0):.4f}")
        print(f"     HSS: {full_metrics.get('HSS', 0.0):.4f}")
        print(f"     F1:  {full_metrics.get('F1', 0.0):.4f}")
        print(f"     AUC: {full_metrics.get('AUC', 0.0):.4f}")
        print(f"     MCC: {full_metrics.get('MCC', 0.0):.4f}")
        
        # Calculate differences
        tss_diff = full_metrics.get('TSS', 0.0) - clean_metrics.get('TSS', 0.0)
        auc_diff = full_metrics.get('AUC', 0.0) - clean_metrics.get('AUC', 0.0)
        
        print(f"   Difference (Full - Filtered):")
        print(f"     TSS: {tss_diff:+.4f}")
        print(f"     AUC: {auc_diff:+.4f}")


def main():
    parser = argparse.ArgumentParser(description='Compare ensemble performances between full and filtered datasets')
    parser.add_argument('--metrics-to-plot', nargs='+', 
                       choices=['TSS', 'HSS', 'F1', 'AUC', 'MCC'],
                       default=['TSS', 'HSS', 'F1', 'AUC', 'MCC'],
                       help='Metrics to include in the plot (default: all metrics)')
    
    args = parser.parse_args()
    
    print("Comparing ensemble performances between full and filtered datasets...")
    
    # Define paths (set SHARP_FLARE_BASE if results are outside repo)
    _base = os.environ.get("SHARP_FLARE_BASE", os.path.dirname(os.path.abspath(__file__)))
    results_base = os.path.join(_base, "results")
    full_results_dir = f"{results_base}/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"
    clean_results_dir = f"{results_base}/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"
    
    # Load ensemble results
    print("Loading ensemble results...")
    full_results = load_ensemble_results(full_results_dir)
    clean_results = load_ensemble_results(clean_results_dir)
    
    if not full_results:
        print("Error: Could not load full dataset ensemble results")
        return
    
    if not clean_results:
        print("Error: Could not load filtered dataset ensemble results")
        return
    
    # Output directory: same folder as this script (project root)
    output_dir = Path(__file__).resolve().parent / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = str(output_dir)

    # Print performance summary
    print_performance_summary(full_results, clean_results)
    
    # Create comparison plot
    print("\nCreating comparison plots...")
    create_comparison_plot(full_results, clean_results, output_dir, args.metrics_to_plot)
    
    # Generate confusion matrices
    print("\nGenerating confusion matrices...")
    generate_confusion_matrices(full_results, clean_results, output_dir)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
