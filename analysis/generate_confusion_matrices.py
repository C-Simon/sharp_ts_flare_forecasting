"""
Generate Confusion Matrices for Ensemble and Subset Analyses
- Creates confusion matrices for ensemble performance comparison
- Creates confusion matrices for full model subsets comparison
- Generates professional presentation-ready plots
"""

import os
import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import argparse
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd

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

def load_ensemble_predictions(results_dir, window):
    """Load ensemble predictions and true labels for a specific window."""
    # Load ensemble results
    metrics_file = Path(results_dir) / "metrics" / "M+_ensemble_calibrated_transformer.json"
    
    if not metrics_file.exists():
        print(f"Warning: Ensemble results not found at {metrics_file}")
        return None, None
    
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    
    if window not in data:
        print(f"Warning: Window {window} not found in ensemble results")
        return None, None
    
    window_data = data[window]
    
    # Try to find predictions in different possible locations
    predictions = None
    true_labels = None
    
    if 'ensemble_strategies' in window_data:
        ensemble_strategies = window_data['ensemble_strategies']
        if 'average_calibrated_probabilities' in ensemble_strategies:
            pred_data = ensemble_strategies['average_calibrated_probabilities']
            if 'predictions' in pred_data:
                predictions = np.array(pred_data['predictions'])
            if 'true_labels' in pred_data:
                true_labels = np.array(pred_data['true_labels'])
    
    # Fallback to other possible locations
    if predictions is None:
        for key in ['predictions', 'y_pred', 'predicted_labels']:
            if key in window_data:
                predictions = np.array(window_data[key])
                break
    
    if true_labels is None:
        for key in ['true_labels', 'y_true', 'labels']:
            if key in window_data:
                true_labels = np.array(window_data[key])
                break
    
    return predictions, true_labels

def create_confusion_matrix_plot(y_true, y_pred, title, save_path, dataset_name="", window=""):
    """Create a professional confusion matrix plot."""
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Flare', 'Flare'], 
                yticklabels=['No Flare', 'Flare'],
                ax=ax, cbar_kws={'shrink': 0.8})
    
    # Customize plot
    ax.set_title(f'{title}\n{dataset_name} - {window}', fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Label', fontweight='bold')
    ax.set_ylabel('True Label', fontweight='bold')
    
    # Add metrics text
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    metrics_text = f'Accuracy: {accuracy:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}\nF1: {f1:.3f}'
    ax.text(0.02, 0.98, metrics_text, transform=ax.transAxes, 
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def generate_ensemble_confusion_matrices():
    """Generate confusion matrices for ensemble performance comparison."""
    print("Generating confusion matrices for ensemble performance comparison...")
    
    # Define paths
    clean_results_dir = "results/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct"
    full_results_dir = "results/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct"
    
    time_windows = ['ss', '3h', '6h', '12h', '24h']
    
    # Create output directory
    output_dir = Path("analysis/confusion_matrices")
    output_dir.mkdir(exist_ok=True)
    
    for window in time_windows:
        print(f"Processing {window} window...")
        
        # Load clean dataset predictions
        clean_pred, clean_true = load_ensemble_predictions(clean_results_dir, window)
        if clean_pred is not None and clean_true is not None:
            create_confusion_matrix_plot(
                clean_true, clean_pred, 
                f"Ensemble Confusion Matrix - Clean Dataset",
                output_dir / f"ensemble_clean_{window}_confusion_matrix.png",
                "Clean Dataset (17 features)", window
            )
        
        # Load full dataset predictions
        full_pred, full_true = load_ensemble_predictions(full_results_dir, window)
        if full_pred is not None and full_true is not None:
            create_confusion_matrix_plot(
                full_true, full_pred,
                f"Ensemble Confusion Matrix - Full Dataset", 
                output_dir / f"ensemble_full_{window}_confusion_matrix.png",
                "Full Dataset (22 features)", window
            )

def generate_subset_confusion_matrices():
    """Generate confusion matrices for full model subsets comparison."""
    print("Generating confusion matrices for full model subsets comparison...")
    
    # This would require running the analyze_full_model_subsets.py script
    # and modifying it to save predictions and true labels
    print("Note: Subset confusion matrices require modifying analyze_full_model_subsets.py")
    print("to save predictions and true labels for each subset.")

def main():
    parser = argparse.ArgumentParser(description='Generate confusion matrices for analysis results')
    parser.add_argument('--ensemble', action='store_true', help='Generate ensemble confusion matrices')
    parser.add_argument('--subsets', action='store_true', help='Generate subset confusion matrices')
    parser.add_argument('--all', action='store_true', help='Generate all confusion matrices')
    
    args = parser.parse_args()
    
    if args.all or args.ensemble:
        generate_ensemble_confusion_matrices()
    
    if args.all or args.subsets:
        generate_subset_confusion_matrices()
    
    if not any([args.ensemble, args.subsets, args.all]):
        print("Please specify --ensemble, --subsets, or --all")
        return
    
    print("Confusion matrix generation complete!")

if __name__ == "__main__":
    main()
