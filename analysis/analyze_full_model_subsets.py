"""
Analyze Full Model Performance on Subsets
- Identifies overlapping events between filtered and full test sets
- Uses ensemble evaluation logic to generate predictions on full dataset
- Splits predictions into filtered-only vs full-only subsets
- Compares performance of same model on different subsets
"""

import os
import torch
import numpy as np
import json
import h5py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from pathlib import Path
from torch.utils.data import DataLoader
from src.utils.datasets import FlareHDF5Dataset
from src.utils.path_manager import PathManager
from src.utils.model_manager import ModelManager
from src.utils.metrics_manager import MetricsManager
from src.utils.config_manager import ConfigManager
from src.utils.calibration import load_calibrator
from src.utils.metrics import compute_metrics
from sklearn.metrics import confusion_matrix
import importlib.util
import sys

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


def load_test_events(clean_path, full_path):
    """Load test events and identify overlaps based on HARPNUM (unique events)."""
    print("Loading test events...")
    
    # Load filtered test events
    clean_test_file = Path(clean_path) / "splits" / f"{Path(clean_path).name}_test.h5"
    with h5py.File(clean_test_file, 'r') as f:
        clean_timestamps = f['timestamps'][:]
        clean_labels_raw = f['Y'][:]
        clean_harpnums = f['HARPNUM'][:]
        
        # Convert labels to binary
        clean_labels = np.array([1 if label.decode() == 'YES' else 0 for label in clean_labels_raw])
    
    # Load full test events
    full_test_file = Path(full_path) / "splits" / f"{Path(full_path).name}_test.h5"
    with h5py.File(full_test_file, 'r') as f:
        full_timestamps = f['timestamps'][:]
        full_labels_raw = f['Y'][:]
        full_harpnums = f['HARPNUM'][:]
        
        # Convert labels to binary
        full_labels = np.array([1 if label.decode() == 'YES' else 0 for label in full_labels_raw])
    
    # Get unique HARPNUMs (actual events) from each dataset
    clean_unique_harpnums = set(clean_harpnums)
    full_unique_harpnums = set(full_harpnums)
    
    # Find overlaps at the event level (HARPNUM)
    overlap_harpnums = clean_unique_harpnums.intersection(full_unique_harpnums)
    clean_only_harpnums = clean_unique_harpnums - full_unique_harpnums  # Should be empty
    full_only_harpnums = full_unique_harpnums - clean_unique_harpnums
    
    print(f"   Filtered test samples: {len(clean_timestamps)}")
    print(f"   Full test samples: {len(full_timestamps)}")
    print(f"   Filtered unique events (HARPNUMs): {len(clean_unique_harpnums)}")
    print(f"   Full unique events (HARPNUMs): {len(full_unique_harpnums)}")
    print(f"   Overlap events: {len(overlap_harpnums)}")
    print(f"   Filtered-only events: {len(clean_only_harpnums)}")
    print(f"   Full-only events: {len(full_only_harpnums)}")
    
    return {
        'clean_harpnums': clean_unique_harpnums,
        'full_harpnums': full_unique_harpnums,
        'overlap_harpnums': overlap_harpnums,
        'clean_only_harpnums': clean_only_harpnums,
        'full_only_harpnums': full_only_harpnums,
        'clean_data': {
            'timestamps': clean_timestamps,
            'labels': clean_labels,
            'harpnums': clean_harpnums
        },
        'full_data': {
            'timestamps': full_timestamps,
            'labels': full_labels,
            'harpnums': full_harpnums
        }
    }


def load_config_module(path: str):
    """Load config module dynamically."""
    spec = importlib.util.spec_from_file_location("run_config", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_config"] = mod
    spec.loader.exec_module(mod)
    return mod


def get_subset_indices(events_info):
    """Get indices for filtered-only and full-only subsets based on event overlap."""
    clean_only_indices = []
    full_only_indices = []
    
    for i in range(len(events_info['full_timestamps'])):
        event_id = (
            tuple(events_info['full_timestamps'][i]),
            events_info['full_labels'][i],
            events_info['full_harpnums'][i]
        )
        
        if event_id in events_info['overlap_events']:
            clean_only_indices.append(i)
        elif event_id in events_info['full_only_events']:
            full_only_indices.append(i)
    
    return np.array(clean_only_indices), np.array(full_only_indices)


def load_full_test_data(full_path, window):
    """Load full test data for a specific window."""
    test_file = Path(full_path) / "splits" / f"{Path(full_path).name}_test.h5"
    
    with h5py.File(test_file, 'r') as f:
        # Get all test data
        all_features = f['X'][:]  # Shape: (n_samples, window_size, n_features)
        all_labels_raw = f['Y'][:]    # Shape: (n_samples,) - string labels
        all_timestamps = f['timestamps'][:]  # Shape: (n_samples, window_size)
        all_harp_numbers = f['HARPNUM'][:]   # Shape: (n_samples,)
        all_times = f['timestamps'][:]       # Use timestamps as times
        
        # Convert string labels to binary (YES=1, NO*=0)
        all_labels = np.array([1 if label.decode() == 'YES' else 0 for label in all_labels_raw])
    
    return {
        'features': all_features,
        'labels': all_labels,
        'timestamps': all_timestamps,
        'harp_numbers': all_harp_numbers,
        'times': all_times
    }


def generate_ensemble_predictions(results_dir, window, config, data_path):
    """Generate ensemble predictions using the ensemble evaluation approach."""
    print(f"   Generating ensemble predictions for {window} window...")
    
    # Get timesteps for the window
    window_map = {
        'ss': 1,
        '3h': 16,
        '6h': 31,
        '12h': 61,
        '24h': 121
    }
    steps = window_map.get(window, 121)
    
    # Load all fold models and make predictions
    all_predictions = []
    all_labels = []
    
    for fold in range(5):
        model_file = Path(results_dir) / "models" / f"M+_transformer_model_{window}_fold{fold}.pt"
        if not model_file.exists():
            print(f"   ⚠️  Model file not found for fold {fold}: {model_file}")
            continue
        
        try:
            # Load model state dict
            state_dict = torch.load(model_file, map_location='cpu')
            
            # Create model architecture - use the correct transformer_with_attention model
            from src.models.transformer_with_attention import MaskAwareTransformerClassifier
            model = MaskAwareTransformerClassifier(
                input_dim=config['input_dim'],
                model_dim=config['model_dim'],
                num_heads=config['num_heads'],
                num_layers=config['num_layers'],
                dropout_prob=config['dropout_prob'],
                temporal_encoding=config.get('temporal_encoding', 'none')
            )
            
            # Try to load state dict with strict=False to handle mismatches
            try:
                model.load_state_dict(state_dict, strict=False)
                print(f"   ✅ Loaded model for fold {fold} (with warnings)")
            except Exception as e:
                print(f"   ⚠️  Error loading state dict for fold {fold}: {e}")
                continue
            
            model.eval()
            
            # Create dataset using the correct FlareHDF5Dataset
            dataset = FlareHDF5Dataset(
                h5_path=data_path,
                timesteps=steps
            )
            
            # Create dataloader
            dataloader = DataLoader(dataset, batch_size=64, shuffle=False)
            
            # Make predictions
            fold_predictions = []
            fold_labels = []
            
            with torch.no_grad():
                for X, mask, y in dataloader:
                    # Forward pass - model expects (X, mask) as input
                    outputs = model(X, mask)
                    if hasattr(outputs, 'logits'):
                        logits = outputs.logits
                    else:
                        logits = outputs
                    
                    # Convert to probabilities
                    probs = torch.sigmoid(logits).squeeze()
                    
                    fold_predictions.extend(probs.cpu().numpy())
                    fold_labels.extend(y.cpu().numpy())
            
            all_predictions.append(fold_predictions)
            all_labels.append(fold_labels)
            
        except Exception as e:
            print(f"   ⚠️  Error processing fold {fold}: {e}")
            continue
    
    if len(all_predictions) == 0:
        print(f"   ⚠️  No successful predictions for {window}")
        return None, None
    
    # Use the first successful fold's labels
    labels = np.array(all_labels[0])
    
    # Average predictions across folds
    all_predictions = np.array(all_predictions)
    ensemble_predictions = np.mean(all_predictions, axis=0)
    
    return ensemble_predictions, labels


def analyze_window_subsets(results_dir, full_data_path, config, events_info, window):
    """Analyze subsets for a specific window."""
    print(f"   Processing {window} window...")
    
    full_path = Path(full_data_path)
    # Load test data
    test_data = load_full_test_data(str(full_path), window)
    
    # Define data path for the specific window
    data_path = str(full_path / "splits" / f"{full_path.name}_test.h5")
    
    # Generate ensemble predictions
    predictions, labels = generate_ensemble_predictions(results_dir, window, config, data_path)
    
    if predictions is None or len(predictions) == 0:
        print(f"   ⚠️  No predictions obtained for {window}")
        return None
    
    # Load full test data to get HARPNUM and labels for each sample
    full_test_file = full_path / "splits" / f"{full_path.name}_test.h5"
    with h5py.File(full_test_file, 'r') as f:
        full_harpnums = f['HARPNUM'][:]
        full_labels_raw = f['Y'][:]
        full_labels = np.array([1 if label.decode() == 'YES' else 0 for label in full_labels_raw])
    
    # Identify which samples belong to filtered events vs full-only events
    clean_only_indices = []
    full_only_indices = []
    
    for i, harpnum in enumerate(full_harpnums):
        if harpnum in events_info['overlap_harpnums']:
            clean_only_indices.append(i)
        elif harpnum in events_info['full_only_harpnums']:
            full_only_indices.append(i)
    
    # Create subsets
    subsets = {
        'clean_only': {
            'predictions': predictions[clean_only_indices] if len(clean_only_indices) > 0 else np.array([]),
            'labels': labels[clean_only_indices] if len(clean_only_indices) > 0 else np.array([]),
            'n_samples': len(clean_only_indices)
        },
        'full_only': {
            'predictions': predictions[full_only_indices] if len(full_only_indices) > 0 else np.array([]),
            'labels': labels[full_only_indices] if len(full_only_indices) > 0 else np.array([]),
            'n_samples': len(full_only_indices)
        }
    }
    
    # Evaluate subsets
    results = {}
    for subset_name, subset_data in subsets.items():
        if subset_data['n_samples'] == 0:
            results[subset_name] = {
                'n_samples': 0,
                'metrics': {metric: 0.0 for metric in ['TSS', 'HSS', 'F1', 'AUC', 'MCC']}
            }
            continue
        
        predictions = subset_data['predictions']
        labels = subset_data['labels']
        
        # Calculate metrics
        metrics = compute_metrics(labels, predictions)
        
        # Calculate confusion matrix (convert probabilities to binary predictions)
        binary_predictions = (np.array(predictions) > 0.5).astype(int)
        cm = confusion_matrix(labels, binary_predictions)
        
        results[subset_name] = {
            'n_samples': subset_data['n_samples'],
            'metrics': metrics,
            'confusion_matrix': cm.tolist()
        }
    
    return results


def create_subset_comparison_plot(results_by_window, output_dir):
    """Create comparison plot for test subsets."""
    time_windows = ['ss', '3h', '6h', '12h', '24h']
    window_labels = ['Single\nSnapshot', '3-Hour\nWindow', '6-Hour\nWindow', '12-Hour\nWindow', '24-Hour\nWindow']
    
    # Create figure with subplots for different metrics
    metrics = ['TSS', 'HSS', 'F1', 'AUC', 'MCC']
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # Color scheme
    colors = {
        'clean_only': '#3498db',  # Blue (filtered-only subset)
        'full_only': '#e74c3c'    # Red
    }
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        
        # Prepare data
        clean_only_scores = []
        full_only_scores = []
        
        for window in time_windows:
            if window in results_by_window and results_by_window[window] is not None:
                window_results = results_by_window[window]
                clean_only_scores.append(window_results['clean_only']['metrics'].get(metric, 0.0))
                full_only_scores.append(window_results['full_only']['metrics'].get(metric, 0.0))
            else:
                clean_only_scores.append(0.0)
                full_only_scores.append(0.0)
        
        # Create bar plot
        x = np.arange(len(time_windows))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, clean_only_scores, width, label='Filtered-Only Subset (overlap events)', color=colors['clean_only'], alpha=0.8)
        bars2 = ax.bar(x + width/2, full_only_scores, width, label='Full-Only Subset (unique events)', color=colors['full_only'], alpha=0.8)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlabel('Time Window')
        ax.set_ylabel(f'{metric} Score')
        ax.set_title(f'{metric} Performance: Filtered-Only vs Full-Only Subsets')
        ax.set_xticks(x)
        ax.set_xticklabels(window_labels)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    # Remove the last empty subplot
    axes[-1].remove()
    
    plt.tight_layout()
    
    # Save plot
    output_file = Path(output_dir) / "full_model_subsets_comparison.png"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Full model subsets comparison plot saved to: {output_file}")


def print_subset_summary(results_by_window):
    """Print summary of subset analysis."""
    print(f"\n{'='*80}")
    print("FULL MODEL PERFORMANCE ON TEST SUBSETS")
    print("="*80)
    print("Using the same full dataset trained model to predict on:")
    print("- Filtered-only subset (events that exist in both datasets)")
    print("- Full-only subset (events that only exist in full dataset)")
    print("="*80)
    
    time_windows = ['ss', '3h', '6h', '12h', '24h']
    window_labels = ['Single Snapshot', '3-Hour Window', '6-Hour Window', '12-Hour Window', '24-Hour Window']
    
    for i, window in enumerate(time_windows):
        if window not in results_by_window or results_by_window[window] is None:
            continue
        
        print(f"\n📊 {window_labels[i].upper()}:")
        print("-" * 50)
        
        window_results = results_by_window[window]
        
        for subset_name in ['clean_only', 'full_only']:
            if subset_name in window_results:
                subset_data = window_results[subset_name]
                metrics = subset_data['metrics']
                
                subset_label = 'Filtered-Only' if subset_name == 'clean_only' else 'Full-Only'
                print(f"   {subset_label} Subset ({subset_data['n_samples']} samples):")
                print(f"     TSS: {metrics.get('TSS', 0.0):.4f}")
                print(f"     HSS: {metrics.get('HSS', 0.0):.4f}")
                print(f"     F1:  {metrics.get('F1', 0.0):.4f}")
                print(f"     AUC: {metrics.get('AUC', 0.0):.4f}")
                print(f"     MCC: {metrics.get('MCC', 0.0):.4f}")
        
        # Calculate differences
        if 'clean_only' in window_results and 'full_only' in window_results:
            clean_metrics = window_results['clean_only']['metrics']
            full_metrics = window_results['full_only']['metrics']
            
            if window_results['clean_only']['n_samples'] > 0 and window_results['full_only']['n_samples'] > 0:
                tss_diff = full_metrics.get('TSS', 0.0) - clean_metrics.get('TSS', 0.0)
                auc_diff = full_metrics.get('AUC', 0.0) - clean_metrics.get('AUC', 0.0)
                
                print(f"   Difference (Full-Only - Filtered-Only):")
                print(f"     TSS: {tss_diff:+.4f}")
                print(f"     AUC: {auc_diff:+.4f}")


def create_subset_comparison_plot(results_by_window, output_dir, metrics_to_plot=None):
    """Create comparison plot for subset analysis."""
    if metrics_to_plot is None:
        metrics_to_plot = ['TSS', 'HSS', 'F1', 'AUC', 'MCC']
    
    # Filter out windows with no results
    valid_windows = {k: v for k, v in results_by_window.items() if v is not None}
    if not valid_windows:
        print("No valid results to plot")
        return
    
    time_windows = list(valid_windows.keys())
    window_labels = {
        'ss': 'Single\nSnapshot',
        '3h': '3-Hour\nWindow', 
        '6h': '6-Hour\nWindow',
        '12h': '12-Hour\nWindow',
        '24h': '24-Hour\nWindow'
    }
    
    # Create subplots for each metric
    n_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(1, n_metrics, figsize=(6*n_metrics, 8))
    if n_metrics == 1:
        axes = [axes]
    
    colors = {'clean_only': '#3498db', 'full_only': '#e74c3c'}
    
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        
        clean_values = []
        full_values = []
        
        for window in time_windows:
            if window in valid_windows:
                window_results = valid_windows[window]
                clean_val = window_results.get('clean_only', {}).get('metrics', {}).get(metric, 0.0)
                full_val = window_results.get('full_only', {}).get('metrics', {}).get(metric, 0.0)
                clean_values.append(clean_val)
                full_values.append(full_val)
            else:
                clean_values.append(0.0)
                full_values.append(0.0)
        
        x = np.arange(len(time_windows)) * 1.8  # Add more space between bars
        width = 0.7
        
        # Create bars with striped patterns and better styling
        bars1 = ax.bar(x - width/2, clean_values, width, label='Filtered-Only Subset', 
                       color=colors['clean_only'], alpha=0.8, hatch='///', edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, full_values, width, label='Full-Only Subset', 
                       color=colors['full_only'], alpha=0.8, hatch='\\\\\\', edgecolor='black', linewidth=1.5)
        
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
    output_file = os.path.join(output_dir, f"full_model_subsets_comparison_{metrics_str.lower()}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Full model subsets comparison plot saved to: {output_file}")


def create_confusion_matrix_plot(cm, title, save_path, dataset_name="", window="", dataset_type="filtered"):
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
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, 
                xticklabels=['No Flare', 'Flare'], 
                yticklabels=['No Flare', 'Flare'],
                ax=ax, cbar_kws={'shrink': 0.8})
    
    # Add percentage annotations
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


def generate_subset_confusion_matrices(results, output_dir):
    """Generate confusion matrices for both subsets across all time windows."""
    print("Generating confusion matrices for subsets...")
    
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
        
        if window in results:
            window_results = results[window]
            
            # Extract confusion matrix for filtered-only subset
            clean_only_data = window_results.get('clean_only', {})
            if 'confusion_matrix' in clean_only_data:
                clean_cm = np.array(clean_only_data['confusion_matrix'])
                create_confusion_matrix_plot(
                    clean_cm, 
                    "Full Model Confusion Matrix - Filtered-Only Subset",
                    os.path.join(cm_dir, f"full_model_filtered_only_{window}_confusion_matrix.png"),
                    "Filtered-Only Subset", window_labels[window],
                    dataset_type="filtered"
                )
            
            # Extract confusion matrix for full-only subset
            full_only_data = window_results.get('full_only', {})
            if 'confusion_matrix' in full_only_data:
                full_cm = np.array(full_only_data['confusion_matrix'])
                create_confusion_matrix_plot(
                    full_cm,
                    "Full Model Confusion Matrix - Full-Only Subset", 
                    os.path.join(cm_dir, f"full_model_full_only_{window}_confusion_matrix.png"),
                    "Full-Only Subset", window_labels[window],
                    dataset_type="full"
                )
    
    print(f"Subset confusion matrices saved to: {cm_dir}")


def main():
    parser = argparse.ArgumentParser(description='Analyze full model performance on test subsets')
    parser.add_argument('--metrics-to-plot', nargs='+', 
                       choices=['TSS', 'HSS', 'F1', 'AUC', 'MCC'],
                       default=['TSS', 'HSS', 'F1', 'AUC', 'MCC'],
                       help='Metrics to include in the plot (default: all metrics)')
    
    args = parser.parse_args()
    
    print("Analyzing full model performance on test subsets...")
    
    # Define paths (data and results; set SHARP_FLARE_BASE if stored outside repo)
    _base = os.environ.get("SHARP_FLARE_BASE", os.path.dirname(os.path.abspath(__file__)))
    base_dir = Path(_base)
    clean_path = base_dir / "data/dataset_splits/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct"
    full_path = base_dir / "data/dataset_splits/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct"
    full_results_dir = base_dir / "results/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/M+"
    
    # Load event information
    events_info = load_test_events(str(clean_path), str(full_path))
    
    # Load config from results directory
    config_file = full_results_dir / "configs" / "M+_config_20251015_153342_transformer.json"
    with open(config_file, 'r') as f:
        config_data = json.load(f)
    
    config = config_data['model_config']
    
    # Add window size mapping
    window_size_map = {'ss': 1, '3h': 16, '6h': 31, '12h': 61, '24h': 121}
    
    # Analyze subsets for each time window
    time_windows = ['ss', '3h', '6h', '12h', '24h']
    results_by_window = {}
    
    for window in time_windows:
        print(f"\nProcessing {window} window...")
        
        # Update config with window size
        config['window_size'] = window_size_map[window]
        
        # Analyze subsets
        window_results = analyze_window_subsets(str(full_results_dir), full_path, config, events_info, window)
        results_by_window[window] = window_results
    
    # Print summary
    print_subset_summary(results_by_window)
    
    # Output directory: same folder as this script (project root)
    output_dir = Path(__file__).resolve().parent / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = str(output_dir)

    # Create plots
    print("\nCreating comparison plots...")
    create_subset_comparison_plot(results_by_window, output_dir, args.metrics_to_plot)
    
    # Generate confusion matrices
    print("\nGenerating confusion matrices...")
    generate_subset_confusion_matrices(results_by_window, output_dir)
    
    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()