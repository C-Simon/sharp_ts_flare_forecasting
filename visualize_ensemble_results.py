#!/usr/bin/env python3
"""
Visualization script for ensemble results.

This script loads metrics from JSON files and generates all visualizations.
It ensures reproducibility by using pre-computed metrics instead of recalculating.

Usage:
    python visualize_ensemble_results.py [strategy]
    
    strategy: Optional. Specific strategy to focus on. Options:
        - 'majority_vote'
        - 'average_probabilities' 
        - 'weighted_average'
        - 'weighted_probabilities_weighted_thresholds'
        - 'best' (plots the best strategy for each window)
        - None (plots all strategies for comparison)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import argparse
from utils.path_manager import PathManager
from utils.metrics_manager import MetricsManager
from config import TASK_CONFIG, DATA_CONFIG, OUTPUT_CONFIG

def load_ensemble_results(metrics_file: str, path_manager: PathManager) -> dict:
    """Load ensemble results from JSON file."""
    try:
        metrics_path = path_manager.get_metrics_path(metrics_file)
        with open(metrics_path, 'r') as f:
            results = json.load(f)
        print(f"✅ Loaded ensemble results from: {metrics_path}")
        return results
    except FileNotFoundError:
        print(f"❌ Ensemble results file not found: {metrics_file}")
        print("Run 'ensemble_evaluation_unified.py' first to generate metrics")
        return None
    except Exception as e:
        print(f"❌ Error loading ensemble results: {e}")
        return None

def plot_ensemble_boxplots(results: dict, save_path: str, strategy: str = None):
    """Plot ensemble boxplots with individual fold distributions."""
    plt.style.use('bmh')
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Define colors for each metric
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c']
    metrics = OUTPUT_CONFIG["plot_metrics"]
    
    # Calculate spacing between metrics
    n_metrics = len(metrics)
    metric_spacing = 0.3
    
    # Prepare data for boxplots
    boxplot_data = []
    positions = []
    labels = []
    ensemble_values = []
    
    # Extract data for each window and metric
    windows = list(results.keys())
    for i, window in enumerate(windows):
        window_data = results[window]
        
        for j, metric in enumerate(metrics):
            # Extract fold values for this metric
            fold_values = []
            for fold_data in window_data['individual_folds']:
                if metric in fold_data:
                    fold_values.append(fold_data[metric])
            
            # Only add data if we have fold values
            if fold_values:
                boxplot_data.append(fold_values)
                pos = i + 1 + (j - (n_metrics-1)/2) * metric_spacing
                positions.append(pos)
                labels.append(f"{metric}")
                
                # Get ensemble value for overlay based on strategy
                ensemble_val = None
                if strategy is not None:
                    if strategy == 'best':
                        # Use the best strategy for this window
                        best_strategy = window_data['thresholds']['best_strategy']
                        if best_strategy in window_data['ensemble_strategies'] and metric in window_data['ensemble_strategies'][best_strategy]:
                            ensemble_val = window_data['ensemble_strategies'][best_strategy][metric]
                    elif strategy in window_data['ensemble_strategies'] and metric in window_data['ensemble_strategies'][strategy]:
                        # Use the specified strategy
                        ensemble_val = window_data['ensemble_strategies'][strategy][metric]
                else:
                    # Default: use best ensemble
                    if 'best_ensemble' in window_data and metric in window_data['best_ensemble']:
                        ensemble_val = window_data['best_ensemble'][metric]
                ensemble_values.append(ensemble_val)
    
    if not boxplot_data:
        print("❌ No fold data available for plotting")
        return
    
    # Create boxplot
    box = ax.boxplot(boxplot_data, positions=positions, widths=0.25,
                    patch_artist=True, showfliers=True, showmeans=True)
    
    # Customize boxplot appearance
    for i, patch in enumerate(box['boxes']):
        metric_idx = i % n_metrics
        patch.set_facecolor(colors[metric_idx])
        patch.set_alpha(0.7)
    
    # Add ensemble values as horizontal lines
    for i, (data, pos, ensemble_val) in enumerate(zip(boxplot_data, positions, ensemble_values)):
        if ensemble_val is not None:
            # Add star marker for ensemble value
            ax.scatter(pos, ensemble_val, color='black', marker='*', s=150, zorder=5, 
                      label='Ensemble' if i == 0 else "")
            mean_val = np.max(data)
            ax.text(positions[i], mean_val + 0.01, f'{ensemble_val:.3f}',
                ha='center', va='bottom', fontsize=8, fontweight='bold')
    
        
    
    # Customize plot
    title = 'Fold-based Metrics Distribution by Window'
    if strategy:
        title += f' - {strategy.upper()}'
    ax.set_title(title, fontsize=14, pad=15)
    ax.set_xlabel('Window', fontsize=12, labelpad=10)
    ax.set_ylabel('Score', fontsize=12, labelpad=10)
    
    # Set x-axis ticks and labels
    window_labels = [DATA_CONFIG["window_descriptions"].get(win, win) for win in windows]
    ax.set_xticks(range(1, len(windows) + 1))
    ax.set_xticklabels(window_labels)
    
    # Add grid and styling
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('white')
    
    # Add legend
    metric_patches = [plt.Rectangle((0,0),1,1, facecolor=colors[i], alpha=0.7) 
                     for i in range(len(metrics))]
    legend_elements = metric_patches + [plt.Line2D([0], [0], marker='*', color='black', markersize=10, linestyle='None', label='Ensemble')]
    legend_labels = metrics + ['Ensemble']
    
    ax.legend(legend_elements, legend_labels, 
             title='Metrics', loc='upper right', bbox_to_anchor=(1.02, 1))
    
    # DEBUG: Print ensemble and boxplot TSS values
    for i, window in enumerate(windows):
        if 'best_ensemble' in results[window]:
            print(f'Window: {window}')
            if strategy:
                if strategy == 'best':
                    best_strategy = results[window]['thresholds']['best_strategy']
                    print(f'  Ensemble TSS ({best_strategy}):', results[window]['ensemble_strategies'][best_strategy].get('TSS'))
                elif strategy in results[window]['ensemble_strategies']:
                    print(f'  Ensemble TSS ({strategy}):', results[window]['ensemble_strategies'][strategy].get('TSS'))
            else:
                print('  Ensemble TSS (best):', results[window]['best_ensemble'].get('TSS'))
            print('  Boxplot TSS:', [fold.get('TSS') for fold in results[window]['individual_folds']])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Boxplot saved to: {save_path}")

def plot_ensemble_comparison(results: dict, save_path: str, strategy: str = None):
    """Plot comparison between individual folds and ensemble, with option to focus on specific strategy or compare all."""
    windows = list(results.keys())
    metrics = OUTPUT_CONFIG["plot_metrics"]
    
    # Markers/colors for strategies
    strategy_styles = {
        'majority_vote':  {'color': 'blue',   'marker': 's', 'label': 'Majority Vote'},
        'average_probabilities': {'color': 'green',  'marker': 'D', 'label': 'Average'},
        'weighted_average': {'color': 'orange', 'marker': 'P', 'label': 'Weighted'},
        'weighted_probabilities_weighted_thresholds': {'color': 'purple', 'marker': 'X', 'label': 'Weighted+Threshold'},
        'best': {'color': 'red', 'marker': '*', 'label': 'Best Ensemble'},
        'mean': {'color': 'red', 'marker': '^', 'label': 'Mean'}
    }
    
    # Determine which strategies to plot
    if strategy is not None:
        if strategy == 'best':
            # Plot the best strategy for each window
            strategy_order = []
            for window in windows:
                best_strategy = results[window]['thresholds']['best_strategy']
                if best_strategy not in strategy_order:
                    strategy_order.append(best_strategy)
        elif strategy in strategy_styles:
            strategy_order = [strategy]
        else:
            print(f"⚠️ Unknown strategy '{strategy}'. Available strategies: {list(strategy_styles.keys())}")
            strategy_order = ['majority_vote', 'average_probabilities', 'weighted_average', 'weighted_probabilities_weighted_thresholds']
    else:
        # Plot all strategies for comparison
        strategy_order = ['majority_vote', 'average_probabilities', 'weighted_average', 'weighted_probabilities_weighted_thresholds']
    
    # Adjust figure size based on number of strategies
    n_strategies = len(strategy_order)
    fig_width = 6 * len(metrics)
    fig_height = 8 if n_strategies <= 2 else 12
    
    fig, axes = plt.subplots(2, len(metrics), figsize=(fig_width, fig_height))
    fig.suptitle(f'Individual vs Ensemble Performance Comparison{" - " + strategy.upper() if strategy else ""}', 
                 fontsize=16, fontweight='bold')
    
    for i, metric in enumerate(metrics):
        ax = axes[0, i]
        individual_data = []
        mean_data = []
        window_labels = []
        # Collect ensemble strategy values for overlays
        strategy_vals = {s: [] for s in strategy_order}
        best_vals = []
        
        for window in windows:
            result = results[window]
            individual_vals = [fold[metric] for fold in result['individual_folds'] if metric in fold]
            individual_data.extend(individual_vals)
            mean_data.append(np.mean(individual_vals))
            window_labels.extend([window] * len(individual_vals))
            # Overlay selected strategies
            for s in strategy_order:
                if s in result['ensemble_strategies']:
                    val = result['ensemble_strategies'][s][metric]
                    strategy_vals[s].append(val)
                else:
                    strategy_vals[s].append(np.nan)
            best_vals.append(result['best_ensemble'][metric])
        
        df_individual = pd.DataFrame({
            'Window': window_labels,
            metric: individual_data
        })
        # Boxplot: black contour, white fill, blue median, no blue dots
        box = sns.boxplot(
            data=df_individual, x='Window', y=metric, ax=ax, color='white',
            showmeans=False,
            medianprops={'linestyle': '-', 'linewidth': 2, 'color': 'blue'},
            boxprops={'facecolor': 'white', 'edgecolor': 'black', 'linewidth': 2},
            whiskerprops={'color': 'black', 'linewidth': 2},
            capprops={'color': 'black', 'linewidth': 2},
            flierprops={'marker': 'o', 'color': 'black', 'alpha': 0.3}
        )
        # Plot mean as red triangle
        for j, mean_val in enumerate(mean_data):
            ax.scatter(j, mean_val, color=strategy_styles['mean']['color'], marker=strategy_styles['mean']['marker'], s=80, zorder=6, label='Mean' if j == 0 else "")
        
        # Overlay selected ensemble strategies
        for s in strategy_order:
            for j, val in enumerate(strategy_vals[s]):
                if not np.isnan(val):
                    ax.scatter(j, val, color=strategy_styles[s]['color'], marker=strategy_styles[s]['marker'], s=80, zorder=7, label=strategy_styles[s]['label'] if j == 0 else "")
        
        # Overlay best ensemble as red star (if not already included)
        if strategy != 'best':
            for j, val in enumerate(best_vals):
                ax.scatter(j, val, color=strategy_styles['best']['color'], marker=strategy_styles['best']['marker'], s=120, zorder=8, label=strategy_styles['best']['label'] if j == 0 else "")
        
        ax.set_title(f'{metric} Comparison')
        ax.set_ylabel(metric)
        ax.set_xlabel('Window')
        ax.set_facecolor('white')
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)
        ax.grid(False, axis='x')
        # Custom legend (avoid duplicates)
        if i == 0:
            handles, labels = ax.get_legend_handles_labels()
            seen = set()
            new_handles, new_labels = [], []
            for h, l in zip(handles, labels):
                if l not in seen and l != '':
                    new_handles.append(h)
                    new_labels.append(l)
                    seen.add(l)
            ax.legend(new_handles, new_labels)
        else:
            ax.get_legend().remove() if ax.get_legend() else None
    
    # Improvements barplot
    for i, metric in enumerate(metrics):
        ax = axes[1, i]
        x = np.arange(len(windows))
        width = 0.15 if n_strategies <= 2 else 0.18
        bar_offsets = np.linspace(-width*(n_strategies-1)/2, width*(n_strategies-1)/2, n_strategies)
        
        # For each strategy, calculate improvements vs mean and vs best
        for idx, s in enumerate(strategy_order):
            improvements_vs_mean = []
            improvements_vs_best = []
            for w, window in enumerate(windows):
                result = results[window]
                indiv_vals = [fold[metric] for fold in result['individual_folds'] if metric in fold]
                if s in result['ensemble_strategies']:
                    ens_val = result['ensemble_strategies'][s][metric]
                else:
                    ens_val = np.nan
                if indiv_vals and not np.isnan(ens_val):
                    improvements_vs_mean.append(ens_val - np.mean(indiv_vals))
                    improvements_vs_best.append(ens_val - np.max(indiv_vals))
                else:
                    improvements_vs_mean.append(np.nan)
                    improvements_vs_best.append(np.nan)
            # Plot bars for this strategy
            ax.bar(x + bar_offsets[idx], improvements_vs_mean, width, label=f'{strategy_styles[s]["label"]} vs Mean', color=strategy_styles[s]['color'], alpha=0.7, edgecolor='black', hatch='')
            ax.bar(x + bar_offsets[idx], improvements_vs_best, width, label=f'{strategy_styles[s]["label"]} vs Best', color=strategy_styles[s]['color'], alpha=0.3, edgecolor='black', hatch='//')
        
        ax.set_title(f'{metric} Improvement')
        ax.set_ylabel('Improvement')
        ax.set_xlabel('Window')
        ax.set_xticks(x)
        ax.set_xticklabels(windows, rotation=45)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax.grid(True, axis='y', alpha=0.3)
        ax.grid(False, axis='x')
        ax.set_facecolor('white')
        if i == 0:
            ax.legend(fontsize=9, loc='best')
        else:
            ax.get_legend().remove() if ax.get_legend() else None
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Comparison plot saved to: {save_path}")

def plot_confusion_matrices(results: dict, save_path: str, window: str):
    """Plot confusion matrices for ensemble evaluation."""
    plt.style.use('bmh')
    
    window_data = results[window]
    n_folds = len(window_data.get('individual_folds', []))
    n_cols = min(3, n_folds + 1)
    n_rows = (n_folds + 1 + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    axes_flat = axes.flatten()
    
    # Plot individual fold confusion matrices
    for fold_idx in range(n_folds):
        if fold_idx < len(axes_flat):
            ax = axes_flat[fold_idx]
            
            fold_data = window_data['individual_folds'][fold_idx]
            if 'confusion_matrix' in fold_data:
                cm = fold_data['confusion_matrix']
                threshold = window_data['thresholds']['fold_thresholds'][fold_idx]
                
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                           xticklabels=['No Flare', 'Flare'],
                           yticklabels=['No Flare', 'Flare'])
                ax.set_title(f'Fold {fold_idx} (threshold: {threshold:.3f})', fontsize=10)
                ax.set_xlabel('Predicted', fontsize=9)
                ax.set_ylabel('Actual', fontsize=9)
            else:
                ax.text(0.5, 0.5, f'No CM data\nfor Fold {fold_idx}', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'Fold {fold_idx}', fontsize=10)
    
    # Plot ensemble confusion matrix
    ensemble_idx = min(n_folds, len(axes_flat) - 1)
    if ensemble_idx < len(axes_flat):
        ax = axes_flat[ensemble_idx]
        
        ensemble_data = window_data['best_ensemble']
        if 'confusion_matrix' in ensemble_data:
            cm = ensemble_data['confusion_matrix']
            threshold = window_data['thresholds']['ensemble_threshold']
            strategy = window_data['thresholds']['best_strategy']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,
                       xticklabels=['No Flare', 'Flare'],
                       yticklabels=['No Flare', 'Flare'])
            ax.set_title(f'Ensemble ({strategy})\nthreshold: {threshold:.3f}', fontsize=10)
            ax.set_xlabel('Predicted', fontsize=9)
            ax.set_ylabel('Actual', fontsize=9)
        else:
            ax.text(0.5, 0.5, 'No ensemble\nCM data', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Ensemble', fontsize=10)
    
    # Hide unused subplots
    for idx in range(n_folds + 1, len(axes_flat)):
        axes_flat[idx].set_visible(False)
    
    # Add overall title
    fig.suptitle(f'Confusion Matrices - {window} Window', fontsize=14, y=0.98)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Confusion matrices saved to: {save_path}")

def print_performance_summary(results: dict):
    """Print a summary of ensemble performance."""
    print("\n" + "="*80)
    print("ENSEMBLE PERFORMANCE SUMMARY")
    print("="*80)
    
    for window in results.keys():
        result = results[window]
        analysis = result['performance_analysis']
        
        print(f"\n📊 {window.upper()} WINDOW:")
        print("-" * 50)
        
        # Individual fold performances
        print("Individual Fold Performances:")
        for fold in result['individual_folds']:
            print(f"  Fold {fold['fold']} (threshold: {fold['threshold']:.4f}): "
                  f"TSS={fold['TSS']:.3f}, F1={fold['F1']:.3f}, MCC={fold['MCC']:.3f}")
        
        print(f"\nBest Ensemble Strategy: {result['thresholds']['best_strategy']}")
        print(f"Ensemble Performance: TSS={result['best_ensemble']['TSS']:.3f}, "
              f"F1={result['best_ensemble']['F1']:.3f}, MCC={result['best_ensemble']['MCC']:.3f}")
        
        # Analysis
        print(f"\n📈 Performance Analysis:")
        print(f"  TSS: Mean={analysis['individual_mean_tss']:.3f} ± {analysis['individual_std_tss']:.3f}, "
              f"Max={analysis['individual_max_tss']:.3f}, "
              f"Ensemble={analysis['ensemble_tss']:.3f}")
        print(f"  TSS Improvement: vs Mean = {analysis['tss_improvement_vs_mean']:+.3f}, "
              f"vs Best = {analysis['tss_improvement_vs_best']:+.3f}")
        
        # Summary
        if analysis['tss_improvement_vs_mean'] > 0:
            print(f"✅ Ensemble improves TSS by {analysis['tss_improvement_vs_mean']:.3f} vs mean")
        else:
            print(f"❌ Ensemble degrades TSS by {abs(analysis['tss_improvement_vs_mean']):.3f} vs mean")
        
        if analysis['tss_improvement_vs_best'] > 0:
            print(f"🎯 Ensemble beats best individual by {analysis['tss_improvement_vs_best']:.3f}")
        else:
            print(f"⚠️  Best individual beats ensemble by {abs(analysis['tss_improvement_vs_best']):.3f}")

def main():
    """Main function for visualization."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Visualize ensemble results.')
    parser.add_argument('strategy', nargs='?', default=None, 
                       help='Optional. Specific strategy to focus on. Options: majority_vote, average_probabilities, weighted_average, weighted_probabilities_weighted_thresholds, best, None (plots all strategies)')
    args = parser.parse_args()
    
    # Initialize managers
    path_manager = PathManager()
    metrics_manager = MetricsManager(path_manager)
    
    print("📊 Ensemble Results Visualization")
    print(f"Dataset: {path_manager.get_dataset_name()}")
    print(f"Task: {path_manager.get_task_name()}")
    print(f"Model: {path_manager.get_model_type()}")
    if args.strategy:
        print(f"Strategy: {args.strategy}")
    else:
        print("Strategy: All strategies (comparison)")
    
    # Load ensemble results
    results = load_ensemble_results(f"{TASK_CONFIG['name']}_ensemble_unified.json", path_manager)
    if results is None:
        return
    
    # Print performance summary
    print_performance_summary(results)
    
    # Generate plots
    print("\n🎨 Generating visualizations...")
    
    # Create ensemble subfolder in plots directory
    ensemble_plot_dir = os.path.join(path_manager.task_dir, "plots", "ensemble")
    os.makedirs(ensemble_plot_dir, exist_ok=True)
    
    # 1. Ensemble boxplots
    boxplot_path = os.path.join(ensemble_plot_dir, f"{TASK_CONFIG['name']}_ensemble_boxplots.png")
    plot_ensemble_boxplots(results, boxplot_path, args.strategy)
    
    # 2. Individual vs ensemble comparison
    comparison_path = os.path.join(ensemble_plot_dir, f"{TASK_CONFIG['name']}_individual_vs_ensemble.png")
    plot_ensemble_comparison(results, comparison_path, args.strategy)
    
    # 3. Confusion matrices for each window
    for window in results.keys():
        cm_path = os.path.join(ensemble_plot_dir, f"{TASK_CONFIG['name']}_{window}_confusion_matrices.png")
        plot_confusion_matrices(results, cm_path, window)
    
    print(f"\n✅ Visualization completed!")
    print(f"📁 Plots saved to: {ensemble_plot_dir}")

if __name__ == "__main__":
    main() 