#!/usr/bin/env python3
"""
Visualization script for calibrated ensemble results.

This script loads metrics from JSON files and generates all visualizations.
It can handle both calibrated and uncalibrated ensemble results for comparison.

Usage:
    python visualize_ensemble_results_calibrated.py [strategy] [--calibrated] [--compare]
    
    strategy: Optional. Specific strategy to focus on. Options:
        - 'majority_vote_calibrated'
        - 'average_calibrated_probabilities' 
        - 'weighted_calibrated_average'
        - 'weighted_calibrated_probabilities_weighted_thresholds'
        - 'average_raw_probabilities' (for comparison)
        - 'best' (plots the best strategy for each window)
        - None (plots all strategies for comparison)
    
    --calibrated: Use calibrated ensemble results (default)
    --compare: Compare calibrated vs uncalibrated results
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import argparse
import importlib.util
from src.utils.path_manager import PathManager
from src.utils.metrics_manager import MetricsManager

# --- dynamic config loader ---
def load_config_module(path: str):
    spec = importlib.util.spec_from_file_location("run_config", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_config"] = mod
    spec.loader.exec_module(mod)
    return mod

# Default to global config if no --config provided
TASK_CONFIG = None
DATA_CONFIG = None
OUTPUT_CONFIG = None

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
        print("Run 'ensemble_evaluation_calibrated.py' first to generate metrics")
        return None
    except Exception as e:
        print(f"❌ Error loading ensemble results: {e}")
        return None

def load_both_ensemble_results(path_manager: PathManager) -> tuple:
    """Load both calibrated and uncalibrated ensemble results for comparison."""
    calibrated_results = load_ensemble_results(f"{TASK_CONFIG['name']}_ensemble_calibrated.json", path_manager)
    uncalibrated_results = load_ensemble_results(f"{TASK_CONFIG['name']}_ensemble_unified.json", path_manager)
    return calibrated_results, uncalibrated_results

def plot_ensemble_boxplots(results: dict, save_path: str, strategy: str = None, title_suffix: str = "", ensemble_comparison: bool = False):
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
    
    # Add ensemble values as horizontal lines (only if showing ensemble comparison)
    if ensemble_comparison:
        for i, (data, pos, ensemble_val) in enumerate(zip(boxplot_data, positions, ensemble_values)):
            if ensemble_val is not None:
                # Add star marker for ensemble value
                ax.scatter(pos, ensemble_val, color='black', marker='*', s=150, zorder=5, 
                          label='Ensemble' if i == 0 else "")
                mean_val = np.max(data)
                ax.text(positions[i], mean_val + 0.01, f'{ensemble_val:.3f}',
                       ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    # Customize plot
    title = f'Fold-based Metrics Distribution by Window{title_suffix}'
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
    if ensemble_comparison:
        legend_elements = metric_patches + [plt.Line2D([0], [0], marker='*', color='black', markersize=10, linestyle='None', label='Ensemble')]
        legend_labels = metrics + ['Ensemble']
    else:
        legend_elements = metric_patches
        legend_labels = metrics
    
    ax.legend(legend_elements, legend_labels, 
             title='Metrics', loc='upper right', bbox_to_anchor=(1.02, 1))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Boxplot saved to: {save_path}")

def plot_calibrated_vs_uncalibrated_comparison(calibrated_results: dict, uncalibrated_results: dict, save_path: str):
    """Plot side-by-side comparison of calibrated vs uncalibrated ensemble performance."""
    if not calibrated_results or not uncalibrated_results:
        print("❌ Cannot create comparison plot - missing results")
        return
    
    plt.style.use('bmh')
    metrics = OUTPUT_CONFIG["plot_metrics"]
    windows = list(calibrated_results.keys())
    
    # Create figure with subplots for each metric
    fig, axes = plt.subplots(2, len(metrics), figsize=(6*len(metrics), 10))
    if len(metrics) == 1:
        axes = axes.reshape(2, 1)
    
    fig.suptitle('Calibrated vs Uncalibrated Ensemble Performance', fontsize=16, fontweight='bold')
    
    for i, metric in enumerate(metrics):
        # Top row: Individual fold comparison
        ax1 = axes[0, i]
        
        cal_individual = []
        uncal_individual = []
        cal_ensemble = []
        uncal_ensemble = []
        window_labels = []
        
        for window in windows:
            if window in calibrated_results and window in uncalibrated_results:
                # Individual fold data
                cal_folds = [fold[metric] for fold in calibrated_results[window]['individual_folds'] if metric in fold]
                uncal_folds = [fold[metric] for fold in uncalibrated_results[window]['individual_folds'] if metric in fold]
                
                cal_individual.extend(cal_folds)
                uncal_individual.extend(uncal_folds)
                window_labels.extend([window] * len(cal_folds))
                
                # Ensemble data
                cal_ensemble.append(calibrated_results[window]['best_ensemble'][metric])
                uncal_ensemble.append(uncalibrated_results[window]['best_ensemble'][metric])
        
        # Create boxplot data
        cal_data = pd.DataFrame({'Window': window_labels, metric: cal_individual, 'Type': 'Calibrated'})
        uncal_data = pd.DataFrame({'Window': window_labels, metric: uncal_individual, 'Type': 'Uncalibrated'})
        combined_data = pd.concat([cal_data, uncal_data])
        
        # Boxplot
        sns.boxplot(data=combined_data, x='Window', y=metric, hue='Type', ax=ax1)
        
        # Add ensemble values as scatter points
        x_pos = range(len(windows))
        ax1.scatter(x_pos, cal_ensemble, color='red', marker='*', s=100, label='Calibrated Ensemble', zorder=5)
        ax1.scatter(x_pos, uncal_ensemble, color='blue', marker='*', s=100, label='Uncalibrated Ensemble', zorder=5)
        
        ax1.set_title(f'{metric} - Individual Folds')
        ax1.set_ylabel(metric)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Bottom row: Ensemble improvement
        ax2 = axes[1, i]
        
        improvements = []
        for j, window in enumerate(windows):
            if window in calibrated_results and window in uncalibrated_results:
                cal_val = calibrated_results[window]['best_ensemble'][metric]
                uncal_val = uncalibrated_results[window]['best_ensemble'][metric]
                improvement = cal_val - uncal_val
                improvements.append(improvement)
            else:
                improvements.append(0)
        
        bars = ax2.bar(windows, improvements, color=['green' if x > 0 else 'red' for x in improvements], alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax2.set_title(f'{metric} - Calibrated vs Uncalibrated Improvement')
        ax2.set_ylabel('Improvement (Calibrated - Uncalibrated)')
        ax2.set_xlabel('Window')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, val in zip(bars, improvements):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + (0.001 if height >= 0 else -0.001),
                    f'{val:.3f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Calibrated vs Uncalibrated comparison saved to: {save_path}")

def plot_ensemble_comparison(results: dict, save_path: str, strategy: str = None, title_suffix: str = "", ensemble_comparison: bool = False):
    """Plot comparison between individual folds and ensemble, with option to focus on specific strategy or compare all."""
    windows = list(results.keys())
    metrics = OUTPUT_CONFIG["plot_metrics"]
    
    # Markers/colors for strategies (updated for calibrated strategies)
    strategy_styles = {
        'majority_vote_calibrated':  {'color': 'blue',   'marker': 's', 'label': 'Majority Vote'},
        'average_calibrated_probabilities': {'color': 'green',  'marker': 'D', 'label': 'Average'},
        'weighted_calibrated_average': {'color': 'orange', 'marker': 'P', 'label': 'Weighted'},
        'weighted_calibrated_probabilities_weighted_thresholds': {'color': 'purple', 'marker': 'X', 'label': 'Weighted+Threshold'},
        'average_raw_probabilities': {'color': 'gray', 'marker': 'o', 'label': 'Average (Raw)'},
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
            strategy_order = ['majority_vote_calibrated', 'average_calibrated_probabilities', 'weighted_calibrated_average', 'weighted_calibrated_probabilities_weighted_thresholds']
    else:
        if ensemble_comparison:
            # Plot all strategies for comparison
            strategy_order = ['majority_vote_calibrated', 'average_calibrated_probabilities', 'weighted_calibrated_average', 'weighted_calibrated_probabilities_weighted_thresholds']
        else:
            # Plot only the average strategy (cleaner visualization)
            strategy_order = ['average_calibrated_probabilities']
    
    # Adjust figure size based on number of strategies
    n_strategies = len(strategy_order)
    fig_width = 6 * len(metrics)
    fig_height = 8 if n_strategies <= 2 else 12
    
    fig, axes = plt.subplots(2, len(metrics), figsize=(fig_width, fig_height))
    fig.suptitle(f'Individual vs Ensemble Performance Comparison{title_suffix}{" - " + strategy.upper() if strategy else ""}', 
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
        
        # Overlay best ensemble as red star (if not already included and showing ensemble comparison)
        if ensemble_comparison and strategy != 'best':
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

def print_performance_summary(results: dict, title: str = "ENSEMBLE PERFORMANCE SUMMARY"):
    """Print a summary of ensemble performance."""
    print("\n" + "="*80)
    print(title)
    print("="*80)
    
    for window in results.keys():
        result = results[window]
        analysis = result['performance_analysis']
        
        print(f"\n📊 {window.upper()} WINDOW:")
        print("-" * 50)
        
        # Individual fold performances
        print("Individual Fold Performances:")
        for fold in result['individual_folds']:
            cal_status = "calibrated" if fold.get('calibrated', False) else "raw"
            print(f"  Fold {fold['fold']} ({cal_status}, threshold: {fold['threshold']:.4f}): "
                  f"TSS={fold['TSS']:.3f}, F1={fold['F1']:.3f}, MCC={fold['MCC']:.3f}")
        
        print(f"\nBest Ensemble Strategy: {result['thresholds']['best_strategy']}")
        print(f"Ensemble Performance: TSS={result['best_ensemble']['TSS']:.3f}, "
              f"F1={result['best_ensemble']['F1']:.3f}, MCC={result['best_ensemble']['MCC']:.3f}")
        
        # Calibration info if available
        if 'calibration_info' in result:
            cal_info = result['calibration_info']
            n_cal = cal_info.get('n_calibrated_folds', 0)
            n_total = cal_info.get('n_total_folds', 0)
            cal_types = cal_info.get('calibration_types', [])
            print(f"\nCalibration Status: {n_cal}/{n_total} folds calibrated")
            print(f"Calibration Types: {cal_types}")
        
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
    parser = argparse.ArgumentParser(description='Visualize calibrated ensemble results.')
    parser.add_argument('strategy', nargs='?', default=None, 
                       help='Optional. Specific strategy to focus on.')
    parser.add_argument('--calibrated', action='store_true', default=True,
                       help='Use calibrated ensemble results (default)')
    parser.add_argument('--compare', action='store_true',
                       help='Compare calibrated vs uncalibrated results')
    parser.add_argument('--config', type=str, default=None,
                       help='Path to a run-specific config .py (overrides default config.py)')
    parser.add_argument('--ensemble-comparison', action='store_true',
                       help='Show all ensemble methods for comparison (default: show only average)')
    args = parser.parse_args()
    
    # Load config
    global TASK_CONFIG, DATA_CONFIG, OUTPUT_CONFIG
    if args.config:
        cfg = load_config_module(args.config)
        TASK_CONFIG = cfg.TASK_CONFIG
        DATA_CONFIG = cfg.DATA_CONFIG
        OUTPUT_CONFIG = cfg.OUTPUT_CONFIG
        print(f"[visualize] Using config: {args.config}")
    else:
        import config
        TASK_CONFIG = config.TASK_CONFIG
        DATA_CONFIG = config.DATA_CONFIG
        OUTPUT_CONFIG = config.OUTPUT_CONFIG
        print("[visualize] Using default config.py")
    
    # Extract run name from config path for ablation runs
    run_name = None
    if args.config and "ablation" in args.config:
        run_name = os.path.splitext(os.path.basename(args.config))[0]
    
    # Initialize managers with overridden config
    path_manager = PathManager(
        task_name=TASK_CONFIG["name"],
        model_type=cfg.CURRENT_MODEL if args.config else None,
        dataset_name=TASK_CONFIG["data_prefix"],
        base_dir=OUTPUT_CONFIG["results_dir"],
        run_name=run_name,
        data_config=DATA_CONFIG
    )
    metrics_manager = MetricsManager(path_manager)
    
    print("📊 Calibrated Ensemble Results Visualization")
    print(f"Dataset: {path_manager.get_dataset_name()}")
    print(f"Task: {path_manager.get_task_name()}")
    print(f"Model: {path_manager.get_model_type()}")
    if args.strategy:
        print(f"Strategy: {args.strategy}")
    else:
        print("Strategy: All strategies (comparison)")
    
    if args.compare:
        # Load both result sets for comparison
        print("\n🔄 Loading both calibrated and uncalibrated results...")
        calibrated_results, uncalibrated_results = load_both_ensemble_results(path_manager)
        
        if calibrated_results and uncalibrated_results:
            # Print performance summaries
            print_performance_summary(calibrated_results, "CALIBRATED ENSEMBLE PERFORMANCE SUMMARY")
            print_performance_summary(uncalibrated_results, "UNCALIBRATED ENSEMBLE PERFORMANCE SUMMARY")
            
            # Generate comparison plots
            print("\n🎨 Generating comparison visualizations...")
            
            # Create ensemble subfolder in plots directory
            ensemble_plot_dir = os.path.join(path_manager.task_dir, "plots", "ensemble")
            os.makedirs(ensemble_plot_dir, exist_ok=True)
            
            # Calibrated vs uncalibrated comparison
            comparison_path = os.path.join(ensemble_plot_dir, f"{TASK_CONFIG['name']}_calibrated_vs_uncalibrated.png")
            plot_calibrated_vs_uncalibrated_comparison(calibrated_results, uncalibrated_results, comparison_path)
            
            # Individual plots for each type
            cal_boxplot_path = os.path.join(ensemble_plot_dir, f"{TASK_CONFIG['name']}_calibrated_ensemble_boxplots.png")
            plot_ensemble_boxplots(calibrated_results, cal_boxplot_path, args.strategy, " (Calibrated)", args.ensemble_comparison)
            
            uncal_boxplot_path = os.path.join(ensemble_plot_dir, f"{TASK_CONFIG['name']}_uncalibrated_ensemble_boxplots.png")
            plot_ensemble_boxplots(uncalibrated_results, uncal_boxplot_path, args.strategy, " (Uncalibrated)", args.ensemble_comparison)
            
            print(f"\n✅ Comparison visualization completed!")
            print(f"📁 Plots saved to: {ensemble_plot_dir}")
        else:
            print("❌ Cannot generate comparison - missing results files")
    else:
        # Load single result set
        if args.calibrated:
            # Try different possible filenames for calibrated results
            possible_files = [
                f"{TASK_CONFIG['name']}_ensemble_calibrated.json",
                f"{TASK_CONFIG['name']}_ensemble_calibrated_{path_manager.model_type}.json"
            ]
            results = None
            for filename in possible_files:
                results = load_ensemble_results(filename, path_manager)
                if results is not None:
                    break
            
            # If no calibrated results found, fall back to uncalibrated
            if results is None:
                print("⚠️ No calibrated results found, falling back to uncalibrated results")
                possible_files = [
                    f"{TASK_CONFIG['name']}_ensemble_unified.json",
                    f"{TASK_CONFIG['name']}_ensemble_unified_{path_manager.model_type}.json"
                ]
                for filename in possible_files:
                    results = load_ensemble_results(filename, path_manager)
                    if results is not None:
                        break
                title_suffix = " (Uncalibrated - Fallback)"
            else:
                title_suffix = " (Calibrated)"
        else:
            # Try different possible filenames for uncalibrated results
            possible_files = [
                f"{TASK_CONFIG['name']}_ensemble_unified.json",
                f"{TASK_CONFIG['name']}_ensemble_unified_{path_manager.model_type}.json"
            ]
            results = None
            for filename in possible_files:
                results = load_ensemble_results(filename, path_manager)
                if results is not None:
                    break
            title_suffix = " (Uncalibrated)"
        
        if results is None:
            return
        
        # Print performance summary
        print_performance_summary(results, f"ENSEMBLE PERFORMANCE SUMMARY{title_suffix}")
        
        # Generate plots
        print("\n🎨 Generating visualizations...")
        
        # Create ensemble subfolder in plots directory
        ensemble_plot_dir = os.path.join(path_manager.task_dir, "plots", "ensemble")
        os.makedirs(ensemble_plot_dir, exist_ok=True)
        
        # 1. Ensemble boxplots
        boxplot_path = os.path.join(ensemble_plot_dir, f"{TASK_CONFIG['name']}_ensemble_boxplots{title_suffix.replace(' ', '_').lower()}.png")
        plot_ensemble_boxplots(results, boxplot_path, args.strategy, title_suffix, args.ensemble_comparison)
        
        # 2. Individual vs ensemble comparison
        comparison_path = os.path.join(ensemble_plot_dir, f"{TASK_CONFIG['name']}_individual_vs_ensemble{title_suffix.replace(' ', '_').lower()}.png")
        plot_ensemble_comparison(results, comparison_path, args.strategy, title_suffix, args.ensemble_comparison)
        
        print(f"\n✅ Visualization completed!")
        print(f"📁 Plots saved to: {ensemble_plot_dir}")

if __name__ == "__main__":
    main()


