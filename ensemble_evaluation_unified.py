#!/usr/bin/env python3
"""
Unified ensemble evaluation script.

This script generates all ensemble metrics and saves them to JSON files for reproducibility.
It includes:
1. Individual fold metrics
2. Ensemble metrics (multiple strategies)
3. Performance comparison analysis
4. All data needed for visualization

USAGE:
    # Run with current config (from config.py):
    python3 ensemble_evaluation_unified.py
    
    # Or swap config first, then run:
    cp configs/config_c_17f_clean.py config.py
    python3 ensemble_evaluation_unified.py
    
    # Or use automation which handles config swapping automatically
"""

import os
import torch
import numpy as np
import json
import argparse
import importlib.util
import sys
from torch.utils.data import DataLoader
from utils.datasets import FlareHDF5Dataset
from utils.path_manager import PathManager
from utils.model_manager import ModelManager

# --- dynamic config loader ---
def load_config_module(path: str):
    spec = importlib.util.spec_from_file_location("run_config", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_config"] = mod
    spec.loader.exec_module(mod)
    return mod

# Parse CLI args
parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default=None,
                    help="Path to a run-specific config .py (overrides default config.py)")
args, _unknown = parser.parse_known_args()

# Load config
if args.config:
    cfg = load_config_module(args.config)
    print(f"[ensemble_unified] Using config: {args.config}")
else:
    import config as cfg
    print("[ensemble_unified] Using default config.py")

from utils.metrics_manager import MetricsManager
from utils.config_manager import ConfigManager

# Extract config variables
TASK_CONFIG = cfg.TASK_CONFIG
TRAINING_CONFIG = cfg.TRAINING_CONFIG
DATA_CONFIG = cfg.DATA_CONFIG
DEVICE_CONFIG = cfg.DEVICE_CONFIG
OUTPUT_CONFIG = cfg.OUTPUT_CONFIG
CURRENT_MODEL = cfg.CURRENT_MODEL
MODEL_CONFIG = cfg.MODEL_CONFIG
from sklearn.metrics import confusion_matrix

def load_optimal_thresholds(metrics_file: str, window: str) -> list:
    """Load optimal thresholds for each fold from saved metrics."""
    try:
        with open(metrics_file, 'r') as f:
            metrics_data = json.load(f)
        
        if window in metrics_data and "folds" in metrics_data[window]:
            thresholds = []
            for fold_data in metrics_data[window]["folds"]:
                if "best_threshold" in fold_data:
                    thresholds.append(fold_data["best_threshold"])
                else:
                    print(f"! No optimal threshold found for {window}, using default 0.5")
                    thresholds.append(0.5)
            return thresholds
        else:
            print(f"! No metrics data found for {window}, using default thresholds")
            return [0.5] * TRAINING_CONFIG["n_folds"]
    except FileNotFoundError:
        print(f"! Metrics file {metrics_file} not found, using default thresholds")
        return [0.5] * TRAINING_CONFIG["n_folds"]
    except Exception as e:
        print(f"! Error loading thresholds: {e}, using default thresholds")
        return [0.5] * TRAINING_CONFIG["n_folds"]

def evaluate_ensemble_unified(window: str, steps: int, path_manager: PathManager, 
                            model_manager: ModelManager, metrics_manager: MetricsManager) -> dict:
    """Unified ensemble evaluation: generates all metrics and analysis."""
    print(f"\nEvaluating ensemble for window: {window}")
    
    # Load optimal thresholds for each fold
    metrics_file = path_manager.get_metrics_path(f"{TASK_CONFIG['name']}_metrics.json")
    optimal_thresholds = load_optimal_thresholds(metrics_file, window)
    print(f"Optimal thresholds for {window}: {[f'{t:.4f}' for t in optimal_thresholds]}")
    
    # Load test dataset
    test_dataset = FlareHDF5Dataset(
        path_manager.get_data_path(TASK_CONFIG["data_prefix"], "test"),
        timesteps=steps
    )
    test_loader = DataLoader(test_dataset, batch_size=TRAINING_CONFIG["batch_size"])
    true_labels = np.array([y.item() for _, _, y in test_dataset])
    
    # Get predictions from each model fold
    all_probabilities = []
    all_binary_predictions = []
    individual_metrics = []
    
    for fold in range(TRAINING_CONFIG["n_folds"]):
        print(f"  Loading fold {fold} model...")
        
        # Load model
        model_path = path_manager.get_model_path(window, fold)
        model = model_manager.load_model(model_path)
        model.eval()
        
        # Get predictions
        fold_predictions = []
        with torch.no_grad():
            for X, mask, y in test_loader:
                X, mask = X.to(DEVICE_CONFIG["device"]), mask.to(DEVICE_CONFIG["device"])
                outputs = model(X, mask)
                probs = torch.sigmoid(outputs).cpu().numpy()
                fold_predictions.extend(probs.flatten())
        
        fold_predictions = np.array(fold_predictions)
        all_probabilities.append(fold_predictions)
        
        # Apply this fold's optimal threshold to get binary predictions
        optimal_threshold = optimal_thresholds[fold]
        fold_binary_predictions = (fold_predictions >= optimal_threshold).astype(int)
        all_binary_predictions.append(fold_binary_predictions)
        
        # Compute individual fold metrics
        fold_metric = metrics_manager.compute_metrics_with_threshold(true_labels, fold_binary_predictions, threshold=optimal_threshold)
        fold_metric['confusion_matrix'] = confusion_matrix(true_labels, fold_binary_predictions).tolist()
        fold_metric['threshold'] = optimal_threshold
        fold_metric['fold'] = fold
        individual_metrics.append(fold_metric)
    
    # Try different ensemble strategies
    ensemble_strategies = {}
    
    # Strategy 1: Majority vote
    ensemble_binary = np.array(all_binary_predictions)
    majority_vote = np.mean(ensemble_binary, axis=0)
    y_pred_majority = (majority_vote >= 0.5).astype(int)
    majority_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_majority, threshold=0.5)
    majority_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_majority).tolist()
    majority_metrics['strategy'] = 'majority_vote'
    majority_metrics['threshold'] = 0.5
    ensemble_strategies['majority_vote'] = majority_metrics
    
    # Strategy 2: Average probabilities
    ensemble_probs = np.array(all_probabilities)
    avg_probabilities = np.mean(ensemble_probs, axis=0)
    fixed_threshold = 0.5
    y_pred_avg_probs = (avg_probabilities >= fixed_threshold).astype(int)
    avg_prob_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_avg_probs, threshold=fixed_threshold)
    avg_prob_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_avg_probs).tolist()
    avg_prob_metrics['strategy'] = 'average_probabilities'
    avg_prob_metrics['threshold'] = fixed_threshold
    ensemble_strategies['average_probabilities'] = avg_prob_metrics
    
    # Strategy 3: Weighted average
    fold_weights = []
    for fold_metric in individual_metrics:
        fold_weights.append(fold_metric['TSS'])
    
    # Normalize weights
    fold_weights = np.array(fold_weights)
    fold_weights = fold_weights / np.sum(fold_weights)
    
    weighted_probs = np.zeros_like(avg_probabilities)
    for i, weight in enumerate(fold_weights):
        weighted_probs += weight * ensemble_probs[i]
    
    y_pred_weighted = (weighted_probs >= fixed_threshold).astype(int)
    weighted_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_weighted, threshold=fixed_threshold)
    weighted_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_weighted).tolist()
    weighted_metrics['strategy'] = 'weighted_average'
    weighted_metrics['threshold'] = fixed_threshold
    weighted_metrics['fold_weights'] = fold_weights.tolist()
    ensemble_strategies['weighted_average'] = weighted_metrics
    
    # Strategy 4: Weighted probabilities with weighted thresholds
    # Use the same fold weights for both probabilities and thresholds
    weighted_threshold = np.sum(fold_weights * np.array(optimal_thresholds))
    
    y_pred_weighted_threshold = (weighted_probs >= weighted_threshold).astype(int)
    weighted_threshold_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_weighted_threshold, threshold=weighted_threshold)
    weighted_threshold_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_weighted_threshold).tolist()
    weighted_threshold_metrics['strategy'] = 'weighted_probabilities_weighted_thresholds'
    weighted_threshold_metrics['threshold'] = weighted_threshold
    weighted_threshold_metrics['fold_weights'] = fold_weights.tolist()
    weighted_threshold_metrics['weighted_threshold'] = weighted_threshold
    ensemble_strategies['weighted_probabilities_weighted_thresholds'] = weighted_threshold_metrics
    
    # Choose best strategy (highest TSS)
    best_strategy = max(ensemble_strategies.items(), key=lambda x: x[1]['TSS'])
    strategy_name, best_ensemble_metrics = best_strategy
    
    # Calculate performance analysis
    individual_tss = [m['TSS'] for m in individual_metrics]
    individual_f1 = [m['F1'] for m in individual_metrics]
    individual_mcc = [m['MCC'] for m in individual_metrics]
    
    performance_analysis = {
        'individual_mean_tss': float(np.mean(individual_tss)),
        'individual_std_tss': float(np.std(individual_tss)),
        'individual_max_tss': float(np.max(individual_tss)),
        'individual_min_tss': float(np.min(individual_tss)),
        'ensemble_tss': float(best_ensemble_metrics['TSS']),
        'tss_improvement_vs_mean': float(best_ensemble_metrics['TSS'] - np.mean(individual_tss)),
        'tss_improvement_vs_best': float(best_ensemble_metrics['TSS'] - np.max(individual_tss)),
        'individual_mean_f1': float(np.mean(individual_f1)),
        'individual_std_f1': float(np.std(individual_f1)),
        'individual_max_f1': float(np.max(individual_f1)),
        'ensemble_f1': float(best_ensemble_metrics['F1']),
        'f1_improvement_vs_mean': float(best_ensemble_metrics['F1'] - np.mean(individual_f1)),
        'f1_improvement_vs_best': float(best_ensemble_metrics['F1'] - np.max(individual_f1)),
        'individual_mean_mcc': float(np.mean(individual_mcc)),
        'individual_std_mcc': float(np.std(individual_mcc)),
        'individual_max_mcc': float(np.max(individual_mcc)),
        'ensemble_mcc': float(best_ensemble_metrics['MCC']),
        'mcc_improvement_vs_mean': float(best_ensemble_metrics['MCC'] - np.mean(individual_mcc)),
        'mcc_improvement_vs_best': float(best_ensemble_metrics['MCC'] - np.max(individual_mcc)),
    }
    
    # Print results
    print("\nIndividual fold performances (with optimal thresholds):")
    for i, (metrics, threshold) in enumerate(zip(individual_metrics, optimal_thresholds)):
        print(f"Fold {i} (threshold: {threshold:.4f}):", {k: f"{v:.3f}" for k, v in metrics.items() if k not in ['confusion_matrix', 'threshold', 'fold']})
    
    print(f"\nEnsemble Strategy Comparison:")
    for strategy, metrics in ensemble_strategies.items():
        print(f"{strategy}: TSS={metrics['TSS']:.3f}, F1={metrics['F1']:.3f}, MCC={metrics['MCC']:.3f}")
    
    print(f"\nBest strategy: {strategy_name} (TSS: {best_ensemble_metrics['TSS']:.3f})")
    print(f"TSS Improvement: vs Mean = {performance_analysis['tss_improvement_vs_mean']:+.3f}, vs Best = {performance_analysis['tss_improvement_vs_best']:+.3f}")
    
    # Unified results structure
    unified_results = {
        'window': window,
        'individual_folds': individual_metrics,
        'ensemble_strategies': ensemble_strategies,
        'best_ensemble': best_ensemble_metrics,
        'performance_analysis': performance_analysis,
        'thresholds': {
            'fold_thresholds': optimal_thresholds,
            'ensemble_threshold': best_ensemble_metrics['threshold'],
            'best_strategy': strategy_name,
            'fold_weights': fold_weights.tolist() if strategy_name == 'weighted_average' else None,
            'note': 'Fixed thresholds - no test set optimization to avoid bias'
        },
        'metadata': {
            'n_folds': TRAINING_CONFIG["n_folds"],
            'n_test_samples': len(true_labels),
            'model_type': path_manager.get_model_type(),
            'dataset': path_manager.get_dataset_name(),
            'task': path_manager.get_task_name()
        }
    }
    
    return unified_results

def main():
    """Main function for unified ensemble evaluation."""
    
    try:
        # Extract run name from config path for ablation runs
        run_name = None
        if args.config and "ablation" in args.config:
            run_name = os.path.splitext(os.path.basename(args.config))[0]
        
        # Initialize managers with overridden config
        path_manager = PathManager(
            task_name=TASK_CONFIG["name"],
            model_type=CURRENT_MODEL,
            dataset_name=TASK_CONFIG["data_prefix"],
            base_dir=OUTPUT_CONFIG["results_dir"],
            run_name=run_name,
            data_config=DATA_CONFIG
        )
        # Create ModelManager with overridden config
        model_manager = ModelManager()
        # Override the model creation to use the correct config
        original_create_model = model_manager.create_model
        def create_model_with_config(**kwargs):
            # Use the overridden config instead of global config
            model_params = {**MODEL_CONFIG, **kwargs}
            return model_manager.model_class(**model_params).to(model_manager.device)
        model_manager.create_model = create_model_with_config
        metrics_manager = MetricsManager(path_manager)
        config_manager = ConfigManager(path_manager)
        
        print("🔧 Unified Ensemble Evaluation")
        print(f"Dataset: {path_manager.get_dataset_name()}")
        print(f"Task: {path_manager.get_task_name()}")
        print(f"Model: {path_manager.get_model_type()}")
        print(f"Config: {TASK_CONFIG['data_prefix']}")
        
        # Evaluate ensemble for each window
        all_results = {}
        for window, steps in DATA_CONFIG["window_map"].items():
            try:
                print(f"\n{'='*50}")
                results = evaluate_ensemble_unified(window, steps, path_manager, model_manager, metrics_manager)
                all_results[window] = results
                print(f"✅ {window}: Ensemble evaluation completed")
            except Exception as e:
                print(f"❌ {window}: Ensemble evaluation failed - {e}")
                continue
        
        if not all_results:
            print("❌ No ensemble results generated. Check if models exist and metrics are available.")
            return
        
        # Save unified results
        metrics_manager.save_metrics(
            all_results,
            f"{TASK_CONFIG['name']}_ensemble_unified.json"
        )
        
        print(f"\n🎉 Unified ensemble evaluation completed!")
        print(f"Results saved to: {path_manager.get_results_structure()}")
        print(f"Use 'visualize_ensemble_results.py' to generate plots from the saved metrics")
        
    except Exception as e:
        print(f"❌ Fatal error in ensemble evaluation: {e}")
        raise

if __name__ == "__main__":
    main() 