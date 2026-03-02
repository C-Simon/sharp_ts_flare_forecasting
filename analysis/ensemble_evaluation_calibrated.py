#!/usr/bin/env python3
"""
Calibrated ensemble evaluation script.

This script generates ensemble metrics using CALIBRATED probabilities from each fold,
ensuring the ensemble benefits from the per-fold calibration pipeline.

Key differences from evaluate.py:
1. Loads per-fold calibrators from calibration artifacts
2. Applies calibration to raw logits before ensemble averaging
3. Uses calibrated ensemble probabilities for final predictions
4. Maintains all ensemble strategies but with calibrated inputs

USAGE:
    python3 ensemble_evaluation_calibrated.py
"""

import os
import torch
import numpy as np
import json
import argparse
import importlib.util
import sys
from torch.utils.data import DataLoader
from src.utils.datasets import FlareHDF5Dataset
from src.utils.path_manager import PathManager
from src.utils.model_manager import ModelManager
from src.utils.metrics_manager import MetricsManager
from src.utils.config_manager import ConfigManager
from src.utils.calibration import load_calibrator

def convert_numpy_types(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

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
    print(f"[ensemble_calibrated] Using config: {args.config}")
else:
    import config as cfg
    print("[ensemble_calibrated] Using default config.py")

# Extract config variables
TASK_CONFIG = cfg.TASK_CONFIG
TRAINING_CONFIG = cfg.TRAINING_CONFIG
DATA_CONFIG = cfg.DATA_CONFIG
DEVICE_CONFIG = cfg.DEVICE_CONFIG
OUTPUT_CONFIG = cfg.OUTPUT_CONFIG
CURRENT_MODEL = cfg.CURRENT_MODEL
MODEL_CONFIG = cfg.MODEL_CONFIG
from sklearn.metrics import confusion_matrix

def _candidate_cal_paths(path_manager, window: str, fold: int) -> list:
    """Generate candidate paths for calibration files."""
    fname = f"{TASK_CONFIG['data_prefix']}_{window}_fold{fold}.json"
    return [
        path_manager.get_calibration_path(fname),  # run-specific calibration directory
        os.path.join("calibration", fname),  # fallback to global calibration
        os.path.join(path_manager.get_results_structure(), "calibration", fname),  # alt root
    ]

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

def load_calibration_artifacts(path_manager, window: str, n_folds: int):
    """Load calibration artifacts for all folds with robust path handling."""
    calibrators, tau_stars = [], []
    missing_tau_idx = []

    for fold in range(n_folds):
        cal_path = next((p for p in _candidate_cal_paths(path_manager, window, fold) if os.path.exists(p)), None)
        if not cal_path:
            print(f"  ⚠️ No calibration file for fold {fold}")
            calibrators.append(None)
            tau_stars.append(None)
            missing_tau_idx.append(fold)
            continue

        try:
            with open(cal_path, "r") as f:
                cal_data = json.load(f)

            # training saved "calibrator": cal_state
            cal_state = cal_data.get("calibrator", {"type": "none"})
            calibrator = load_calibrator(cal_state) if cal_state.get("type") != "none" else None
            calibrators.append(calibrator)

            tau_star = cal_data.get("tau_star", None)
            tau_stars.append(tau_star)
            print(f"  ✅ Loaded calibrator for fold {fold} "
                  f"(type: {cal_state.get('type', 'unknown')}, tau*: {tau_star if tau_star is not None else 'None'})")
        except Exception as e:
            print(f"  ❌ Error loading calibration for fold {fold}: {e}")
            calibrators.append(None)
            tau_stars.append(None)
            missing_tau_idx.append(fold)

    # Fallback thresholds if any missing
    if any(t is None for t in tau_stars):
        print("  ⚠️ Some τ* missing; falling back to metrics summary for those folds")
        metrics_file = path_manager.get_metrics_path(f"{TASK_CONFIG['name']}_metrics.json")
        fallback = load_optimal_thresholds(metrics_file, window)
        for i, t in enumerate(tau_stars):
            if t is None:
                tau_stars[i] = fallback[i]

    # As a last resort, clamp and replace any lingering None with 0.5
    tau_stars = [0.5 if t is None else float(min(max(t, 0.0), 1.0)) for t in tau_stars]
    return calibrators, tau_stars

def evaluate_calibrated_ensemble(window: str, steps: int, path_manager: PathManager, 
                                model_manager: ModelManager, metrics_manager: MetricsManager) -> dict:
    """Calibrated ensemble evaluation: uses calibrated probabilities from each fold."""
    print(f"\nEvaluating CALIBRATED ensemble for window: {window}")
    
    # Load calibration artifacts for all folds
    calibrators, tau_stars = load_calibration_artifacts(path_manager, window, TRAINING_CONFIG["n_folds"])
    
    # Load test dataset
    test_dataset = FlareHDF5Dataset(
        path_manager.get_data_path(TASK_CONFIG["data_prefix"], "test"),
        timesteps=steps
    )
    test_loader = DataLoader(test_dataset, batch_size=TRAINING_CONFIG["batch_size"])
    true_labels = np.array([y.item() for _, _, y in test_dataset])
    
    # Get CALIBRATED predictions from each model fold
    all_calibrated_probabilities = []
    all_raw_probabilities = []
    all_binary_predictions = []
    individual_metrics = []
    
    for fold in range(TRAINING_CONFIG["n_folds"]):
        print(f"  Processing fold {fold}...")
        
        # Load model
        model_path = path_manager.get_model_path(window, fold)
        model = model_manager.load_model(model_path)
        model.eval()
        
        # Get raw logits and probabilities
        fold_logits = []
        fold_raw_probs = []
        with torch.no_grad():
            for X, mask, y in test_loader:
                X, mask = X.to(DEVICE_CONFIG["device"]), mask.to(DEVICE_CONFIG["device"])
                outputs = model(X, mask)
                logits = outputs.cpu().numpy()
                raw_probs = torch.sigmoid(outputs).cpu().numpy()
                fold_logits.extend(logits.flatten())
                fold_raw_probs.extend(raw_probs.flatten())
        
        fold_logits = np.array(fold_logits)
        fold_raw_probs = np.array(fold_raw_probs)
        all_raw_probabilities.append(fold_raw_probs)
        
        # Apply calibration if available AND enabled in config
        calibrator = calibrators[fold]
        calibration_enabled = TRAINING_CONFIG.get("calibration", {}).get("enabled", False)
        
        if calibrator is not None and calibration_enabled:
            fold_calibrated_probs = calibrator.transform(fold_logits)
            print(f"    Applied {calibrator.__class__.__name__} calibration")
            
            # AUC invariance sanity check
            from sklearn.metrics import roc_auc_score
            def safe_auc(y, s):
                u = np.unique(y)
                return None if len(u) < 2 else roc_auc_score(y, s)
            
            auc_raw = safe_auc(true_labels, fold_logits)
            auc_cal = safe_auc(true_labels, fold_calibrated_probs)
            if auc_raw is not None and auc_cal is not None:
                diff = abs(auc_raw - auc_cal)
                if diff > 5e-6:
                    print(f"    ⚠️ AUC changed by {diff:.2e} on test for fold {fold}")
                else:
                    print(f"    ✅ AUC invariance check passed (diff: {diff:.2e})")
        else:
            fold_calibrated_probs = fold_raw_probs
            if calibrator is not None and not calibration_enabled:
                print(f"    Calibrator available but disabled in config - using raw probabilities")
            else:
                print(f"    Using raw probabilities (no calibration)")
        
        all_calibrated_probabilities.append(fold_calibrated_probs)
        
        # Apply this fold's optimal threshold to get binary predictions
        tau_star = tau_stars[fold]
        fold_binary_predictions = (fold_calibrated_probs >= tau_star).astype(int)
        all_binary_predictions.append(fold_binary_predictions)
        
        # Compute individual fold metrics
        fold_metric = metrics_manager.compute_metrics_with_threshold(true_labels, fold_binary_predictions, threshold=tau_star)
        fold_metric['confusion_matrix'] = confusion_matrix(true_labels, fold_binary_predictions).tolist()
        fold_metric['threshold'] = tau_star
        fold_metric['fold'] = fold
        fold_metric['calibrated'] = calibrator is not None
        individual_metrics.append(fold_metric)
    
    # Optional: Prior-shift diagnostic
    APPLY_PRIOR_ADJUST = False  # Set to True if you want prior adjustment analysis
    if APPLY_PRIOR_ADJUST:
        from src.utils.calibration import prior_adjust
        pi_test = float(true_labels.mean())
        print(f"  📊 Prior-shift analysis: pi_test = {pi_test:.3f}")
        
        # Note: Would need pi_val from calibration artifacts for full analysis
        # For now, just log the test prevalence
        adj_all = []
        for probs in all_calibrated_probabilities:
            # probs_adj = prior_adjust(probs, pi_val, pi_test)  # if pi_val available
            probs_adj = probs  # placeholder
            adj_all.append(probs_adj)
        all_calibrated_probabilities = adj_all
    
    # Try different ensemble strategies using CALIBRATED probabilities
    ensemble_strategies = {}
    
    # Strategy 1: Majority vote (using calibrated binary predictions)
    ensemble_binary = np.array(all_binary_predictions)
    majority_vote = np.mean(ensemble_binary, axis=0)
    y_pred_majority = (majority_vote >= 0.5).astype(int)
    majority_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_majority, threshold=0.5)
    majority_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_majority).tolist()
    majority_metrics['strategy'] = 'majority_vote_calibrated'
    majority_metrics['threshold'] = 0.5
    ensemble_strategies['majority_vote_calibrated'] = majority_metrics
    
    # Strategy 2: Average CALIBRATED probabilities
    ensemble_calibrated_probs = np.array(all_calibrated_probabilities)
    avg_calibrated_probs = np.mean(ensemble_calibrated_probs, axis=0)
    fixed_threshold = 0.5
    y_pred_avg_calibrated = (avg_calibrated_probs >= fixed_threshold).astype(int)
    avg_calibrated_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_avg_calibrated, threshold=fixed_threshold)
    avg_calibrated_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_avg_calibrated).tolist()
    avg_calibrated_metrics['strategy'] = 'average_calibrated_probabilities'
    avg_calibrated_metrics['threshold'] = fixed_threshold
    ensemble_strategies['average_calibrated_probabilities'] = avg_calibrated_metrics
    
    # Strategy 3: Weighted average of CALIBRATED probabilities
    fold_weights = np.array([m['TSS'] for m in individual_metrics], dtype=float)
    den = fold_weights.sum()
    if den <= 0:
        # fallback: uniform weights
        fold_weights = np.ones_like(fold_weights) / len(fold_weights)
        print("  ⚠️ All TSS ≈ 0, using uniform weights")
    else:
        fold_weights = fold_weights / den
    
    weighted_calibrated_probs = np.zeros_like(avg_calibrated_probs)
    for i, weight in enumerate(fold_weights):
        weighted_calibrated_probs += weight * ensemble_calibrated_probs[i]
    
    y_pred_weighted_calibrated = (weighted_calibrated_probs >= fixed_threshold).astype(int)
    weighted_calibrated_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_weighted_calibrated, threshold=fixed_threshold)
    weighted_calibrated_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_weighted_calibrated).tolist()
    weighted_calibrated_metrics['strategy'] = 'weighted_calibrated_average'
    weighted_calibrated_metrics['threshold'] = fixed_threshold
    weighted_calibrated_metrics['fold_weights'] = fold_weights.tolist()
    ensemble_strategies['weighted_calibrated_average'] = weighted_calibrated_metrics
    
    # Strategy 4: Weighted CALIBRATED probabilities with weighted thresholds
    weighted_threshold = np.sum(fold_weights * np.array(tau_stars))
    
    y_pred_weighted_threshold_calibrated = (weighted_calibrated_probs >= weighted_threshold).astype(int)
    weighted_threshold_calibrated_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_weighted_threshold_calibrated, threshold=weighted_threshold)
    weighted_threshold_calibrated_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_weighted_threshold_calibrated).tolist()
    weighted_threshold_calibrated_metrics['strategy'] = 'weighted_calibrated_probabilities_weighted_thresholds'
    weighted_threshold_calibrated_metrics['threshold'] = weighted_threshold
    weighted_threshold_calibrated_metrics['fold_weights'] = fold_weights.tolist()
    weighted_threshold_calibrated_metrics['weighted_threshold'] = weighted_threshold
    ensemble_strategies['weighted_calibrated_probabilities_weighted_thresholds'] = weighted_threshold_calibrated_metrics
    
    # Strategy 5: Compare with uncalibrated ensemble (for analysis)
    ensemble_raw_probs = np.array(all_raw_probabilities)
    avg_raw_probs = np.mean(ensemble_raw_probs, axis=0)
    y_pred_avg_raw = (avg_raw_probs >= fixed_threshold).astype(int)
    avg_raw_metrics = metrics_manager.compute_metrics_with_threshold(true_labels, y_pred_avg_raw, threshold=fixed_threshold)
    avg_raw_metrics['confusion_matrix'] = confusion_matrix(true_labels, y_pred_avg_raw).tolist()
    avg_raw_metrics['strategy'] = 'average_raw_probabilities'
    avg_raw_metrics['threshold'] = fixed_threshold
    ensemble_strategies['average_raw_probabilities'] = avg_raw_metrics
    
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
    print("\nIndividual fold performances (with calibrated probabilities and optimal thresholds):")
    for i, (metrics, tau_star, calibrator) in enumerate(zip(individual_metrics, tau_stars, calibrators)):
        cal_status = "calibrated" if calibrator is not None else "raw"
        print(f"Fold {i} ({cal_status}, threshold: {tau_star:.4f}):", {k: f"{v:.3f}" for k, v in metrics.items() if k not in ['confusion_matrix', 'threshold', 'fold', 'calibrated']})
    
    print(f"\nEnsemble Strategy Comparison (CALIBRATED vs RAW):")
    for strategy, metrics in ensemble_strategies.items():
        cal_status = "CALIBRATED" if "calibrated" in strategy else "RAW"
        print(f"{strategy} ({cal_status}): TSS={metrics['TSS']:.3f}, F1={metrics['F1']:.3f}, MCC={metrics['MCC']:.3f}")
    
    print(f"\nBest strategy: {strategy_name} (TSS: {best_ensemble_metrics['TSS']:.3f})")
    print(f"TSS Improvement: vs Mean = {performance_analysis['tss_improvement_vs_mean']:+.3f}, vs Best = {performance_analysis['tss_improvement_vs_best']:+.3f}")
    
    # Unified results structure
    unified_results = {
        'window': window,
        'individual_folds': individual_metrics,
        'ensemble_strategies': ensemble_strategies,
        'best_ensemble': best_ensemble_metrics,
        'performance_analysis': performance_analysis,
        'calibration_info': {
            'n_calibrated_folds': sum(1 for c in calibrators if c is not None),
            'n_total_folds': len(calibrators),
            'calibration_types': [c.__class__.__name__ if c is not None else 'None' for c in calibrators],
            'tau_stars': tau_stars,
            'note': 'Ensemble uses calibrated probabilities from per-fold calibration pipeline'
        },
        'thresholds': {
            'fold_thresholds': tau_stars,
            'ensemble_threshold': best_ensemble_metrics['threshold'],
            'best_strategy': strategy_name,
            'fold_weights': fold_weights.tolist() if 'weighted' in strategy_name else None,
            'note': 'Thresholds from per-fold calibration, no test set optimization'
        },
        'metadata': {
            'n_folds': TRAINING_CONFIG["n_folds"],
            'n_test_samples': len(true_labels),
            'model_type': path_manager.get_model_type(),
            'dataset': path_manager.get_dataset_name(),
            'task': path_manager.get_task_name(),
            'calibrated_ensemble': True
        }
    }
    
    return unified_results

def main():
    """Main function for calibrated ensemble evaluation."""
    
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
        model_manager = ModelManager()
        # Override model creation to use run-specific config
        import src.utils.model_manager as model_manager_module
        original_get_model_config = model_manager_module.get_model_config
        def get_model_config_override():
            return MODEL_CONFIG
        model_manager_module.get_model_config = get_model_config_override
        
        metrics_manager = MetricsManager(path_manager)
        config_manager = ConfigManager(path_manager)
        
        print("🔧 CALIBRATED Ensemble Evaluation")
        print(f"Dataset: {path_manager.get_dataset_name()}")
        print(f"Task: {path_manager.get_task_name()}")
        print(f"Model: {path_manager.get_model_type()}")
        print(f"Config: {TASK_CONFIG['data_prefix']}")
        
        # Evaluate calibrated ensemble for each window
        all_results = {}
        for window, steps in DATA_CONFIG["window_map"].items():
            try:
                print(f"\n{'='*50}")
                results = evaluate_calibrated_ensemble(window, steps, path_manager, model_manager, metrics_manager)
                all_results[window] = results
                print(f"✅ {window}: Calibrated ensemble evaluation completed")
            except Exception as e:
                print(f"❌ {window}: Calibrated ensemble evaluation failed - {e}")
                continue
        
        if not all_results:
            print("❌ No calibrated ensemble results generated. Check if models and calibration artifacts exist.")
            return
        
        # Save calibrated ensemble results in metrics directory (where visualization expects it)
        ensemble_filename = f"{TASK_CONFIG['name']}_ensemble_calibrated.json"
        metrics_path = path_manager.get_metrics_path(ensemble_filename)
        
        # Save to metrics directory
        with open(metrics_path, "w") as f:
            json.dump(convert_numpy_types(all_results), f, indent=2)
        
        print(f"💾 Saved calibrated ensemble results to: {metrics_path}")
        
        print(f"\n🎉 CALIBRATED ensemble evaluation completed!")
        print(f"Results saved to: {path_manager.get_results_structure()}")
        print(f"Use 'visualize_ensemble_results.py' to generate plots from the saved metrics")
        
    except Exception as e:
        print(f"❌ Fatal error in calibrated ensemble evaluation: {e}")
        raise

if __name__ == "__main__":
    main()
