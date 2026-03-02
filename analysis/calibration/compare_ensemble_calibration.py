#!/usr/bin/env python3
"""
Compare calibrated vs uncalibrated ensemble performance.

This script runs both ensemble evaluation methods and compares their performance,
showing the impact of calibration on ensemble predictions.

USAGE:
    python3 compare_ensemble_calibration.py
"""

import os
import json
import numpy as np
from src.utils.path_manager import PathManager
from config import TASK_CONFIG

def load_ensemble_results(results_dir: str, filename: str) -> dict:
    """Load ensemble results from JSON file."""
    filepath = os.path.join(results_dir, "metrics", filename)
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"❌ Results file not found: {filepath}")
        return None
    except Exception as e:
        print(f"❌ Error loading results: {e}")
        return None

def compare_ensemble_performance(calibrated_results: dict, uncalibrated_results: dict) -> None:
    """Compare calibrated vs uncalibrated ensemble performance."""
    print("\n" + "="*80)
    print("CALIBRATED vs UNCALIBRATED ENSEMBLE COMPARISON")
    print("="*80)
    
    if not calibrated_results or not uncalibrated_results:
        print("❌ Cannot compare - missing results files")
        return
    
    # Compare each window
    for window in calibrated_results.keys():
        if window not in uncalibrated_results:
            print(f"⚠️ Window {window} not found in uncalibrated results")
            continue
            
        print(f"\n📊 WINDOW: {window}")
        print("-" * 50)
        
        cal_data = calibrated_results[window]
        uncal_data = uncalibrated_results[window]
        
        # Individual fold comparison
        cal_folds = cal_data.get('individual_folds', [])
        uncal_folds = uncal_data.get('individual_folds', [])
        
        if cal_folds and uncal_folds:
            cal_tss = [f['TSS'] for f in cal_folds]
            uncal_tss = [f['TSS'] for f in uncal_folds]
            
            print(f"Individual Folds TSS:")
            print(f"  Calibrated:   {np.mean(cal_tss):.3f} ± {np.std(cal_tss):.3f}")
            print(f"  Uncalibrated: {np.mean(uncal_tss):.3f} ± {np.std(uncal_tss):.3f}")
            print(f"  Improvement:  {np.mean(cal_tss) - np.mean(uncal_tss):+.3f}")
        
        # Best ensemble comparison
        cal_best = cal_data.get('best_ensemble', {})
        uncal_best = uncal_data.get('best_ensemble', {})
        
        if cal_best and uncal_best:
            print(f"\nBest Ensemble Strategy:")
            print(f"  Calibrated:   {cal_best.get('strategy', 'unknown')} - TSS: {cal_best.get('TSS', 0):.3f}")
            print(f"  Uncalibrated: {uncal_best.get('strategy', 'unknown')} - TSS: {uncal_best.get('TSS', 0):.3f}")
            print(f"  TSS Improvement: {cal_best.get('TSS', 0) - uncal_best.get('TSS', 0):+.3f}")
            
            # Other metrics
            for metric in ['F1', 'MCC', 'Precision', 'Recall']:
                if metric in cal_best and metric in uncal_best:
                    cal_val = cal_best[metric]
                    uncal_val = uncal_best[metric]
                    improvement = cal_val - uncal_val
                    print(f"  {metric:>10}: {cal_val:.3f} vs {uncal_val:.3f} ({improvement:+.3f})")
        
        # Calibration info
        cal_info = cal_data.get('calibration_info', {})
        if cal_info:
            n_cal = cal_info.get('n_calibrated_folds', 0)
            n_total = cal_info.get('n_total_folds', 0)
            cal_types = cal_info.get('calibration_types', [])
            print(f"\nCalibration Status:")
            print(f"  Calibrated folds: {n_cal}/{n_total}")
            print(f"  Calibration types: {cal_types}")

def main():
    """Main comparison function."""
    print("🔍 Ensemble Calibration Comparison")
    
    # Initialize path manager
    path_manager = PathManager()
    results_dir = path_manager.get_results_structure()
    
    # Load both result sets
    print("Loading results...")
    calibrated_results = load_ensemble_results(results_dir, f"{TASK_CONFIG['name']}_ensemble_calibrated.json")
    uncalibrated_results = load_ensemble_results(results_dir, f"{TASK_CONFIG['name']}_ensemble_unified.json")
    
    # Compare performance
    compare_ensemble_performance(calibrated_results, uncalibrated_results)
    
    print(f"\n💡 Key Insights:")
    print(f"  • Calibrated ensemble uses per-fold calibration artifacts")
    print(f"  • Uncalibrated ensemble uses raw sigmoid probabilities")
    print(f"  • Calibration should improve probability reliability and ensemble performance")
    print(f"  • Check individual fold improvements to see calibration impact")

if __name__ == "__main__":
    main()








