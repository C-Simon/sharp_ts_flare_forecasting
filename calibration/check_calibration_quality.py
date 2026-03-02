#!/usr/bin/env python3
"""
Check if models are already well-calibrated for this task.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import glob

def load_calibration_data():
    """Load all calibration data from ablation results."""
    
    calibration_data = []
    
    # Find all calibration files
    cal_files = glob.glob("results/ablation/*/calibration/*.json")
    
    for cal_file in cal_files:
        try:
            with open(cal_file, 'r') as f:
                data = json.load(f)
            
            # Extract run info from path
            path_parts = cal_file.split('/')
            run_name = path_parts[2]
            fold = path_parts[4].split('_')[-1].replace('.json', '')
            
            # Extract calibration metrics
            cal_data = {
                'run_name': run_name,
                'fold': fold,
                'ece_raw': data['val_metrics']['ECE_raw'],
                'ece_cal': data['val_metrics']['ECE_cal'],
                'brier_raw': data['val_metrics']['Brier_raw'],
                'brier_cal': data['val_metrics']['Brier_cal'],
                'tau_star': data['tau_star'],
                'calibrator_type': data['calibrator']['type']
            }
            
            calibration_data.append(cal_data)
            
        except Exception as e:
            print(f"Error loading {cal_file}: {e}")
            continue
    
    return pd.DataFrame(calibration_data)

def analyze_calibration_quality(df):
    """Analyze calibration quality metrics."""
    
    print("=" * 80)
    print("CALIBRATION QUALITY ANALYSIS")
    print("=" * 80)
    
    # 1. Overall ECE and Brier Score statistics
    print("\n1. OVERALL CALIBRATION METRICS:")
    print("-" * 50)
    print(f"Raw ECE:     {df['ece_raw'].mean():.4f} ± {df['ece_raw'].std():.4f}")
    print(f"Calibrated ECE: {df['ece_cal'].mean():.4f} ± {df['ece_cal'].std():.4f}")
    print(f"Raw Brier:   {df['brier_raw'].mean():.4f} ± {df['brier_raw'].std():.4f}")
    print(f"Calibrated Brier: {df['brier_cal'].mean():.4f} ± {df['brier_cal'].std():.4f}")
    
    # 2. Calibration improvement analysis
    print("\n2. CALIBRATION IMPROVEMENT:")
    print("-" * 50)
    ece_improvement = df['ece_raw'] - df['ece_cal']
    brier_improvement = df['brier_raw'] - df['brier_cal']
    
    print(f"ECE Improvement:  {ece_improvement.mean():.4f} ± {ece_improvement.std():.4f}")
    print(f"Brier Improvement: {brier_improvement.mean():.4f} ± {brier_improvement.std():.4f}")
    
    # 3. How many runs actually improved?
    ece_improved = (ece_improvement > 0).sum()
    brier_improved = (brier_improvement > 0).sum()
    total_runs = len(df)
    
    print(f"\nRuns with ECE improvement: {ece_improved}/{total_runs} ({ece_improved/total_runs*100:.1f}%)")
    print(f"Runs with Brier improvement: {brier_improved}/{total_runs} ({brier_improved/total_runs*100:.1f}%)")
    
    # 4. Calibration quality thresholds
    print("\n3. CALIBRATION QUALITY ASSESSMENT:")
    print("-" * 50)
    
    # ECE thresholds (commonly used)
    ece_excellent = (df['ece_raw'] < 0.05).sum()
    ece_good = ((df['ece_raw'] >= 0.05) & (df['ece_raw'] < 0.1)).sum()
    ece_fair = ((df['ece_raw'] >= 0.1) & (df['ece_raw'] < 0.2)).sum()
    ece_poor = (df['ece_raw'] >= 0.2).sum()
    
    print("Raw ECE Quality Distribution:")
    print(f"  Excellent (<0.05): {ece_excellent} runs ({ece_excellent/total_runs*100:.1f}%)")
    print(f"  Good (0.05-0.1):   {ece_good} runs ({ece_good/total_runs*100:.1f}%)")
    print(f"  Fair (0.1-0.2):    {ece_fair} runs ({ece_fair/total_runs*100:.1f}%)")
    print(f"  Poor (≥0.2):       {ece_poor} runs ({ece_poor/total_runs*100:.1f}%)")
    
    # 5. Check if models are already well-calibrated
    print("\n4. WELL-CALIBRATED MODEL ASSESSMENT:")
    print("-" * 50)
    
    well_calibrated = (df['ece_raw'] < 0.1).sum()
    print(f"Models with ECE < 0.1 (well-calibrated): {well_calibrated}/{total_runs} ({well_calibrated/total_runs*100:.1f}%)")
    
    if well_calibrated / total_runs > 0.5:
        print("✓ MAJORITY of models are already well-calibrated!")
        print("  → Additional calibration may be unnecessary or harmful")
    else:
        print("✗ Most models need calibration improvement")
        print("  → Calibration methods need investigation")
    
    return df, ece_improvement, brier_improvement

def create_calibration_plots(df, ece_improvement, brier_improvement, output_dir="results/ablation/analysis"):
    """Create comprehensive calibration analysis plots."""
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Comprehensive Calibration Quality Analysis', fontsize=16)
    
    # 1. ECE Raw vs Calibrated
    ax1 = axes[0, 0]
    ax1.scatter(df['ece_raw'], df['ece_cal'], alpha=0.7)
    ax1.plot([0, 0.3], [0, 0.3], 'r--', label='No change')
    ax1.set_xlabel('Raw ECE')
    ax1.set_ylabel('Calibrated ECE')
    ax1.set_title('ECE: Raw vs Calibrated')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Brier Score Raw vs Calibrated
    ax2 = axes[0, 1]
    ax2.scatter(df['brier_raw'], df['brier_cal'], alpha=0.7)
    ax2.plot([0, 0.2], [0, 0.2], 'r--', label='No change')
    ax2.set_xlabel('Raw Brier Score')
    ax2.set_ylabel('Calibrated Brier Score')
    ax2.set_title('Brier Score: Raw vs Calibrated')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. ECE Improvement Distribution
    ax3 = axes[0, 2]
    ax3.hist(ece_improvement, bins=20, alpha=0.7, edgecolor='black')
    ax3.axvline(0, color='red', linestyle='--', label='No improvement')
    ax3.set_xlabel('ECE Improvement (Raw - Calibrated)')
    ax3.set_ylabel('Frequency')
    ax3.set_title('ECE Improvement Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Brier Score Improvement Distribution
    ax4 = axes[1, 0]
    ax4.hist(brier_improvement, bins=20, alpha=0.7, edgecolor='black')
    ax4.axvline(0, color='red', linestyle='--', label='No improvement')
    ax4.set_xlabel('Brier Improvement (Raw - Calibrated)')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Brier Score Improvement Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. ECE Quality Categories
    ax5 = axes[1, 1]
    ece_categories = []
    for ece in df['ece_raw']:
        if ece < 0.05:
            ece_categories.append('Excellent (<0.05)')
        elif ece < 0.1:
            ece_categories.append('Good (0.05-0.1)')
        elif ece < 0.2:
            ece_categories.append('Fair (0.1-0.2)')
        else:
            ece_categories.append('Poor (≥0.2)')
    
    category_counts = pd.Series(ece_categories).value_counts()
    ax5.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%')
    ax5.set_title('Raw ECE Quality Distribution')
    
    # 6. Calibration Effectiveness
    ax6 = axes[1, 2]
    ece_improved = (ece_improvement > 0).sum()
    ece_worsened = (ece_improvement < 0).sum()
    ece_unchanged = (ece_improvement == 0).sum()
    
    effectiveness_data = [ece_improved, ece_worsened, ece_unchanged]
    effectiveness_labels = ['Improved', 'Worsened', 'Unchanged']
    colors = ['green', 'red', 'gray']
    
    ax6.bar(effectiveness_labels, effectiveness_data, color=colors, alpha=0.7)
    ax6.set_ylabel('Number of Runs')
    ax6.set_title('Calibration Effectiveness (ECE)')
    ax6.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(effectiveness_data):
        ax6.text(i, v + 0.5, str(v), ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Save the plot
    plot_path = os.path.join(output_dir, 'calibration_quality_comprehensive.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nComprehensive calibration analysis plot saved to: {plot_path}")

def main():
    """Main analysis function."""
    
    print("Loading calibration data from ablation results...")
    df = load_calibration_data()
    
    if df.empty:
        print("No calibration data found!")
        return
    
    print(f"Loaded {len(df)} calibration measurements")
    
    # Analyze calibration quality
    df, ece_improvement, brier_improvement = analyze_calibration_quality(df)
    
    # Create plots
    create_calibration_plots(df, ece_improvement, brier_improvement)
    
    # Save detailed results
    output_dir = "results/ablation/analysis"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save raw data
    df.to_csv(f"{output_dir}/calibration_raw_data.csv", index=False)
    
    # Save summary
    summary = {
        'total_runs': len(df),
        'ece_raw_mean': df['ece_raw'].mean(),
        'ece_raw_std': df['ece_raw'].std(),
        'ece_cal_mean': df['ece_cal'].mean(),
        'ece_cal_std': df['ece_cal'].std(),
        'ece_improvement_mean': ece_improvement.mean(),
        'ece_improvement_std': ece_improvement.std(),
        'brier_raw_mean': df['brier_raw'].mean(),
        'brier_raw_std': df['brier_raw'].std(),
        'brier_cal_mean': df['brier_cal'].mean(),
        'brier_cal_std': df['brier_cal'].std(),
        'brier_improvement_mean': brier_improvement.mean(),
        'brier_improvement_std': brier_improvement.std(),
        'well_calibrated_count': (df['ece_raw'] < 0.1).sum(),
        'well_calibrated_pct': (df['ece_raw'] < 0.1).sum() / len(df) * 100,
        'ece_improved_count': (ece_improvement > 0).sum(),
        'ece_improved_pct': (ece_improvement > 0).sum() / len(df) * 100
    }
    
    # Convert numpy types to Python types for JSON serialization
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj
    
    summary_clean = {k: convert_numpy_types(v) for k, v in summary.items()}
    
    with open(f"{output_dir}/calibration_quality_summary.json", 'w') as f:
        json.dump(summary_clean, f, indent=2)
    
    print(f"\nDetailed results saved to: {output_dir}/")
    print("Files created:")
    print("- calibration_raw_data.csv")
    print("- calibration_quality_summary.json")
    print("- calibration_quality_comprehensive.png")

if __name__ == "__main__":
    import os
    main()
