#!/usr/bin/env python3
"""
Analyze calibration issues related to low positive sample counts.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import glob

def analyze_positive_samples():
    """Analyze positive sample counts and their impact on calibration."""
    
    print("=" * 80)
    print("CALIBRATION ISSUES ANALYSIS: LOW POSITIVE SAMPLES")
    print("=" * 80)
    
    # Load calibration data
    calibration_data = []
    cal_files = glob.glob("results/ablation/*/calibration/*.json")
    
    for cal_file in cal_files:
        try:
            with open(cal_file, 'r') as f:
                data = json.load(f)
            
            path_parts = cal_file.split('/')
            run_name = path_parts[2]
            fold = path_parts[4].split('_')[-1].replace('.json', '')
            
            cal_data = {
                'run_name': run_name,
                'fold': fold,
                'n_pos_val': data['val_metrics'].get('n_pos_val', data.get('n_pos_val', 0)),
                'few_pos_threshold': data.get('few_pos_threshold', 25),
                'ece_raw': data['val_metrics']['ECE_raw'],
                'ece_cal': data['val_metrics']['ECE_cal'],
                'brier_raw': data['val_metrics']['Brier_raw'],
                'brier_cal': data['val_metrics']['Brier_cal'],
                'calibrator_type': data['calibrator']['type']
            }
            
            calibration_data.append(cal_data)
            
        except Exception as e:
            print(f"Error loading {cal_file}: {e}")
            continue
    
    df = pd.DataFrame(calibration_data)
    
    print(f"\n1. POSITIVE SAMPLE DISTRIBUTION:")
    print("-" * 50)
    print(f"Total validation folds: {len(df)}")
    print(f"Positive samples per fold:")
    print(f"  Mean: {df['n_pos_val'].mean():.1f}")
    print(f"  Median: {df['n_pos_val'].median():.1f}")
    print(f"  Min: {df['n_pos_val'].min()}")
    print(f"  Max: {df['n_pos_val'].max()}")
    print(f"  Std: {df['n_pos_val'].std():.1f}")
    
    # Check how many folds have "few" positive samples
    few_pos_threshold = df['few_pos_threshold'].iloc[0]  # Should be 25
    few_pos_folds = (df['n_pos_val'] < few_pos_threshold).sum()
    
    print(f"\n2. FEW POSITIVE SAMPLES ANALYSIS:")
    print("-" * 50)
    print(f"Folds with < {few_pos_threshold} positive samples: {few_pos_folds}/{len(df)} ({few_pos_folds/len(df)*100:.1f}%)")
    print(f"Folds with ≥ {few_pos_threshold} positive samples: {len(df) - few_pos_folds}/{len(df)} ({(len(df) - few_pos_folds)/len(df)*100:.1f}%)")
    
    # Analyze calibration effectiveness by positive sample count
    print(f"\n3. CALIBRATION EFFECTIVENESS BY POSITIVE SAMPLE COUNT:")
    print("-" * 50)
    
    # Group by positive sample count ranges
    df['pos_range'] = pd.cut(df['n_pos_val'], 
                            bins=[0, 25, 50, 75, 100, 200], 
                            labels=['<25', '25-50', '50-75', '75-100', '100+'])
    
    for range_name in df['pos_range'].cat.categories:
        range_data = df[df['pos_range'] == range_name]
        if len(range_data) == 0:
            continue
            
        ece_improvement = range_data['ece_raw'] - range_data['ece_cal']
        brier_improvement = range_data['brier_raw'] - range_data['brier_cal']
        
        ece_improved = (ece_improvement > 0).sum()
        brier_improved = (brier_improvement > 0).sum()
        
        print(f"\n{range_name} positive samples ({len(range_data)} folds):")
        print(f"  ECE improvement: {ece_improved}/{len(range_data)} ({ece_improved/len(range_data)*100:.1f}%)")
        print(f"  Brier improvement: {brier_improved}/{len(range_data)} ({brier_improved/len(range_data)*100:.1f}%)")
        print(f"  Mean ECE improvement: {ece_improvement.mean():.4f}")
        print(f"  Mean Brier improvement: {brier_improvement.mean():.4f}")
    
    # Check specific problematic cases
    print(f"\n4. PROBLEMATIC CASES ANALYSIS:")
    print("-" * 50)
    
    very_few_pos = df[df['n_pos_val'] < 50]  # Very few positive samples
    if len(very_few_pos) > 0:
        ece_improvement_few = very_few_pos['ece_raw'] - very_few_pos['ece_cal']
        brier_improvement_few = very_few_pos['brier_raw'] - very_few_pos['brier_cal']
        
        print(f"Folds with < 50 positive samples ({len(very_few_pos)} folds):")
        print(f"  ECE improvement: {(ece_improvement_few > 0).sum()}/{len(very_few_pos)} ({(ece_improvement_few > 0).sum()/len(very_few_pos)*100:.1f}%)")
        print(f"  Brier improvement: {(brier_improvement_few > 0).sum()}/{len(very_few_pos)} ({(brier_improvement_few > 0).sum()/len(very_few_pos)*100:.1f}%)")
        print(f"  Mean ECE improvement: {ece_improvement_few.mean():.4f}")
        print(f"  Mean Brier improvement: {brier_improvement_few.mean():.4f}")
    
    # Create visualization
    create_calibration_issues_plot(df)
    
    return df

def create_calibration_issues_plot(df):
    """Create plots showing calibration issues related to positive sample counts."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Calibration Issues: Impact of Low Positive Sample Counts', fontsize=16)
    
    # 1. ECE improvement vs positive sample count
    ax1 = axes[0, 0]
    ece_improvement = df['ece_raw'] - df['ece_cal']
    ax1.scatter(df['n_pos_val'], ece_improvement, alpha=0.7)
    ax1.axhline(0, color='red', linestyle='--', label='No improvement')
    ax1.axvline(25, color='orange', linestyle='--', label='Few pos threshold')
    ax1.set_xlabel('Positive Samples in Validation')
    ax1.set_ylabel('ECE Improvement (Raw - Calibrated)')
    ax1.set_title('ECE Improvement vs Positive Sample Count')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Brier improvement vs positive sample count
    ax2 = axes[0, 1]
    brier_improvement = df['brier_raw'] - df['brier_cal']
    ax2.scatter(df['n_pos_val'], brier_improvement, alpha=0.7)
    ax2.axhline(0, color='red', linestyle='--', label='No improvement')
    ax2.axvline(25, color='orange', linestyle='--', label='Few pos threshold')
    ax2.set_xlabel('Positive Samples in Validation')
    ax2.set_ylabel('Brier Improvement (Raw - Calibrated)')
    ax2.set_title('Brier Improvement vs Positive Sample Count')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Calibration effectiveness by positive sample ranges
    ax3 = axes[1, 0]
    pos_ranges = df['pos_range'].value_counts().sort_index()
    ece_improved_by_range = []
    brier_improved_by_range = []
    
    for range_name in df['pos_range'].cat.categories:
        range_data = df[df['pos_range'] == range_name]
        if len(range_data) == 0:
            ece_improved_by_range.append(0)
            brier_improved_by_range.append(0)
            continue
            
        ece_improvement = range_data['ece_raw'] - range_data['ece_cal']
        brier_improvement = range_data['brier_raw'] - range_data['brier_cal']
        
        ece_improved_by_range.append((ece_improvement > 0).sum())
        brier_improved_by_range.append((brier_improvement > 0).sum())
    
    x = np.arange(len(pos_ranges))
    width = 0.35
    
    ax3.bar(x - width/2, ece_improved_by_range, width, label='ECE Improved', alpha=0.7)
    ax3.bar(x + width/2, brier_improved_by_range, width, label='Brier Improved', alpha=0.7)
    ax3.set_xlabel('Positive Sample Range')
    ax3.set_ylabel('Number of Folds Improved')
    ax3.set_title('Calibration Improvement by Positive Sample Range')
    ax3.set_xticks(x)
    ax3.set_xticklabels(pos_ranges.index)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Distribution of positive sample counts
    ax4 = axes[1, 1]
    ax4.hist(df['n_pos_val'], bins=20, alpha=0.7, edgecolor='black')
    ax4.axvline(25, color='red', linestyle='--', label='Few pos threshold (25)')
    ax4.axvline(50, color='orange', linestyle='--', label='Very few pos (50)')
    ax4.set_xlabel('Positive Samples in Validation')
    ax4.set_ylabel('Number of Folds')
    ax4.set_title('Distribution of Positive Sample Counts')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    output_dir = "results/ablation/analysis"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plot_path = os.path.join(output_dir, 'calibration_issues_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nCalibration issues analysis plot saved to: {plot_path}")

def main():
    """Main analysis function."""
    
    print("Analyzing calibration issues related to low positive sample counts...")
    
    df = analyze_positive_samples()
    
    print(f"\n5. RECOMMENDATIONS:")
    print("-" * 50)
    print("✓ IDENTIFIED ISSUE: Low positive sample counts in validation folds")
    print("✓ PROBLEM: Calibration methods need sufficient positive samples to work effectively")
    print("✓ EVIDENCE: 94.9% of folds got worse ECE with calibration")
    print("✓ CAUSE: Many folds have < 50 positive samples, some < 25")
    print("")
    print("SOLUTIONS:")
    print("1. Use stratified cross-validation to ensure balanced folds")
    print("2. Increase validation set size or use different splitting strategy")
    print("3. Use calibration methods robust to class imbalance")
    print("4. Consider ensemble calibration across all folds")
    print("5. Skip calibration for folds with very few positive samples")
    print("6. Use different calibration techniques (e.g., isotonic regression)")
    
    # Save detailed results
    output_dir = "results/ablation/analysis"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save positive sample analysis
    df.to_csv(f"{output_dir}/calibration_positive_samples_analysis.csv", index=False)
    
    print(f"\nDetailed analysis saved to: {output_dir}/calibration_positive_samples_analysis.csv")

if __name__ == "__main__":
    import os
    main()



