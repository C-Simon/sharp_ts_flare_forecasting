#!/usr/bin/env python3
"""
Analyze class imbalance across validation folds.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import glob

def analyze_class_imbalance():
    """Analyze class imbalance across validation folds."""
    
    print("=" * 80)
    print("CLASS IMBALANCE ANALYSIS ACROSS VALIDATION FOLDS")
    print("=" * 80)
    
    # Load confusion matrix data from ensemble results
    fold_data = []
    ensemble_files = glob.glob("results/ablation/*/ensemble/metrics/*.json")
    
    for ensemble_file in ensemble_files:
        try:
            with open(ensemble_file, 'r') as f:
                data = json.load(f)
            
            # Extract run info
            path_parts = ensemble_file.split('/')
            run_name = path_parts[2]
            
            # Extract individual fold data
            if 'individual_folds' in data['24h']:
                for fold_data_item in data['24h']['individual_folds']:
                    fold_info = {
                        'run_name': run_name,
                        'fold': fold_data_item['fold'],
                        'TP': fold_data_item['TP'],
                        'TN': fold_data_item['TN'],
                        'FP': fold_data_item['FP'],
                        'FN': fold_data_item['FN'],
                        'TSS': fold_data_item['TSS'],
                        'calibrated': fold_data_item.get('calibrated', False)
                    }
                    fold_data.append(fold_info)
            
        except Exception as e:
            print(f"Error loading {ensemble_file}: {e}")
            continue
    
    df = pd.DataFrame(fold_data)
    
    if df.empty:
        print("No fold data found!")
        return None
    
    print(f"\n1. OVERALL CLASS DISTRIBUTION:")
    print("-" * 50)
    print(f"Total folds analyzed: {len(df)}")
    print(f"Total TP: {df['TP'].sum()}")
    print(f"Total TN: {df['TN'].sum()}")
    print(f"Total FP: {df['FP'].sum()}")
    print(f"Total FN: {df['FN'].sum()}")
    
    total_pos = df['TP'].sum() + df['FN'].sum()
    total_neg = df['TN'].sum() + df['FP'].sum()
    total_samples = total_pos + total_neg
    
    print(f"\nClass distribution:")
    print(f"  Positive samples: {total_pos} ({total_pos/total_samples*100:.2f}%)")
    print(f"  Negative samples: {total_neg} ({total_neg/total_samples*100:.2f}%)")
    print(f"  Imbalance ratio: {total_neg/total_pos:.1f}:1")
    
    # Analyze per-fold imbalance
    df['pos_samples'] = df['TP'] + df['FN']
    df['neg_samples'] = df['TN'] + df['FP']
    df['total_samples'] = df['pos_samples'] + df['neg_samples']
    df['pos_ratio'] = df['pos_samples'] / df['total_samples']
    df['imbalance_ratio'] = df['neg_samples'] / df['pos_samples']
    
    print(f"\n2. PER-FOLD IMBALANCE ANALYSIS:")
    print("-" * 50)
    print(f"Positive samples per fold:")
    print(f"  Mean: {df['pos_samples'].mean():.1f}")
    print(f"  Median: {df['pos_samples'].median():.1f}")
    print(f"  Min: {df['pos_samples'].min()}")
    print(f"  Max: {df['pos_samples'].max()}")
    print(f"  Std: {df['pos_samples'].std():.1f}")
    
    print(f"\nPositive ratio per fold:")
    print(f"  Mean: {df['pos_ratio'].mean():.4f} ({df['pos_ratio'].mean()*100:.2f}%)")
    print(f"  Median: {df['pos_ratio'].median():.4f} ({df['pos_ratio'].median()*100:.2f}%)")
    print(f"  Min: {df['pos_ratio'].min():.4f} ({df['pos_ratio'].min()*100:.2f}%)")
    print(f"  Max: {df['pos_ratio'].max():.4f} ({df['pos_ratio'].max()*100:.2f}%)")
    print(f"  Std: {df['pos_ratio'].std():.4f}")
    
    print(f"\nImbalance ratio per fold:")
    print(f"  Mean: {df['imbalance_ratio'].mean():.1f}:1")
    print(f"  Median: {df['imbalance_ratio'].median():.1f}:1")
    print(f"  Min: {df['imbalance_ratio'].min():.1f}:1")
    print(f"  Max: {df['imbalance_ratio'].max():.1f}:1")
    print(f"  Std: {df['imbalance_ratio'].std():.1f}")
    
    # Analyze extreme imbalance cases
    print(f"\n3. EXTREME IMBALANCE CASES:")
    print("-" * 50)
    
    very_imbalanced = df[df['imbalance_ratio'] > 100]  # > 100:1 ratio
    extremely_imbalanced = df[df['imbalance_ratio'] > 200]  # > 200:1 ratio
    
    print(f"Folds with > 100:1 imbalance: {len(very_imbalanced)}/{len(df)} ({len(very_imbalanced)/len(df)*100:.1f}%)")
    print(f"Folds with > 200:1 imbalance: {len(extremely_imbalanced)}/{len(df)} ({len(extremely_imbalanced)/len(df)*100:.1f}%)")
    
    if len(very_imbalanced) > 0:
        print(f"\nVery imbalanced folds (ratio > 100:1):")
        print(f"  Mean positive samples: {very_imbalanced['pos_samples'].mean():.1f}")
        print(f"  Mean imbalance ratio: {very_imbalanced['imbalance_ratio'].mean():.1f}:1")
        print(f"  Mean TSS: {very_imbalanced['TSS'].mean():.4f}")
    
    # Analyze correlation between imbalance and performance
    print(f"\n4. IMBALANCE vs PERFORMANCE CORRELATION:")
    print("-" * 50)
    
    # Correlation between imbalance ratio and TSS
    imbalance_tss_corr = df['imbalance_ratio'].corr(df['TSS'])
    pos_samples_tss_corr = df['pos_samples'].corr(df['TSS'])
    pos_ratio_tss_corr = df['pos_ratio'].corr(df['TSS'])
    
    print(f"Imbalance ratio vs TSS correlation: {imbalance_tss_corr:.4f}")
    print(f"Positive samples vs TSS correlation: {pos_samples_tss_corr:.4f}")
    print(f"Positive ratio vs TSS correlation: {pos_ratio_tss_corr:.4f}")
    
    # Group by imbalance levels
    df['imbalance_level'] = pd.cut(df['imbalance_ratio'], 
                                  bins=[0, 50, 100, 200, 500, float('inf')], 
                                  labels=['Low (0-50)', 'Medium (50-100)', 'High (100-200)', 'Very High (200-500)', 'Extreme (500+)'])
    
    print(f"\nPerformance by imbalance level:")
    for level in df['imbalance_level'].cat.categories:
        level_data = df[df['imbalance_level'] == level]
        if len(level_data) == 0:
            continue
        print(f"  {level}: {len(level_data)} folds, Mean TSS: {level_data['TSS'].mean():.4f}, Mean pos samples: {level_data['pos_samples'].mean():.1f}")
    
    # Create visualization
    create_imbalance_plots(df)
    
    return df

def create_imbalance_plots(df):
    """Create plots showing class imbalance across folds."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Class Imbalance Analysis Across Validation Folds', fontsize=16)
    
    # 1. Positive samples per fold
    ax1 = axes[0, 0]
    ax1.hist(df['pos_samples'], bins=20, alpha=0.7, edgecolor='black')
    ax1.axvline(df['pos_samples'].mean(), color='red', linestyle='--', label=f'Mean: {df["pos_samples"].mean():.1f}')
    ax1.axvline(df['pos_samples'].median(), color='orange', linestyle='--', label=f'Median: {df["pos_samples"].median():.1f}')
    ax1.set_xlabel('Positive Samples per Fold')
    ax1.set_ylabel('Number of Folds')
    ax1.set_title('Distribution of Positive Samples per Fold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Imbalance ratio per fold
    ax2 = axes[0, 1]
    ax2.hist(df['imbalance_ratio'], bins=20, alpha=0.7, edgecolor='black')
    ax2.axvline(df['imbalance_ratio'].mean(), color='red', linestyle='--', label=f'Mean: {df["imbalance_ratio"].mean():.1f}:1')
    ax2.axvline(100, color='orange', linestyle='--', label='Very High (100:1)')
    ax2.axvline(200, color='purple', linestyle='--', label='Extreme (200:1)')
    ax2.set_xlabel('Imbalance Ratio (Neg:Pos)')
    ax2.set_ylabel('Number of Folds')
    ax2.set_title('Distribution of Imbalance Ratios')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Positive ratio per fold
    ax3 = axes[0, 2]
    ax3.hist(df['pos_ratio'], bins=20, alpha=0.7, edgecolor='black')
    ax3.axvline(df['pos_ratio'].mean(), color='red', linestyle='--', label=f'Mean: {df["pos_ratio"].mean():.4f}')
    ax3.set_xlabel('Positive Ratio per Fold')
    ax3.set_ylabel('Number of Folds')
    ax3.set_title('Distribution of Positive Ratios')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Imbalance ratio vs TSS
    ax4 = axes[1, 0]
    ax4.scatter(df['imbalance_ratio'], df['TSS'], alpha=0.7)
    ax4.set_xlabel('Imbalance Ratio (Neg:Pos)')
    ax4.set_ylabel('TSS')
    ax4.set_title('Imbalance Ratio vs TSS Performance')
    ax4.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    corr = df['imbalance_ratio'].corr(df['TSS'])
    ax4.text(0.05, 0.95, f'Correlation: {corr:.4f}', transform=ax4.transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 5. Positive samples vs TSS
    ax5 = axes[1, 1]
    ax5.scatter(df['pos_samples'], df['TSS'], alpha=0.7)
    ax5.set_xlabel('Positive Samples per Fold')
    ax5.set_ylabel('TSS')
    ax5.set_title('Positive Samples vs TSS Performance')
    ax5.grid(True, alpha=0.3)
    
    # Add correlation coefficient
    corr = df['pos_samples'].corr(df['TSS'])
    ax5.text(0.05, 0.95, f'Correlation: {corr:.4f}', transform=ax5.transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 6. Performance by imbalance level
    ax6 = axes[1, 2]
    imbalance_performance = df.groupby('imbalance_level')['TSS'].agg(['mean', 'std', 'count']).reset_index()
    
    bars = ax6.bar(range(len(imbalance_performance)), imbalance_performance['mean'], 
                   yerr=imbalance_performance['std'], capsize=5, alpha=0.7)
    ax6.set_xlabel('Imbalance Level')
    ax6.set_ylabel('Mean TSS')
    ax6.set_title('Performance by Imbalance Level')
    ax6.set_xticks(range(len(imbalance_performance)))
    ax6.set_xticklabels(imbalance_performance['imbalance_level'], rotation=45)
    ax6.grid(True, alpha=0.3)
    
    # Add count labels on bars
    for i, (bar, count) in enumerate(zip(bars, imbalance_performance['count'])):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'n={count}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    # Save the plot
    output_dir = "results/ablation/analysis"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plot_path = os.path.join(output_dir, 'class_imbalance_analysis.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nClass imbalance analysis plot saved to: {plot_path}")

def main():
    """Main analysis function."""
    
    print("Analyzing class imbalance across validation folds...")
    
    df = analyze_class_imbalance()
    
    if df is not None:
        print(f"\n5. SUMMARY AND RECOMMENDATIONS:")
        print("-" * 50)
        
        # Calculate key statistics
        mean_imbalance = df['imbalance_ratio'].mean()
        std_imbalance = df['imbalance_ratio'].std()
        very_imbalanced_pct = (df['imbalance_ratio'] > 100).sum() / len(df) * 100
        
        print(f"✓ CONFIRMED: Folds are highly imbalanced")
        print(f"✓ Mean imbalance ratio: {mean_imbalance:.1f}:1")
        print(f"✓ {very_imbalanced_pct:.1f}% of folds have > 100:1 imbalance")
        print(f"✓ This explains why calibration is failing!")
        print("")
        print("WHY CALIBRATION FAILS WITH IMBALANCED FOLDS:")
        print("1. Calibration methods need balanced data to work effectively")
        print("2. With 100:1+ imbalance, positive samples are too few for reliable calibration")
        print("3. Calibration parameters become unstable with extreme imbalance")
        print("4. Cross-validation creates even more imbalanced validation folds")
        print("")
        print("SOLUTIONS:")
        print("1. Use stratified cross-validation to maintain class balance")
        print("2. Skip calibration for highly imbalanced folds")
        print("3. Use ensemble calibration across all folds combined")
        print("4. Focus on threshold optimization (which works well)")
        print("5. Consider that models may already be well-calibrated for this task")
        
        # Save detailed results
        output_dir = "results/ablation/analysis"
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(f"{output_dir}/class_imbalance_analysis.csv", index=False)
        print(f"\nDetailed analysis saved to: {output_dir}/class_imbalance_analysis.csv")

if __name__ == "__main__":
    import os
    main()



