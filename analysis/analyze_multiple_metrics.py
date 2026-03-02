#!/usr/bin/env python3
"""
Analyze model performance across multiple metrics to see if calibration helps
with different aspects of performance beyond just TSS.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def load_results():
    """Load validation and ensemble results."""
    val_df = pd.read_csv('results/ablation/analysis/validation_results.csv')
    ensemble_df = pd.read_csv('results/ablation/analysis/ensemble_results.csv')
    return val_df, ensemble_df

def analyze_metric_rankings(val_df, ensemble_df):
    """Analyze rankings across different metrics."""
    print("=" * 80)
    print("METRIC-BASED RANKING ANALYSIS")
    print("=" * 80)
    
    metrics = ['TSS', 'F1', 'MCC', 'AUC', 'HSS']
    
    for metric in metrics:
        print(f"\n{metric} RANKINGS:")
        print("-" * 40)
        
        # Validation rankings
        val_ranking = val_df.nlargest(5, metric)[['run_name', 'temp_encoding', 'calibration', 'seed', metric]]
        print("Validation Top 5:")
        for i, row in val_ranking.iterrows():
            cal_str = "cal" if row['calibration'] else "no_cal"
            print(f"  {i+1}. {row['temp_encoding']:12} {cal_str:6} s{row['seed']} - {metric}: {row[metric]:.4f}")
        
        # Ensemble rankings
        if metric in ensemble_df.columns:
            ensemble_ranking = ensemble_df.nlargest(5, metric)[['run_name', 'temp_encoding', 'calibration', 'seed', metric]]
            print("Ensemble Top 5:")
            for i, row in ensemble_ranking.iterrows():
                cal_str = "cal" if row['calibration'] else "no_cal"
                print(f"  {i+1}. {row['temp_encoding']:12} {cal_str:6} s{row['seed']} - {metric}: {row[metric]:.4f}")

def analyze_calibration_impact_by_metric(val_df, ensemble_df):
    """Analyze calibration impact across different metrics."""
    print("\n" + "=" * 80)
    print("CALIBRATION IMPACT BY METRIC")
    print("=" * 80)
    
    metrics = ['TSS', 'F1', 'MCC', 'AUC', 'HSS']
    
    for metric in metrics:
        print(f"\n{metric} - Calibration Impact:")
        print("-" * 30)
        
        # Validation results
        val_cal = val_df.groupby('calibration')[metric].agg(['mean', 'std', 'count']).round(4)
        val_diff = val_cal.loc[True, 'mean'] - val_cal.loc[False, 'mean']
        print(f"Validation: Calibrated={val_cal.loc[True, 'mean']:.4f}, Uncalibrated={val_cal.loc[False, 'mean']:.4f}, Diff={val_diff:.4f}")
        
        # Ensemble results
        if metric in ensemble_df.columns:
            ensemble_cal = ensemble_df.groupby('calibration')[metric].agg(['mean', 'std', 'count']).round(4)
            ensemble_diff = ensemble_cal.loc[True, 'mean'] - ensemble_cal.loc[False, 'mean']
            print(f"Ensemble:   Calibrated={ensemble_cal.loc[True, 'mean']:.4f}, Uncalibrated={ensemble_cal.loc[False, 'mean']:.4f}, Diff={ensemble_diff:.4f}")

def analyze_temporal_encoding_by_metric(val_df, ensemble_df):
    """Analyze temporal encoding performance across metrics."""
    print("\n" + "=" * 80)
    print("TEMPORAL ENCODING PERFORMANCE BY METRIC")
    print("=" * 80)
    
    metrics = ['TSS', 'F1', 'MCC', 'AUC', 'HSS']
    
    for metric in metrics:
        print(f"\n{metric} - Temporal Encoding Ranking:")
        print("-" * 40)
        
        # Validation results
        val_temp = val_df.groupby('temp_encoding')[metric].agg(['mean', 'std']).round(4)
        val_temp = val_temp.sort_values('mean', ascending=False)
        print("Validation:")
        for temp_enc, row in val_temp.iterrows():
            print(f"  {temp_enc:12}: {row['mean']:.4f} ± {row['std']:.4f}")
        
        # Ensemble results
        if metric in ensemble_df.columns:
            ensemble_temp = ensemble_df.groupby('temp_encoding')[metric].agg(['mean', 'std']).round(4)
            ensemble_temp = ensemble_temp.sort_values('mean', ascending=False)
            print("Ensemble:")
            for temp_enc, row in ensemble_temp.iterrows():
                print(f"  {temp_enc:12}: {row['mean']:.4f} ± {row['std']:.4f}")

def create_comprehensive_ranking(val_df, ensemble_df):
    """Create a comprehensive ranking that considers multiple metrics."""
    print("\n" + "=" * 80)
    print("COMPREHENSIVE MULTI-METRIC RANKING")
    print("=" * 80)
    
    # Normalize metrics to 0-1 scale for fair comparison
    metrics = ['TSS', 'F1', 'MCC', 'AUC', 'HSS']
    
    def normalize_metric(series):
        return (series - series.min()) / (series.max() - series.min())
    
    # Validation comprehensive score
    val_normalized = val_df.copy()
    for metric in metrics:
        val_normalized[f'{metric}_norm'] = normalize_metric(val_df[metric])
    
    # Calculate composite score (equal weights)
    val_normalized['composite_score'] = val_normalized[[f'{metric}_norm' for metric in metrics]].mean(axis=1)
    
    print("Validation - Top 10 by Composite Score:")
    print("-" * 50)
    val_composite = val_normalized.nlargest(10, 'composite_score')[['run_name', 'temp_encoding', 'calibration', 'seed', 'composite_score', 'TSS', 'F1', 'MCC', 'AUC', 'HSS']]
    for i, row in val_composite.iterrows():
        cal_str = "cal" if row['calibration'] else "no_cal"
        print(f"{i+1:2d}. {row['temp_encoding']:12} {cal_str:6} s{row['seed']} - Score: {row['composite_score']:.4f} | TSS: {row['TSS']:.4f} | F1: {row['F1']:.4f} | MCC: {row['MCC']:.4f}")
    
    # Ensemble comprehensive score
    if all(metric in ensemble_df.columns for metric in metrics):
        ensemble_normalized = ensemble_df.copy()
        for metric in metrics:
            ensemble_normalized[f'{metric}_norm'] = normalize_metric(ensemble_df[metric])
        
        ensemble_normalized['composite_score'] = ensemble_normalized[[f'{metric}_norm' for metric in metrics]].mean(axis=1)
        
        print("\nEnsemble - Top 10 by Composite Score:")
        print("-" * 50)
        ensemble_composite = ensemble_normalized.nlargest(10, 'composite_score')[['run_name', 'temp_encoding', 'calibration', 'seed', 'composite_score', 'TSS', 'F1', 'MCC', 'AUC', 'HSS']]
        for i, row in ensemble_composite.iterrows():
            cal_str = "cal" if row['calibration'] else "no_cal"
            print(f"{i+1:2d}. {row['temp_encoding']:12} {cal_str:6} s{row['seed']} - Score: {row['composite_score']:.4f} | TSS: {row['TSS']:.4f} | F1: {row['F1']:.4f} | MCC: {row['MCC']:.4f}")

def plot_metric_correlations(val_df, ensemble_df):
    """Plot correlations between different metrics."""
    plt.figure(figsize=(15, 10))
    
    metrics = ['TSS', 'F1', 'MCC', 'AUC', 'HSS']
    
    # Validation correlation matrix
    plt.subplot(2, 2, 1)
    val_corr = val_df[metrics].corr()
    sns.heatmap(val_corr, annot=True, cmap='coolwarm', center=0, square=True)
    plt.title('Validation Metrics Correlation')
    
    # Ensemble correlation matrix
    plt.subplot(2, 2, 2)
    if all(metric in ensemble_df.columns for metric in metrics):
        ensemble_corr = ensemble_df[metrics].corr()
        sns.heatmap(ensemble_corr, annot=True, cmap='coolwarm', center=0, square=True)
        plt.title('Ensemble Metrics Correlation')
    
    # Calibration impact by metric
    plt.subplot(2, 2, 3)
    val_cal_impact = []
    for metric in metrics:
        cal_mean = val_df[val_df['calibration'] == True][metric].mean()
        no_cal_mean = val_df[val_df['calibration'] == False][metric].mean()
        val_cal_impact.append(cal_mean - no_cal_mean)
    
    plt.bar(metrics, val_cal_impact)
    plt.title('Calibration Impact by Metric (Validation)')
    plt.ylabel('Calibrated - Uncalibrated')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    
    # Temporal encoding performance by metric
    plt.subplot(2, 2, 4)
    temp_encodings = val_df['temp_encoding'].unique()
    x = np.arange(len(metrics))
    width = 0.25
    
    for i, temp_enc in enumerate(temp_encodings):
        temp_data = val_df[val_df['temp_encoding'] == temp_enc]
        means = [temp_data[metric].mean() for metric in metrics]
        plt.bar(x + i*width, means, width, label=temp_enc)
    
    plt.xlabel('Metrics')
    plt.ylabel('Mean Performance')
    plt.title('Temporal Encoding Performance by Metric')
    plt.xticks(x + width, metrics)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/ablation/analysis/multi_metric_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main analysis function."""
    print("Analyzing performance across multiple metrics...")
    
    val_df, ensemble_df = load_results()
    
    # Analyze metric rankings
    analyze_metric_rankings(val_df, ensemble_df)
    
    # Analyze calibration impact by metric
    analyze_calibration_impact_by_metric(val_df, ensemble_df)
    
    # Analyze temporal encoding by metric
    analyze_temporal_encoding_by_metric(val_df, ensemble_df)
    
    # Create comprehensive ranking
    create_comprehensive_ranking(val_df, ensemble_df)
    
    # Create visualization
    print("\nGenerating multi-metric analysis plots...")
    plot_metric_correlations(val_df, ensemble_df)
    
    print(f"\nMulti-metric analysis complete! Plot saved to: results/ablation/analysis/multi_metric_analysis.png")

if __name__ == "__main__":
    main()





