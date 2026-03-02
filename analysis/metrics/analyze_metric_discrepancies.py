#!/usr/bin/env python3
"""
Analyze discrepancies between TSS and other metrics in baseline results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

def analyze_metric_discrepancies():
    """Analyze how different metrics rank configurations differently."""
    
    # Load the configuration summary
    df = pd.read_csv('results/ablation/analysis/baseline_configuration_summary.csv')
    
    # Remove rows with missing data
    df = df.dropna()
    
    print("🔍 METRIC DISCREPANCY ANALYSIS")
    print("="*60)
    
    # 1. Calculate rankings for each metric
    metrics = ['TSS', 'AUC', 'F1', 'HSS', 'MCC']
    rankings = {}
    
    for metric in metrics:
        metric_col = f'{metric}_mean'
        rankings[metric] = df[metric_col].rank(ascending=False, method='dense').astype(int)
    
    # Add rankings to dataframe
    for metric in metrics:
        df[f'{metric}_rank'] = rankings[metric]
    
    # 2. Find configurations where rankings differ significantly
    print("\n📊 TOP 10 CONFIGURATIONS BY EACH METRIC:")
    print("-" * 60)
    
    for metric in metrics:
        print(f"\n{metric} Rankings:")
        top_10 = df.nsmallest(10, f'{metric}_rank')[['model_dim', 'num_layers', 'learning_rate', 
                                                   f'{metric}_mean', f'{metric}_rank']]
        for _, row in top_10.iterrows():
            print(f"  Rank {int(row[f'{metric}_rank'])}: dim={int(row['model_dim'])}, "
                  f"layers={int(row['num_layers'])}, lr={row['learning_rate']:.0e} "
                  f"({metric}={row[f'{metric}_mean']:.4f})")
    
    # 3. Calculate correlation matrix between metric rankings
    print(f"\n📊 RANKING CORRELATIONS:")
    print("-" * 40)
    
    rank_cols = [f'{metric}_rank' for metric in metrics]
    corr_matrix = df[rank_cols].corr()
    
    # Rename columns for display
    corr_matrix.columns = metrics
    corr_matrix.index = metrics
    
    print(corr_matrix.round(3))
    
    # 4. Find configurations with largest ranking discrepancies
    print(f"\n📊 LARGEST RANKING DISCREPANCIES:")
    print("-" * 50)
    
    # Calculate ranking variance for each configuration
    rank_vars = df[rank_cols].var(axis=1)
    df['ranking_variance'] = rank_vars
    
    # Show configurations with highest ranking variance
    high_variance = df.nlargest(10, 'ranking_variance')
    
    for _, row in high_variance.iterrows():
        print(f"\nConfig: dim={int(row['model_dim'])}, layers={int(row['num_layers'])}, lr={row['learning_rate']:.0e}")
        print(f"  Rankings: TSS={int(row['TSS_rank'])}, AUC={int(row['AUC_rank'])}, "
              f"F1={int(row['F1_rank'])}, HSS={int(row['HSS_rank'])}, MCC={int(row['MCC_rank'])}")
        print(f"  Values: TSS={row['TSS_mean']:.4f}, AUC={row['AUC_mean']:.4f}, "
              f"F1={row['F1_mean']:.4f}, HSS={row['HSS_mean']:.4f}, MCC={row['MCC_mean']:.4f}")
        print(f"  Ranking Variance: {row['ranking_variance']:.2f}")
    
    # 5. Create visualization
    create_metric_discrepancy_plots(df, metrics)
    
    # 6. Statistical analysis
    print(f"\n📊 STATISTICAL ANALYSIS:")
    print("-" * 30)
    
    # Spearman correlations between TSS and other metrics
    for metric in metrics[1:]:  # Skip TSS itself
        corr, p_val = spearmanr(df['TSS_mean'], df[f'{metric}_mean'])
        print(f"TSS vs {metric}: ρ={corr:.3f}, p={p_val:.3f}")
    
    # 7. Identify specific patterns
    print(f"\n📊 PATTERN ANALYSIS:")
    print("-" * 25)
    
    # Find configurations where TSS is high but other metrics are low
    tss_top_10 = df.nsmallest(10, 'TSS_rank')
    print(f"\nConfigurations in TSS top-10 but not in other metrics top-10:")
    
    for metric in metrics[1:]:
        metric_top_10 = df.nsmallest(10, f'{metric}_rank')
        metric_top_10_set = set(metric_top_10.index)
        tss_top_10_set = set(tss_top_10.index)
        not_in_metric_top = tss_top_10_set - metric_top_10_set
        
        if not_in_metric_top:
            print(f"\n{metric}: {len(not_in_metric_top)} configurations")
            for idx in not_in_metric_top:
                row = df.loc[idx]
                print(f"  dim={int(row['model_dim'])}, layers={int(row['num_layers'])}, "
                      f"lr={row['learning_rate']:.0e} (TSS rank: {int(row['TSS_rank'])}, "
                      f"{metric} rank: {int(row[f'{metric}_rank'])})")

def create_metric_discrepancy_plots(df, metrics):
    """Create plots showing metric discrepancies."""
    
    # Set style
    plt.style.use('default')
    sns.set_palette("Set2")
    
    # 1. Ranking correlation heatmap
    plt.figure(figsize=(10, 8))
    
    rank_cols = [f'{metric}_rank' for metric in metrics]
    corr_matrix = df[rank_cols].corr()
    corr_matrix.columns = metrics
    corr_matrix.index = metrics
    
    sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0, 
                square=True, fmt='.3f', cbar_kws={'label': 'Ranking Correlation'})
    plt.title('Metric Ranking Correlations', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/ablation/analysis/metric_ranking_correlations.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Scatter plots: TSS vs other metrics
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.ravel()
    
    other_metrics = metrics[1:]  # Skip TSS
    
    for i, metric in enumerate(other_metrics):
        ax = axes[i]
        
        # Create scatter plot
        scatter = ax.scatter(df['TSS_mean'], df[f'{metric}_mean'], 
                           c=df['ranking_variance'], cmap='viridis', 
                           alpha=0.7, s=60)
        
        # Add correlation line
        z = np.polyfit(df['TSS_mean'], df[f'{metric}_mean'], 1)
        p = np.poly1d(z)
        ax.plot(df['TSS_mean'], p(df['TSS_mean']), "r--", alpha=0.8)
        
        # Calculate and display correlation
        corr, p_val = spearmanr(df['TSS_mean'], df[f'{metric}_mean'])
        ax.text(0.05, 0.95, f'ρ={corr:.3f}\np={p_val:.3f}', 
                transform=ax.transAxes, fontsize=10, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xlabel('TSS')
        ax.set_ylabel(metric)
        ax.set_title(f'TSS vs {metric}\n(Color = Ranking Variance)')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/ablation/analysis/tss_vs_other_metrics.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Ranking variance distribution
    plt.figure(figsize=(10, 6))
    
    plt.hist(df['ranking_variance'], bins=20, alpha=0.7, color='skyblue', edgecolor='navy')
    plt.axvline(df['ranking_variance'].mean(), color='red', linestyle='--', 
                label=f'Mean: {df["ranking_variance"].mean():.2f}')
    plt.xlabel('Ranking Variance')
    plt.ylabel('Number of Configurations')
    plt.title('Distribution of Metric Ranking Variance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/ablation/analysis/ranking_variance_distribution.png', 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n📊 Discrepancy plots saved to results/ablation/analysis/")

if __name__ == "__main__":
    analyze_metric_discrepancies()
