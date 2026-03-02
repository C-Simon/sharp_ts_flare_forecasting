#!/usr/bin/env python3
"""
Phase B: Time Window Ablation Study
Runs optimal Transformer configurations across different time windows (ss, 3h, 6h, 12h, 24h)
for M+ flare datasets using best configurations from attention heads ablation study.

Uses optimal configs:
- 17 features (clean): dim=64, layers=2, heads=8, lr=1e-3
- 22 features (full): dim=64, layers=6, heads=8, lr=1e-4

Usage:
    python3 batch_automate.py [--parallel] [--monitor]

Options:
    --parallel: Run datasets in parallel (default: sequential)
    --monitor: Monitor progress of all sessions
"""

import sys
import subprocess
import time
import os
import shutil
import argparse
from dataset_config import AVAILABLE_DATASETS, list_available_datasets

def create_dataset_specific_config(dataset_key: str):
    """Create a dataset-specific config file for the given dataset."""
    if dataset_key not in AVAILABLE_DATASETS:
        print(f"ERROR: Dataset '{dataset_key}' not found")
        return None

    dataset_config = AVAILABLE_DATASETS[dataset_key]

    # Create configs directory if it doesn't exist
    configs_dir = "configs/base"
    os.makedirs(configs_dir, exist_ok=True)

    # Create a temporary config file with this dataset's settings
    config_content = f'''import torch
from dataset_config import AVAILABLE_DATASETS

# Get the specific dataset configuration
CURRENT_DATASET = AVAILABLE_DATASETS["{dataset_key}"]

# Current model selection
CURRENT_MODEL = "TRANSFORMER"

# Task configuration - from specific dataset with Phase B customization
# Use original data_prefix (data files exist with this naming)
TASK_CONFIG = {{
    "name": CURRENT_DATASET["name"],
    "description": CURRENT_DATASET["description"],
    "data_prefix": CURRENT_DATASET["data_prefix"]
}}

# Model hyperparameters - optimized from ablation studies
# 17 features (clean): dim=64, layers=2, heads=8, lr=1e-3
# 22 features (full): dim=64, layers=6, heads=8, lr=1e-4
input_dim = CURRENT_DATASET["input_dim"]
if input_dim == 17:  # Clean dataset optimal config
    model_dim = 64
    num_layers = 2
    num_heads = 8
    learning_rate = 1e-3
else:  # 22 features - Full dataset optimal config
    model_dim = 64
    num_layers = 6
    num_heads = 8
    learning_rate = 1e-4

MODEL_CONFIG = {{
    "input_dim": input_dim,
    "model_dim": model_dim,
    "num_heads": num_heads,
    "num_layers": num_layers,
    "dropout_prob": 0.3,
    "temporal_encoding": "none",  # Consistent with ablation studies
}}

# Training hyperparameters
TRAINING_CONFIG = {{
    "batch_size": 64,
    "learning_rate": learning_rate,
    "weight_decay": 1e-4,
    "num_epochs": 100,
    "patience": 20,
    "n_folds": 5,
    "lr_scheduler": {{
        "type": "CosineAnnealingLR",
        "T_max": 100,
        "eta_min": 1e-6
    }},
    "threshold_optimization": {{
        "enabled": True,
        "metric": "TSS",
        "n_thresholds": 50,
        "threshold_range": [0.0, 1.0],
        "min_recall": 0.6,
        "min_precision": 0.3,
        "optimize_every_epoch": True,
    }},
    "calibration": {{
        "enabled": False,
        "kind": "auto",
        "few_pos_threshold": 25,
        "n_bins": 10
    }},
    "early_stopping": {{
        "monitor": "TSS",
        "mode": "max",
        "min_delta": 1e-3,
        "patience": 20
    }},
    "loss_function": {{
        "type": "bce",
        "curriculum": {{
            "alpha": 0.5,
            "gamma": 2.0,
            "warmup_epochs": 5,
            "transition_epochs": 10,
            "eps": 1e-6,
        }},
        "focal": {{
            "alpha": 0.96,
            "gamma": 2.0,
            "eps": 1e-6,
        }},
        "asymmetric_focal": {{
            "alpha": 0.96,
            "gamma_pos": 5.0,
            "gamma_neg": 2.0,
            "eps": 1e-6,
        }}
    }}
}}

# Data configuration - from specific dataset
DATA_CONFIG = {{
    "window_map": {{
        "ss": 1,
        "3h": 16,
        "6h": 31,
        "12h": 61,
        "24h": 121,
    }},
    "window_descriptions": {{
        "ss": "Single Snapshot",
        "3h": "3-Hour Window",
        "6h": "6-Hour Window",
        "12h": "12-Hour Window",
        "24h": "24-Hour Window",
    }},
    "base_path": CURRENT_DATASET["base_path"]
}}

# Device configuration
DEVICE_CONFIG = {{
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}}

# Output configuration
OUTPUT_CONFIG = {{
    "results_dir": "./results",
    "save_models": True,
    "plot_metrics": ["TSS", "HSS", "F1", "MCC"],
    "plot_training_curves": True,
    "plot_metric_curves": True,
    "plot_boxplot": True,
    "plot_test_metrics": True,
}}

def get_model_config():
    """Returns the appropriate model configuration based on CURRENT_MODEL."""
    if CURRENT_MODEL == "LSTM":
        return LSTM_CONFIG
    return MODEL_CONFIG
'''

    # Write the dataset-specific config file to the configs directory
    # Determine if this is a "clean" or "all" dataset version
    if "clean_NRT" in dataset_config["data_prefix"]:
        version_type = "clean"
    elif "all_NRT" in dataset_config["data_prefix"]:
        version_type = "all"
    else:
        version_type = "unknown"

    config_filename = os.path.join(configs_dir, f"config_{dataset_key.lower().replace('+', '')}_{version_type}.py")
    with open(config_filename, 'w') as f:
        f.write(config_content)

    print(f"SUCCESS: Created dataset-specific config: {config_filename}")
    return config_filename

def run_pipeline_for_dataset(dataset_key: str, config_filename: str):
    """Run the complete pipeline using a dataset-specific config file."""
    print(f"\nStarting pipeline for {dataset_key}...")

    session_name = f"flare_{dataset_key.lower().replace('+', '')}"
    subprocess.run(["tmux", "new-session", "-d", "-s", session_name, "-c", os.getcwd()], check=True)

    # Copy the dataset-specific config to config.py
    backup_config = "config_ensemble.py"
    if os.path.exists("config.py"):
        shutil.copy("config.py", backup_config)

    shutil.copy(config_filename, "config.py")

    # Build commands for Phase B Time Window Ablation
    commands = [
        "source venv/bin/activate",
        f"echo 'Running Phase B Time Window Ablation for {dataset_key}'",
        "python3 train.py",
        "python3 analysis/ensemble_evaluation_calibrated.py",  # Calibrated evaluation (handles non-calibrated results)
        "python3 analysis/visualize_ensemble_results_calibrated.py"    # Calibrated visualization (handles non-calibrated results)
    ]

    commands.extend([
        "echo 'Phase B Time Window Ablation completed successfully!'",
        "echo 'Session will close automatically in 5 seconds...'",
        "sleep 5",
        "exit"
    ])

    for cmd in commands:
        subprocess.run(["tmux", "send-keys", "-t", session_name, cmd, "Enter"], check=True)
        time.sleep(1)

    print(f"SUCCESS: Pipeline started in tmux session: {session_name}")
    return session_name

def run_sequential(datasets):
    """Run datasets sequentially, waiting for each to complete."""
    print(f"Running {len(datasets)} datasets sequentially...")

    for i, dataset_key in enumerate(datasets, 1):
        print(f"\n[{i}/{len(datasets)}] Processing {dataset_key}...")

        # Create dataset-specific config
        config_filename = create_dataset_specific_config(dataset_key)
        if not config_filename:
            print(f"ERROR: Failed to create config for {dataset_key}, skipping...")
            continue

        # Start pipeline
        session_name = run_pipeline_for_dataset(dataset_key, config_filename)

        # Wait for completion
        print(f"Waiting for {dataset_key} to complete...")
        while True:
            result = subprocess.run(["tmux", "has-session", "-t", session_name],
                                  capture_output=True, text=True)
            if result.returncode != 0:
                # Session has ended
                print(f"SUCCESS: {dataset_key} completed!")
                break
            else:
                # Session still running, wait a bit
                time.sleep(30)  # Check every 30 seconds

        # Restore the original config.py after session completes
        backup_config = "config_ensemble.py"
        if os.path.exists(backup_config):
            shutil.move(backup_config, "config.py")
            print("Restored original config.py")

        print(f"SUCCESS: {dataset_key} finished, moving to next dataset...")
        time.sleep(5)  # Small delay between datasets

    print(f"\nSUCCESS: All {len(datasets)} datasets completed!")

def run_parallel(datasets):
    """Run all datasets in parallel."""
    print(f"Starting {len(datasets)} datasets in parallel...")

    session_names = []
    for dataset_key in datasets:
        print(f"Starting {dataset_key}...")

        # Create dataset-specific config
        config_filename = create_dataset_specific_config(dataset_key)
        if not config_filename:
            print(f"ERROR: Failed to create config for {dataset_key}, skipping...")
            continue

        # Start pipeline
        session_name = run_pipeline_for_dataset(dataset_key, config_filename)
        session_names.append(session_name)

    print(f"\nSUCCESS: All {len(datasets)} datasets started in parallel!")
    print("Active sessions:")
    for name in session_names:
        print(f"  - {name}")
    print(f"\nMonitor all sessions: tmux list-sessions")
    print(f"Monitor specific session: tmux attach -t session_name")

def monitor_sessions():
    """Monitor progress of all running sessions."""
    print("\nMonitoring active sessions...")

    while True:
        try:
            result = subprocess.run(["tmux", "list-sessions"], capture_output=True, text=True, check=True)
            active_sessions = result.stdout.strip()

            if active_sessions:
                print(f"\nActive sessions at {time.strftime('%H:%M:%S')}:")
                print(active_sessions)
            else:
                print(f"\nSUCCESS: All sessions completed at {time.strftime('%H:%M:%S')}")
                break

            time.sleep(60)  # Update every minute

        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")
            break
        except Exception as e:
            print(f"ERROR: Failed to check sessions: {e}")
            break

def main():
    parser = argparse.ArgumentParser(description="Phase B: Time window ablation study for M+ datasets using optimal configs")
    parser.add_argument("--parallel", action="store_true", help="Run all datasets in parallel")
    parser.add_argument("--monitor", action="store_true", help="Monitor progress of all sessions")

    args = parser.parse_args()

    print("Detecting available datasets...")
    all_datasets = list(AVAILABLE_DATASETS.keys())

    # Filter for M+ chrono datasets only (Phase B: Time Window Ablation Study)
    datasets = [key for key in all_datasets if key in ['M+_17f', 'M+_22f']]

    if not datasets:
        print("ERROR: No M+ chrono datasets found")
        return

    print(f"Found {len(all_datasets)} total datasets, running {len(datasets)} M+ datasets for Phase B")
    print("Will run time window ablation study for:")
    for dataset_key in datasets:
        config = AVAILABLE_DATASETS[dataset_key]
        print(f"  • {dataset_key}: {config['name']} ({config['input_dim']} features)")
        print(f"    → Results will be saved to: results/{config['data_prefix']}/")
        # Show optimal config that will be used
        if config['input_dim'] == 17:
            print(f"    → Optimal config: dim=64, layers=2, heads=8, lr=1e-3")
        else:
            print(f"    → Optimal config: dim=64, layers=6, heads=8, lr=1e-4")

    mode = "parallel" if args.parallel else "sequential"

    print(f"\nStarting {len(datasets)} datasets in {mode} mode...")
    print("Starting in 5 seconds...")

    for i in range(5, 0, -1):
        print(f"Starting in {i}...", end="\r")
        time.sleep(1)
    print("Starting now!                    ")

    if args.parallel:
        run_parallel(datasets)
    else:
        run_sequential(datasets)

    if args.monitor:
        monitor_sessions()

if __name__ == "__main__":
    main()
