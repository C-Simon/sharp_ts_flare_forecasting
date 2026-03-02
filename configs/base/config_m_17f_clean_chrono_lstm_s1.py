import torch
from dataset_config import AVAILABLE_DATASETS

# Get the specific dataset configuration for clean dataset with chronological split
CURRENT_DATASET = {
    "name": "M+",
    "description": "M-class flares and above (chronological split)",
    "data_prefix": "sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct",
    "input_dim": 17,
    "base_path": "./data/dataset_splits/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/splits"
}

# Current model selection
CURRENT_MODEL = "LSTM"

# Task configuration - from specific dataset
TASK_CONFIG = {
    "name": "M+",
    "data_prefix": "sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct",
}

# Model hyperparameters - LSTM specific (fair comparison with best transformer)
MODEL_CONFIG = {
    "input_dim": 17,
    "model_dim": 128,  # increased for fair comparison (similar capacity to transformer)
    "num_layers": 4,  # increased for fair comparison (similar depth to transformer)
    "bidirectional": True,
    "dropout_prob": 0.3,  # matching transformer dropout
    "pooling": "mask_mean",  # "mask_mean" | "last"
    "use_mask_concatenation": True,  # matching transformer baseline
    "head_hidden": 64,  # add MLP head for fair comparison: 128 -> 64 -> 1
}

# Training hyperparameters
TRAINING_CONFIG = {
    "batch_size": 128,  # increased for better gradient estimates
    "learning_rate": 0.0001,  # back to reasonable learning rate with MLP head
    "weight_decay": 1e-4,
    "num_epochs": 100,
    "patience": 20,
    "n_folds": 5,
    "lr_scheduler": {
        "type": "CosineAnnealingLR",  # matching transformer baseline
        "T_max": 100,  # matching transformer baseline
        "eta_min": 1e-6,  # minimum learning rate
    },
    "threshold_optimization": {
        "enabled": False,
        "metric": "TSS",
        "n_thresholds": 200,
        "threshold_range": [0.0, 1.0],
        "min_recall": 0.6,
        "min_precision": 0.3,
        "optimize_every_epoch": True,
    },
    "calibration": {
        "enabled": False,
        "kind": "auto",  # "platt" | "temperature" | "auto"
        "few_pos_threshold": 25,
        "n_bins": 15
    },
    "early_stopping": {
        "monitor": "TSS",  # matching transformer baseline
        "mode": "max",  # matching transformer baseline
        "min_delta": 1e-3,  # matching transformer baseline
        "patience": 20,  # matching transformer baseline
    },
    "loss_function": {
        "type": "bce",
        "curriculum": {
            "alpha": 0.5,
            "gamma": 2.0,
            "warmup_epochs": 5,
            "transition_epochs": 10,
            "eps": 1e-6,
        },
        "focal": {
            "alpha": 0.96,
            "gamma": 2.0,
            "eps": 1e-6,
        },
        "asymmetric_focal": {
            "alpha": 0.96,
            "gamma_pos": 5.0,
            "gamma_neg": 2.0,
            "eps": 1e-6,
        }
    }
}

# Data configuration - Fixed for 24h window only
DATA_CONFIG = {
    "base_path": "data/dataset_splits/sharp_dataset_db_SHARPC_clean_NRT_direct_17features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/splits",
    "window_only": "24h",
    "window_map": {
        "24h": 121,
    },
    "window_descriptions": {
        "24h": "24-Hour Window",
    },
}

# Device configuration
DEVICE_CONFIG = {
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

# Output configuration
OUTPUT_CONFIG = {
    "results_dir": "results/lstm_clean_s1",
    "save_models": True,
    "plot_metrics": ["TSS", "HSS", "F1", "MCC"],
    "plot_training_curves": True,
    "plot_metric_curves": True,
    "plot_boxplot": True,
    "plot_test_metrics": True,
}

def get_model_config():
    """Returns the appropriate model configuration based on CURRENT_MODEL."""
    if CURRENT_MODEL == "LSTM":
        return MODEL_CONFIG
    return MODEL_CONFIG

# Seed for reproducibility
SEED = 1
