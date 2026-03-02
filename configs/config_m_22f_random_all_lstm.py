import torch
from dataset_config import AVAILABLE_DATASETS

# Get the specific dataset configuration
CURRENT_DATASET = {'name': 'M+', 'description': 'M-class flares and above', 'data_prefix': 'sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct', 'input_dim': 22, 'base_path': './data/dataset_splits/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/splits'}

# Current model selection
CURRENT_MODEL = "LSTM"

# Task configuration - from specific dataset
TASK_CONFIG = {
    "name": "M+",
    "data_prefix": "sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct",
}

# Model hyperparameters - LSTM specific
MODEL_CONFIG = {
    "input_dim": 22,
    "model_dim": 256,  # hidden_size for LSTM
    "num_layers": 1,
    "bidirectional": True,
    "dropout_prob": 0.1,
    "pooling": "mask_mean",  # "mask_mean" | "last"
    "use_mask_concatenation": False,  # ablation toggle
    "head_hidden": None,  # or e.g., 128 for MLP head
}

# Training hyperparameters
TRAINING_CONFIG = {
    "batch_size": 256,
    "learning_rate": 3e-3,
    "weight_decay": 1e-4,
    "num_epochs": 30,
    "patience": 5,
    "n_folds": 5,
    "lr_scheduler": {
        "type": "ReduceLROnPlateau",
        "mode": "min",
        "factor": 0.5,
        "patience": 3,
        "min_lr": 1e-5,
    },
    "threshold_optimization": {
        "enabled": True,
        "metric": "TSS",
        "n_thresholds": 200,
        "threshold_range": [0.0, 1.0],
        "min_recall": 0.6,
        "min_precision": 0.3,
        "optimize_every_epoch": True,
    },
    "calibration": {
        "enabled": True,
        "kind": "auto",  # "platt" | "temperature" | "auto"
        "few_pos_threshold": 25,
        "n_bins": 15
    },
    "early_stopping": {
        "monitor": "val_loss",  # or "tss" / "auc"
        "mode": "min",  # "max" for metrics like TSS/AUC
        "min_delta": 0.0,
        "patience": 5,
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
    "base_path": "data/dataset_splits/sharp_dataset_db_SHARPC_all_NRT_direct_22features_multiwin_empty_win1-16-31-61-121_no_cmask_M+_chrono_default_20pct/splits",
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
    "results_dir": "results",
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
SEED = 42
