# train.py

import os
import torch
import argparse
import importlib.util
import sys
from datetime import datetime
from src.utils.training import run_cv_training
from src.utils.plots import plot_boxplot, plot_training_curves, plot_metric_curves, plot_test_metrics
from src.utils.path_manager import PathManager
from src.utils.model_manager import ModelManager
from src.utils.metrics_manager import MetricsManager
from src.utils.config_manager import ConfigManager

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
    print(f"[main] Using config: {args.config}")
else:
    import config as cfg
    print("[main] Using default config.py")

# Extract config variables
MODEL_CONFIG = cfg.MODEL_CONFIG
TRAINING_CONFIG = cfg.TRAINING_CONFIG
DATA_CONFIG = cfg.DATA_CONFIG
DEVICE_CONFIG = cfg.DEVICE_CONFIG
OUTPUT_CONFIG = cfg.OUTPUT_CONFIG
TASK_CONFIG = cfg.TASK_CONFIG
CURRENT_DATASET = cfg.CURRENT_DATASET
CURRENT_MODEL = cfg.CURRENT_MODEL

def main():
    # Extract run name from config file path for ablation runs
    run_name = None
    if args.config and "ablation" in args.config:
        run_name = os.path.splitext(os.path.basename(args.config))[0]
    
    # Initialize managers
    path_manager = PathManager(
        task_name=TASK_CONFIG["name"],
        dataset_name=TASK_CONFIG["data_prefix"],
        base_dir=OUTPUT_CONFIG["results_dir"],
        run_name=run_name
    )
    model_manager = ModelManager()
    metrics_manager = MetricsManager(path_manager)
    config_manager = ConfigManager(path_manager)

    # Print results directory structure
    print(f"Results will be saved to: {path_manager.get_results_structure()}")
    print(f"Dataset: {path_manager.get_dataset_name()}")
    print(f"Task: {path_manager.get_task_name()}")
    print(f"Model: {path_manager.get_model_type()}")

    # Ensure directory structure exists
    path_manager.ensure_dir("models")
    path_manager.ensure_dir("plots")
    path_manager.ensure_dir("metrics")
    path_manager.ensure_dir("attention_maps")
    path_manager.ensure_dir("configs")

    # Save configuration for reproducibility
    print("\n" + config_manager.get_config_summary(
        current_dataset=CURRENT_DATASET,
        current_model=CURRENT_MODEL,
        data_config=DATA_CONFIG
    ))
    # Use run name for config filename if this is an ablation run
    if run_name:
        config_filename = f"{run_name}_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        json_filename = f"{run_name}_config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        config_manager.save_config(
            filename=config_filename,
            config_obj=cfg
        )  # Save as readable text file
        config_manager.save_config_json(
            filename=json_filename,
            config_obj=cfg
        )  # Save as JSON for programmatic access
    else:
        config_manager.save_config(config_obj=cfg)  # Save as readable text file
        config_manager.save_config_json(config_obj=cfg)  # Save as JSON for programmatic access

    # Run cross-validation + testing for Transformer model
    summary_metrics = run_cv_training(
        window_map=DATA_CONFIG["window_map"],
        base_path=DATA_CONFIG["base_path"],
        model_fn=lambda: model_manager.create_model(**MODEL_CONFIG),
        patience=TRAINING_CONFIG["patience"],
        num_epochs=TRAINING_CONFIG["num_epochs"],
        n_folds=TRAINING_CONFIG["n_folds"],
        device=DEVICE_CONFIG["device"],
        batch_size=TRAINING_CONFIG["batch_size"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        save_models=OUTPUT_CONFIG["save_models"],
        path_manager=path_manager,
        metrics_file=path_manager.get_metrics_path(f"{TASK_CONFIG['name']}_metrics.json"),
        data_prefix=TASK_CONFIG["data_prefix"],
        lr_scheduler_config=TRAINING_CONFIG["lr_scheduler"],
        loss_config=TRAINING_CONFIG["loss_function"],
        threshold_config=TRAINING_CONFIG["threshold_optimization"],
        calibration_config=TRAINING_CONFIG.get("calibration", None),
        early_stopping_config=TRAINING_CONFIG.get("early_stopping", None)
    )

    # Save metrics
    metrics_manager.save_metrics(summary_metrics, f"{TASK_CONFIG['name']}_metrics.json")

    # Plot results if enabled
    if OUTPUT_CONFIG["plot_boxplot"]:
        for metric in OUTPUT_CONFIG["plot_metrics"]:
            plot_boxplot(summary_metrics, metric_name=metric, 
                        save_path=path_manager.get_plot_path(f"{TASK_CONFIG['name']}_{metric}_boxplot.png"))

    if OUTPUT_CONFIG["plot_training_curves"]:
        plot_training_curves(summary_metrics, 
                           save_path=path_manager.get_plot_path(f"{TASK_CONFIG['name']}_loss_curves.png"))

    if OUTPUT_CONFIG["plot_metric_curves"]:
        for metric in OUTPUT_CONFIG["plot_metrics"]:
            plot_metric_curves(summary_metrics, metric_name=metric,
                             save_path=path_manager.get_plot_path(f"{TASK_CONFIG['name']}_{metric}_curve.png"))

    if OUTPUT_CONFIG["plot_test_metrics"]:
        plot_test_metrics(summary_metrics, selected_metrics=OUTPUT_CONFIG["plot_metrics"],
                         save_path=path_manager.get_plot_path(f"{TASK_CONFIG['name']}_test_metrics.png"))

    print(f"✅ Training completed! Results saved to: {path_manager.get_results_structure()}")

if __name__ == "__main__":
    main()

