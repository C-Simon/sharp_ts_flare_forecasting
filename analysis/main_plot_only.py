# main_plot_only.py

import json
import argparse
from pathlib import Path
from src.utils.plots import (
    plot_boxplot,
    plot_training_curves,
    plot_metric_curves,
    plot_test_metrics
)
from src.utils.plot_ensemble_metrics import plot_ensemble_test_metrics
from src.utils.path_manager import PathManager
from config import OUTPUT_CONFIG, TASK_CONFIG, CURRENT_MODEL

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Generate plots from saved metrics')
    parser.add_argument('--task', type=str, default=TASK_CONFIG['name'],
                      help='Task name (e.g., M+, C+)')
    parser.add_argument('--model_type', type=str, default=CURRENT_MODEL.lower(),
                      help='Model type (e.g., transformer, lstm)')
    parser.add_argument('--metrics', nargs='+', default=OUTPUT_CONFIG["plot_metrics"],
                      help='Metrics to plot (e.g., TSS HSS F1)')
    parser.add_argument('--plot_ensemble', action='store_true',
                      help='Plot ensemble metrics')
    args = parser.parse_args()

    # Initialize path manager with task and model type
    path_manager = PathManager(task_name=args.task, model_type=args.model_type)
    print(f"Task directory: {path_manager.task_dir}")
    print(f"Base directory: {path_manager.base_dir}")

    # Create output directory for plots
    output_dir = Path(path_manager.get_plot_path(""))  # Get the plots directory
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir.absolute()}")

    # Load saved metrics from JSON file
    metrics_file = path_manager.get_metrics_path(f"{args.task}_metrics.json")
    try:
        with open(metrics_file, "r") as f:
            summary_metrics = json.load(f)
        print(f"Successfully loaded metrics from: {metrics_file}")
    except FileNotFoundError:
        print(f"Error: Metrics file '{metrics_file}' not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: '{metrics_file}' is not a valid JSON file.")
        return

    # Generate plots based on configuration
    if OUTPUT_CONFIG["plot_boxplot"]:
        for metric in args.metrics:
            save_path = output_dir / f"{args.task}_{metric}_boxplot.png"
            print(f"Saving boxplot to: {save_path.absolute()}")
            plot_boxplot(summary_metrics, metric_name=metric, save_path=save_path)
            print(f"Generated boxplot for {metric}")

    if OUTPUT_CONFIG["plot_training_curves"]:
        save_path = output_dir / f"{args.task}_loss_curves.png"
        print(f"Generating training curves for all windows...")
        plot_training_curves(summary_metrics, save_path=save_path)
        print(f"Generated training curves for all windows")

    if OUTPUT_CONFIG["plot_metric_curves"]:
        for metric in args.metrics:
            save_path = output_dir / f"{args.task}_{metric}_curve.png"
            print(f"Generating {metric} curves for all windows...")
            plot_metric_curves(summary_metrics, metric_name=metric, save_path=save_path)
            print(f"Generated {metric} curves for all windows")

    if OUTPUT_CONFIG["plot_test_metrics"]:
        save_path = output_dir / f"{args.task}_test_metrics.png"
        print(f"Saving test metrics to: {save_path.absolute()}")
        plot_test_metrics(summary_metrics, selected_metrics=args.metrics, save_path=save_path)
        print("Generated test metrics plot")

    # Plot ensemble metrics if requested
    if args.plot_ensemble:
        # Load ensemble metrics
        ensemble_metrics_file = path_manager.get_metrics_path(f"{args.task}_ensemble_metrics.json")
        try:
            with open(ensemble_metrics_file, "r") as f:
                ensemble_metrics = json.load(f)
            print(f"Successfully loaded ensemble metrics from: {ensemble_metrics_file}")
        except FileNotFoundError:
            print(f"Error: Ensemble metrics file '{ensemble_metrics_file}' not found.")
            return
        except json.JSONDecodeError:
            print(f"Error: '{ensemble_metrics_file}' is not a valid JSON file.")
            return

        # Save ensemble metrics plot
        save_path = output_dir / f"{args.task}_ensemble_metrics.png"
        print(f"Saving ensemble metrics to: {save_path}")
        plot_ensemble_test_metrics(metrics=args.metrics, save_path=save_path, ensemble_metrics=ensemble_metrics)
        print(f"Generated ensemble metrics plot at: {save_path}")

if __name__ == "__main__":
    main()
