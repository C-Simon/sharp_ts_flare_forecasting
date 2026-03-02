# Solar Flare Forecasting with Transformers

This project implements a transformer-based model for solar flare forecasting using multivariate time series data. The model is designed to handle missing values and variable-length time windows.

## Features

- Transformer-based architecture with attention mechanisms
- Support for multiple time windows (3h, 6h, 12h, 24h)
- Cross-validation training with per-fold calibration
- Post-hoc probability calibration (Platt scaling, Temperature scaling)
- Early stopping and model checkpointing
- Comprehensive metrics tracking (TSS, HSS, F1, AUC, ECE, Brier)
- Threshold optimization with multiple metrics

## Project Structure

```
.
├── config.py              # Configuration settings
├── train.py               # Main training script
├── models/               # Model architectures
│   └── transformer_with_attention.py
├── utils/                # Utility functions
│   ├── training.py      # Training utilities with calibration
│   ├── metrics.py       # Evaluation metrics
│   ├── datasets.py      # Dataset classes
│   ├── calibration.py   # Probability calibration (Platt, Temperature)
│   ├── eval_io.py       # Evaluation I/O and diagnostics
│   ├── threshold_optimizer.py  # Threshold optimization
│   └── plots.py         # Visualization utilities
└── data/                # Data directory (not tracked in git)
```

## Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/sharp_flare_forecasting.git
cd sharp_flare_forecasting
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Place your data files in the `data/` directory.

### Results and data location

Scripts that read results or data from another directory (e.g. a separate training run or data tree) respect the **`SHARP_FLARE_BASE`** environment variable. If unset, they use the repository root (or the script’s directory) as the base.

If your results or data live outside this repo, set the base path before running:

```bash
export SHARP_FLARE_BASE=/path/to/your/results
```

Example: if training outputs and datasets are under `/data/projects/sharp_flare`, set `SHARP_FLARE_BASE=/data/projects/sharp_flare` so analysis scripts (e.g. `compare_ensemble_performances.py`, `ablation/analyze_time_windows.py`) and queue scripts in `scripts/` use that path.

## Usage

1. Configure hyperparameters in `config.py`
2. Run training:
```bash
python train.py
```

## Configuration

The project uses a centralized configuration system in `config.py`:

- `MODEL_CONFIG`: Model architecture parameters
- `TRAINING_CONFIG`: Training hyperparameters
- `DATA_CONFIG`: Data and window settings
- `DEVICE_CONFIG`: Device configuration

## Calibration

The project includes post-hoc probability calibration to improve reliability:

### Calibration Methods
- **Platt Scaling**: Logistic regression on validation logits
- **Temperature Scaling**: Single temperature parameter optimization

### Usage
Enable calibration in your training configuration:

```python
calibration_config = {
    "enabled": True,
    "type": "platt"  # or "temperature"
}
```

### Output Artifacts
Per-fold calibration generates:
- `./calibration/{prefix}_{window}_fold{f}.json`: Calibrator parameters and diagnostics
- `./preds_val/{prefix}_{window}_fold{f}.csv`: Validation predictions with calibration
- `./preds_test/{prefix}_{window}_fold{f}.csv`: Test predictions with calibration

### Key Principles
- **Fit on validation only**: Calibrators are fitted on validation logits
- **Apply to test**: Same calibrator and threshold applied to test set
- **No test leakage**: Test labels never used for calibration or threshold selection
- **AUC invariance**: Calibration preserves ranking (AUC unchanged)
- **ECE improvement**: Calibration reduces Expected Calibration Error
- **Threshold provenance**: τ* selected on calibrated validation, applied to test

### Auto-Selection
For datasets with scarce positive samples (< 25), the system automatically chooses Temperature scaling over Platt scaling for better stability.

### Comprehensive Artifacts
Each fold generates detailed calibration reports including:
- Raw vs calibrated metrics (AUC, ECE, Brier)
- Calibrator parameters and versioning
- ECE binning details for reproducibility
- Expected confusion matrix and alert counts

## License

[Your chosen license] 