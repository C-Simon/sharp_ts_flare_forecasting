# Analysis: How results are produced and what to copy to the cleaned repo

**Purpose:** Identify main scripts and dependencies so we can copy only the essential code into a new repo **without modifying or removing anything** from this (backup) repo.

---

## 1. How results are produced

### Training (single run)

- **Entry:** `main.py --config <path_to_config.py>`
- **Flow:** Loads config → `PathManager`, `ModelManager`, `MetricsManager`, `ConfigManager` → `run_cv_training()` in `utils/training.py` → 5-fold CV: train/val per fold, optional calibration & threshold optimization, test evaluation per fold → saves models (`.pt`), metrics (JSON), config snapshot, calibration artifacts.
- **Config:** Either default `config.py` (which uses `dataset_config.py`) or a run-specific `.py` under `configs/`.

### Ensemble evaluation

- **Entry:** `ensemble_evaluation_calibrated.py --config <path_to_config.py>`
- **Flow:** Loads same config → loads per-fold calibration and thresholds from training run → runs each fold’s model on test set → aggregates (majority vote, average probs, weighted calibrated + weighted threshold) → saves ensemble metrics JSON.
- **Typical use:** Run after `main.py` for the same config (e.g. ablation: `main.py --config X && ensemble_evaluation_calibrated.py --config X`).

### Ablations

- **Runners:** `ablation/run_ablation_tmux.py` (full/original dataset), `ablation/run_ablation_clean_tmux.py` (clean dataset).
- **Config:** YAML in `configs/ablation/` (e.g. `ablation_attention_heads_clean_chrono_A1.yaml`, `ablation_attention_heads_original_A1.yaml`). These define the sweep; the runners generate per-run `.py` configs under `configs/ablation/runs/<name>/` and launch `main.py` and `ensemble_evaluation_calibrated.py` for each.
- **Analysis:** `ablation/analyze_attention_heads_clean.py`, `ablation/analyze_baseline_results.py`, etc. read metrics from result dirs and produce tables/plots.

### LSTM baseline

- **Entry:** `run_lstm_clean_multi_seed.py` (or similar) runs multiple seeds; each seed uses a config under `configs/` (e.g. `config_m_17f_clean_chrono_lstm_s0.py`) and calls `main.py` with that config.

---

## 2. Main scripts (to copy)

| Script | Role |
|--------|------|
| `main.py` | Training entry (CV, saves models & metrics). |
| `config.py` | Default config; uses `dataset_config.py`. |
| `dataset_config.py` | Dataset definitions and `AVAILABLE_DATASETS`. |
| `ensemble_evaluation_calibrated.py` | Ensemble evaluation after training. |
| `ablation/run_ablation_tmux.py` | Ablation runner (original/full dataset). |
| `ablation/run_ablation_clean_tmux.py` | Ablation runner (clean dataset). |
| `ablation/analyze_attention_heads_clean.py` | Analyze ablation results (clean). |
| `ablation/analyze_baseline_results.py` | Analyze baseline/ablation results. |
| `run_lstm_clean_multi_seed.py` | Multi-seed LSTM runs (clean). |
| `scripts/dataset_stats_clean_full.py` | Dataset stats (clean vs full). |

Other root-level scripts (e.g. `compare_ensemble_performances.py`, `analyze_full_model_subsets.py`, `visualise_attention.py`, `generate_confusion_matrices.py`) are analysis/visualization; include them if you want the same toolbox in the cleaned repo.

---

## 3. Dependencies (all under `utils/` and `models/`)

- **`utils/`:** `training.py`, `path_manager.py`, `model_manager.py`, `metrics_manager.py`, `config_manager.py`, `datasets.py`, `metrics.py`, `losses.py`, `calibration.py`, `threshold_optimizer.py`, `plots.py`, `eval_io.py`, `split_manager.py`, and any other modules used by the above scripts.
- **`models/`:** `transformer_with_attention.py`, `transformer.py`, `lstm_baseline.py` (model_manager imports these).

All of `utils/` and `models/` are required for training and ensemble evaluation.

---

## 4. Configs to copy

- **Base configs:** `configs/config_m_22f_all.py`, `configs/config_m_17f_clean.py`, `configs/config_m_17f_clean_chrono_lstm_s0.py` (and s1, s2), `configs/config_m_22f_chrono_all_lstm_s0.py` (and s1, s2), and any other base configs you use (e.g. random splits).
- **Ablation:** Only the **YAML** files in `configs/ablation/` (e.g. `ablation_attention_heads_clean_chrono_A1.yaml`, `ablation_attention_heads_original_A1.yaml`). The runners generate the per-run `.py` configs under `configs/ablation/runs/` when you run an ablation; the cleaned repo does not need to copy those generated files (they can be recreated).

---

## 5. What NOT to copy (keep only in backup repo)

- **`data/`** – datasets (large; not in git).
- **`results/`** – all training/ensemble outputs (backup only).
- **`.git/`** – we are building a new repo in a new directory.
- **`venv/`** – virtualenv; recreated in new repo.
- **`configs/ablation/runs/`** – generated run configs (optional to copy; can be regenerated from YAML).
- **`*.pt`, `*.h5`** – models and data files (excluded by .gitignore anyway).

---

## 6. Summary: minimal set for cleaned repo

1. **Root:** `main.py`, `config.py`, `dataset_config.py`, `ensemble_evaluation_calibrated.py`, `run_lstm_clean_multi_seed.py`, `README.md`, `requirements.txt`, `.gitignore`, and any other root scripts you want (analysis/viz).
2. **`models/`** – all `.py` (transformer_with_attention, transformer, lstm_baseline).
3. **`utils/`** – all `.py`.
4. **`ablation/`** – all `.py` and optionally no subdirs (runs are generated).
5. **`configs/`** – base `.py` configs; `configs/ablation/*.yaml` only (no `configs/ablation/runs/` unless you want to ship generated configs).
6. **`scripts/`** – e.g. `dataset_stats_clean_full.py`.
7. **`analysis/`** – if you use it (e.g. `compare_validation_ensemble.py`).
8. **`calibration/`** – if you use those scripts.

This document is for reference; the actual copy is done by `copy_to_cleaned_repo.py` (or `.sh`) without modifying this repo.
