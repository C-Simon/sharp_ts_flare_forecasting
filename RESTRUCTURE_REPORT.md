# Restructure application report

## Files moved (old → new)

### Root renames
- `main.py` → `train.py`
- `ensemble_evaluation_unified.py` → `evaluate.py`

### Configs
- All `configs/config_m_*.py` and `configs/config_c_*.py` (14 files) → `configs/base/`

### Source
- `models/transformer_with_attention.py` → `src/models/transformer_with_attention.py`
- `models/lstm_baseline.py` → `src/models/lstm_baseline.py`
- All `utils/*.py` (15 files) → `src/utils/`

### Analysis
- `compare_ensemble_performances.py` → `analysis/compare_ensemble_performances.py`
- `analyze_full_model_subsets.py` → `analysis/analyze_full_model_subsets.py`
- `generate_confusion_matrices.py` → `analysis/generate_confusion_matrices.py`
- `visualize_ensemble_results.py` → `analysis/visualize_ensemble_results.py`
- `visualize_ensemble_results_calibrated.py` → `analysis/visualize_ensemble_results_calibrated.py`
- `visualise_attention.py` → `analysis/visualize_attention.py` (US spelling)
- `attention_explorer.py` → `analysis/attention_explorer.py`
- `main_plot_only.py` → `analysis/main_plot_only.py`
- `ensemble_evaluation_calibrated.py` → `analysis/ensemble_evaluation_calibrated.py`
- `analysis/analyze_class_imbalance.py` → `analysis/metrics/analyze_class_imbalance.py`
- `analysis/analyze_metric_discrepancies.py` → `analysis/metrics/analyze_metric_discrepancies.py`
- `analysis/analyze_multiple_metrics.py` → `analysis/metrics/analyze_multiple_metrics.py`
- `analysis/compare_validation_ensemble.py` → `analysis/metrics/compare_validation_ensemble.py`
- `calibration/analyze_calibration_issues.py` → `analysis/calibration/analyze_calibration_issues.py`
- `calibration/check_calibration_quality.py` → `analysis/calibration/check_calibration_quality.py`
- `calibration/compare_ensemble_calibration.py` → `analysis/calibration/compare_ensemble_calibration.py`

### Scripts and docs
- All `scripts/_queue_*.sh` (14 files) → `scripts/queue/`
- `CLEANED_REPO_ANALYSIS.md` → `docs/CLEANED_REPO_ANALYSIS.md`
- `CLEANUP_REPORT.md` → `docs/CLEANUP_REPORT.md`
- `check_dataset_sizes.py` → `scripts/check_dataset_sizes.py`

---

## Files with imports updated to `src.utils.*` / `src.models.*`

- `src/utils/plot_ensemble_metrics.py`
- `src/utils/visualize_confusion_matrices.py`
- `src/utils/model_manager.py`
- `src/utils/split_manager.py`
- `src/utils/losses.py`
- `src/utils/threshold_optimizer.py`
- `src/utils/metrics_manager.py`
- `src/utils/training.py`
- `train.py`
- `evaluate.py`
- `analysis/analyze_full_model_subsets.py`
- `analysis/ensemble_evaluation_calibrated.py`
- `analysis/visualize_ensemble_results_calibrated.py`
- `analysis/visualize_ensemble_results.py`
- `analysis/visualize_attention.py`
- `analysis/attention_explorer.py`
- `analysis/main_plot_only.py`
- `analysis/calibration/compare_ensemble_calibration.py`

---

## Other reference updates

- **batch_automate.py:** `configs_dir` → `configs/base`; `main.py` → `train.py`; paths to `analysis/ensemble_evaluation_calibrated.py` and `analysis/visualize_ensemble_results_calibrated.py`
- **run_lstm_clean_multi_seed.py, run_lstm_multi_seed.py:** config paths → `configs/base/...`; `main.py` → `train.py` in tmux command
- **scripts/queue/*.sh (14 files):** `BASE_DIR` fixed to `$(cd "$(dirname "$0")/../.." && pwd)`; `main.py` → `train.py`; `ensemble_evaluation_calibrated.py` → `analysis/ensemble_evaluation_calibrated.py`
- **configs/ablation/ablation_attention_heads_*.yaml:** `base_command` updated to `train.py` and `analysis/ensemble_evaluation_calibrated.py`
- **evaluate.py:** docstring example path → `configs/base/config_c_17f_random_clean.py`
- **README.md:** `main.py` → `train.py` in structure and usage

---

## Final grep – remaining references (manual review)

These are in **documentation/meta** only; no code or runtime paths use the old names.

| Location | Reference | Note |
|----------|-----------|------|
| `RESTRUCTURE_DRY_RUN.md` | main.py, ensemble_evaluation_unified, visualise_attention, config_m_ | Dry-run log; can archive or delete |
| `docs/CLEANUP_REPORT.md` | main.py, ensemble_evaluation_*.py, configs/config_*, visualise_attention | Historical; update if you want docs to match new layout |
| `docs/CLEANED_REPO_ANALYSIS.md` | main.py, ensemble_evaluation_calibrated, config_m_* | Same as above |
| `docs/code_documentation.md` | main.py, visualise_attention.py (many) | User-facing; recommend updating to `train.py` and `analysis/visualize_attention.py` |

No remaining `from utils.` or `from models.` in any `.py` file. All `config_m_`/`config_c_` references in code use `configs/base/`.
