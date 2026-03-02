# Repository Cleanup Report — sharp_flare_forecasting_clean

**Generated:** Analysis only; no changes applied.

---

## 1. Structure map

### By type / directory

| Category | Location | Count / Notes |
|----------|----------|----------------|
| **Python (root)** | `*.py` at repo root | 15+ (main.py, config.py, dataset_config.py, ensemble_*, compare_*, analyze_*, generate_*, etc.) |
| **Python (utils)** | `utils/*.py` | 15 (training, metrics, path_manager, model_manager, config_manager, calibration, datasets, etc.) |
| **Python (models)** | `models/*.py` | 3 (transformer.py, transformer_with_attention.py, lstm_baseline.py) |
| **Python (configs)** | `configs/*.py` | 14 (config_m_*, config_c_*, config_x_*) |
| **Python (ablation)** | `ablation/*.py` | 3 (analyze_attention_heads_clean.py, analyze_time_windows.py, run_ablation_*.py) |
| **Python (analysis)** | `analysis/*.py` | 4 (compare_validation_ensemble, analyze_metric_discrepancies, analyze_class_imbalance, analyze_multiple_metrics) |
| **Python (calibration)** | `calibration/*.py` | 3 (analyze_calibration_issues, check_calibration_quality, compare_ensemble_calibration) |
| **Python (scripts)** | `scripts/*.py` | 1 (dataset_stats_clean_full.py) |
| **YAML** | `configs/ablation/*.yaml` | 2 (ablation_attention_heads_*.yaml) |
| **Shell** | `scripts/_queue_*.sh` | 14 (queue scripts for ablation / phases) |
| **Markdown** | Root + docs | 4 (README.md, CLEANED_REPO_ANALYSIS.md, GIT_BACKUP_STEPS.md, docs/code_documentation.md) |
| **Data/artifacts** | `ablation/analysis/`, `analysis/`, `preds_test/`, `preds_val/`, `M+_ensemble_calibrated.json` | CSVs, PNGs, JSON (generated outputs) |

### Main entry points

- **Training:** `main.py` — loads config (default `config.py` or `--config <path>`), runs CV training.
- **Ensemble evaluation:** `ensemble_evaluation_calibrated.py`, `ensemble_evaluation_unified.py` — post-training ensemble metrics.
- **Ablation runners:** `ablation/run_ablation_tmux.py`, `ablation/run_ablation_clean_tmux.py` — launch sweeps from YAML.
- **Analysis/plotting:** `compare_ensemble_performances.py`, `analyze_full_model_subsets.py`, `ablation/analyze_attention_heads_clean.py`, `ablation/analyze_time_windows.py`, `generate_confusion_matrices.py`, `visualize_ensemble_results*.py`, `main_plot_only.py`, and scripts under `analysis/`, `calibration/` — all runnable as `python script.py` (each has `if __name__ == "__main__"`).

---

## 2. Dependency analysis

### Files never imported or run as a dependency

- **`copy_to_cleaned_repo.py`** — One-off migration script; not imported. Safe to keep for history or delete if no longer needed.
- **`utils/config_tools.py`** — Defines `deep_update()`; **never imported** anywhere. Dead code unless you plan to use it.
- **`models/transformer.py`** — Defines `MaskAwareTransformerClassifier`; all code uses `models.transformer_with_attention`. This is the legacy non–attention transformer; **never imported**.

### Configs referenced only by name (string/path)

- **`configs/config_c_*.py`** — Referenced in `ensemble_evaluation_unified.py` (e.g. copy `config_c_17f_clean.py` → `config.py`). Used indirectly.
- **`configs/config_x_*.py`** — **Not referenced** in any script. Likely alternate/experimental configs; candidate for delete or archive.

### Broken / fragile imports

- **`utils/visualize_confusion_matrices.py`** — Uses `from plot_ensemble_metrics import plot_confusion_matrices` and `from path_manager import PathManager`. These assume running from `utils/` or a specific PYTHONPATH. From repo root they should be `from utils.plot_ensemble_metrics` and `from utils.path_manager`. **Fails when run as `python utils/visualize_confusion_matrices.py` from root.**

### Unused imports (by file)

- **`utils/plot_ensemble_metrics.py`** — Duplicate imports: `import matplotlib.pyplot as plt`, `import os`, `import json` appear twice (lines 2–3 and 4–7).
- No project-wide unused-import scan was run (e.g. with `vulture` or `pyflakes`); recommend adding that in a follow-up.

---

## 3. Junk / temporary files

### Script names matching junk patterns

| File | Reason |
|------|--------|
| **`batch_automate_v2.py`** | `_v2` suggests iterative draft; still used (imports `dataset_config`, uses `config_backup`). Keep but consider renaming to drop `_v2` if it is the canonical script. |
| **`config_backup.py`** | Name suggests backup; **used** by `batch_automate_v2.py` as backup config. Keep. |
| **`generate_confusion_matrices.py`** | “generate” — one-off style name but is a real analysis script. Keep. |
| **`copy_to_cleaned_repo.py`** | One-off migration; not part of core pipeline. **Candidate for delete** after cleanup is done. |

### Documentation that is meta / one-off

- **`CLEANED_REPO_ANALYSIS.md`** — Describes how to copy to cleaned repo and what scripts do. Useful for onboarding; keep.
- **`GIT_BACKUP_STEPS.md`** — Instructions for fixing/backing up git and paths like `/bigdisk/simone/...`. Keep for reference or move to `docs/`; contains machine-specific paths.

### Exploratory notebooks

- No Jupyter notebooks (`.ipynb`) found in the repo.

---

## 4. Security scan

### Hardcoded absolute paths

- **`/bigdisk/simone/sharp_flare_forecasting`** (results/data base path) appears in:
  - `ablation/analyze_time_windows.py` — `RESULTS_BASE`
  - `ablation/analyze_attention_heads_clean.py` — `RESULTS_BASE`
  - `analyze_full_model_subsets.py` — `base_dir`
  - `compare_ensemble_performances.py` — `results_base`
- **`GIT_BACKUP_STEPS.md`** — Multiple `/bigdisk/simone/...` and `cd /bigdisk/...` (documentation only).
- **`run_lstm_clean_multi_seed.py`**, **`run_lstm_multi_seed.py`** — Comments mention `cd /bigdisk/simone/sharp_flare_forecasting` (usage note).
- **All 14 `scripts/_queue_*.sh`** — `cd /bigdisk/simone/sharp_flare_forecasting` at top.

**Recommendation:** Replace with a single configurable base path (e.g. env var `SHARP_FLARE_RESULTS_BASE` or a `paths.yaml`) so the repo is portable and safe to publish.

### API keys, tokens, passwords

- **None found** in `.py` or config files (no `api_key`, `password`, `secret`, `token` literals).

### .env and credential files

- **`.gitignore`** does **not** list `.env`, `*.pem`, `credentials`, or `secrets`. If you ever add env-based config or keys, add:
  - `.env`, `.env.*`, `*.pem`, `credentials*`, `secrets/`

### Sensitive data in repo

- **`preds_test/`**, **`preds_val/`** — Contain CSV prediction outputs; not in `.gitignore`. Consider adding `preds_test/`, `preds_val/` (and optionally `preds_*/`) to avoid committing large or machine-specific outputs.
- **`M+_ensemble_calibrated.json`** — Sample or cached ensemble metrics; fine to keep or add to `.gitignore` if regeneratable.

---

## 5. Code hygiene

### Debug print statements

- **Many files** use `print()` for progress and results (e.g. “Loading…”, “Saved to …”, “Dataset: …”). Counts range from a few to dozens per file (e.g. ablation scripts, training, visualization). These are **informational**, not temporary `print` debugging. Optional: replace with `logging` for levels (info/debug) and to reduce noise.

### TODO / FIXME / HACK / XXX

- **None** found in the codebase.

### Commented-out code blocks

- Not systematically scanned. A few files (e.g. `utils/config_tools.py`) have trailing blank lines; no large commented blocks were flagged in the sampled files.

---

## 6. Dependencies (requirements.txt)

- **Listed:** `torch`, `numpy`, `tqdm`, `h5py`, `matplotlib`, `scikit-learn` (all used).
- **Used but not in requirements.txt:**
  - **`pandas`** — Used in ablation, analysis, calibration, visualization scripts. **Add to requirements.**
  - **`scipy`** — Used in `utils/training.py`, `utils/calibration.py`, ablation and analysis scripts. **Add to requirements.**
- **seaborn** — Used in several scripts; not in `requirements.txt`. **Add** if you want reproducible environments.

No packages in `requirements.txt` appear unused (torch, numpy, tqdm, h5py, matplotlib, scikit-learn are all referenced).

---

## 7. Structured summary

### Essential files — keep as-is (core pipeline and config)

- `main.py`, `config.py`, `dataset_config.py`
- `ensemble_evaluation_calibrated.py`, `ensemble_evaluation_unified.py`
- `utils/`: `training.py`, `path_manager.py`, `model_manager.py`, `config_manager.py`, `metrics_manager.py`, `metrics.py`, `datasets.py`, `losses.py`, `calibration.py`, `eval_io.py`, `plots.py`, `split_manager.py`, `threshold_optimizer.py`, `plot_ensemble_metrics.py`
- `models/transformer_with_attention.py`, `models/lstm_baseline.py`
- `configs/config_m_*.py` (used by main/run_lstm/ablation)
- `configs/ablation/*.yaml`
- `ablation/run_ablation_tmux.py`, `ablation/run_ablation_clean_tmux.py`, `ablation/analyze_attention_heads_clean.py`, `ablation/analyze_time_windows.py`
- `compare_ensemble_performances.py`, `analyze_full_model_subsets.py`, `generate_confusion_matrices.py`
- `run_lstm_clean_multi_seed.py`, `run_lstm_multi_seed.py`
- `batch_automate_v2.py`, `config_backup.py` (used by batch_automate)
- `visualize_ensemble_results.py`, `visualize_ensemble_results_calibrated.py`, `main_plot_only.py`
- `visualise_attention.py`, `attention_explorer.py`
- `analysis/*.py`, `calibration/*.py`, `scripts/dataset_stats_clean_full.py`
- `check_dataset_sizes.py`
- `README.md`, `docs/code_documentation.md`

### Files to clean — keep but need edits

| File | Issue | Action |
|------|--------|--------|
| **`utils/visualize_confusion_matrices.py`** | Imports `plot_ensemble_metrics` and `path_manager` without `utils.`; breaks from repo root. | Change to `from utils.plot_ensemble_metrics import ...` and `from utils.path_manager import PathManager`. |
| **`utils/plot_ensemble_metrics.py`** | Duplicate imports (matplotlib, os, json). | Remove duplicate lines. |
| **Hardcoded `/bigdisk/simone/sharp_flare_forecasting`** | In 4 Python files and 14 shell scripts. | Introduce one configurable base (env or config), use it everywhere, document in README. |
| **`.gitignore`** | Missing `.env`, `preds_test/`, `preds_val/`. | Add `.env`, `.env.*`, `preds_test/`, `preds_val/` (and optionally `preds_*/`). |
| **`requirements.txt`** | Missing `pandas`, `scipy`, `seaborn`. | Add: `pandas`, `scipy`, `seaborn` with minimum versions. |

### Files to delete — safe to remove (with rationale)

| File | Reason |
|------|--------|
| **`copy_to_cleaned_repo.py`** | One-off migration script; repo is already the “cleaned” copy. No other file imports or calls it. |
| **`utils/config_tools.py`** | Never imported; `deep_update()` unused. Remove unless you plan to use it. |
| **`models/transformer.py`** | Legacy transformer; all code uses `transformer_with_attention`. Never imported. |
| **`configs/config_x_17f_random_clean.py`** | Not referenced anywhere. |
| **`configs/config_x_22f_random_all.py`** | Not referenced anywhere. |

Optional (archive or delete after confirmation):

- **`CLEANED_REPO_ANALYSIS.md`** — Can move to `docs/` or keep at root.
- **`GIT_BACKUP_STEPS.md`** — Machine-specific; keep in `docs/` or remove once no longer needed.
- **`M+_ensemble_calibrated.json`** — Sample output; delete if regeneratable and you want a lean repo, or add to `.gitignore`.

### Security issues — must fix before publishing

1. **Hardcoded base path** — Replace `/bigdisk/simone/sharp_flare_forecasting` in all Python and shell scripts with a configurable value (e.g. `SHARP_FLARE_BASE` or a config file) and document it.
2. **`.gitignore`** — Add `.env`, `.env.*`, and prediction output dirs (`preds_test/`, `preds_val/` or `preds_*/`) so credentials and large outputs are not committed.

### Unused dependencies

- **None** in `requirements.txt`. All listed packages are used.
- **Missing from requirements:** `pandas`, `scipy`, `seaborn` — add these.

---

**Next steps:** Say *"Now apply all the safe deletions"* to remove only the files listed under “Files to delete,” or request edits section-by-section (e.g. fix imports, then paths, then .gitignore).
