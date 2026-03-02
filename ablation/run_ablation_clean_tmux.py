#!/usr/bin/env python3
import argparse, itertools, json, os, shlex, subprocess, sys, time
from pathlib import Path

try:
    import yaml
except ImportError:
    print("Please: pip install PyYAML", file=sys.stderr); sys.exit(1)

# --------- helpers ----------
def deep_put(d, dotted_key, value):
    cur = d
    parts = dotted_key.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value

def product_dict(d):
    if not d:
        return [dict()]
    keys = list(d.keys())
    vals = [d[k] for k in keys]
    out = []
    for combo in itertools.product(*vals):
        out.append(dict(zip(keys, combo)))
    return out

def flatten(prefix, obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            flatten(f"{prefix}{k}.", v, out)
    else:
        out[prefix[:-1]] = obj

# --------- emit run-specific config.py files ----------
# We'll read the base config.py and modify only the specific keys that change

def write_run_config(path: Path, overrides: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Generate a clean config file from scratch with fixed data configuration
    config_lines = [
        'import torch',
        'from dataset_config import AVAILABLE_DATASETS',
        '',
        '# Get the specific dataset configuration',
        f'CURRENT_DATASET = {overrides.get("CURRENT_DATASET", {})}',
        '',
        '# Current model selection',
        f'CURRENT_MODEL = "{overrides.get("CURRENT_MODEL", "TRANSFORMER")}"',
        '',
        '# Task configuration - from specific dataset',
        'TASK_CONFIG = {',
        f'    "name": "{overrides.get("CURRENT_DATASET", {}).get("name", "M+")}",',
        f'    "data_prefix": "{overrides.get("TASK_CONFIG", {}).get("data_prefix", "")}",',
        '}',
        '',
        '# Model hyperparameters - from specific dataset',
        'MODEL_CONFIG = {',
        f'    "input_dim": {overrides.get("MODEL_CONFIG", {}).get("input_dim", 17)},',
        f'    "model_dim": {overrides.get("MODEL_CONFIG", {}).get("model_dim", 64)},',
        f'    "num_heads": {overrides.get("MODEL_CONFIG", {}).get("num_heads", 4)},',
        f'    "num_layers": {overrides.get("MODEL_CONFIG", {}).get("num_layers", 2)},',
        '    "dropout_prob": 0.3,',
        f'    "temporal_encoding": "{overrides.get("MODEL_CONFIG", {}).get("temporal_encoding", "none")}",  # "none", "sinusoidal", "time_delta"',
        f'    "use_mask_concatenation": {str(overrides.get("MODEL_CONFIG", {}).get("use_mask_concatenation", True))},  # Whether to concatenate mask with features',
        '}',
        '',
        '# Training hyperparameters',
        'TRAINING_CONFIG = {',
        '    "batch_size": 64,',
        f'    "learning_rate": {overrides.get("TRAINING_CONFIG", {}).get("learning_rate", 1e-4)},',
        '    "weight_decay": 1e-4,',
        '    "num_epochs": 100,',
        '    "patience": 20,',
        '    "n_folds": 5,',
        '    "lr_scheduler": {',
        '        "type": "CosineAnnealingLR",',
        '        "T_max": 100,',
        '        "eta_min": 1e-6,',
        '    },',
        '    "threshold_optimization": {',
        f'        "enabled": {str(overrides.get("TRAINING_CONFIG", {}).get("threshold_optimization", {}).get("enabled", True))},',
        '        "metric": "TSS",',
        '        "n_thresholds": 50,',
        '        "threshold_range": [0.0, 1.0],',
        '        "min_recall": 0.6,',
        '        "min_precision": 0.3,',
        '        "optimize_every_epoch": True,',
        '    },',
        '    "calibration": {',
        f'        "enabled": {str(overrides.get("TRAINING_CONFIG", {}).get("calibration", {}).get("enabled", True))},',
        '        "kind": "auto",',
        '        "few_pos_threshold": 25,',
        '        "n_bins": 10',
        '    },',
        '    "early_stopping": {',
        '        "monitor": "TSS",',
        '        "mode": "max",',
        '        "min_delta": 1e-3,',
        '        "patience": 20',
        '    },',
        '    "loss_function": {',
        '        "type": "bce",',
        '        "curriculum": {',
        '            "alpha": 0.5,',
        '            "gamma": 2.0,',
        '            "warmup_epochs": 5,',
        '            "transition_epochs": 10,',
        '            "eps": 1e-6,',
        '        },',
        '        "focal": {',
        '            "alpha": 0.96,',
        '            "gamma": 2.0,',
        '            "eps": 1e-6,',
        '        },',
        '        "asymmetric_focal": {',
        '            "alpha": 0.96,',
        '            "gamma_pos": 5.0,',
        '            "gamma_neg": 2.0,',
        '            "eps": 1e-6,',
        '        }',
        '    }',
        '}',
        '',
        '# Data configuration - Fixed for 24h window only',
        'DATA_CONFIG = {',
        f'    "base_path": "{overrides.get("DATA_CONFIG", {}).get("base_path", "")}",',
        f'    "window_only": "{overrides.get("DATA_CONFIG", {}).get("window_only", "24h")}",',
        '    "window_map": {',
    ]
    
    # Add window_map entries
    window_map = overrides.get("DATA_CONFIG", {}).get("window_map", {"24h": 121})
    for window, size in window_map.items():
        config_lines.append(f'        "{window}": {size},')
    
    config_lines.extend([
        '    },',
        '    "window_descriptions": {',
    ])
    
    # Add window_descriptions entries
    window_descriptions = overrides.get("DATA_CONFIG", {}).get("window_descriptions", {"24h": "24-Hour Window"})
    for window, desc in window_descriptions.items():
        config_lines.append(f'        "{window}": "{desc}",')
    
    config_lines.extend([
        '    },',
        '}',
        '',
        '# Device configuration',
        'DEVICE_CONFIG = {',
        '    "device": "cuda" if torch.cuda.is_available() else "cpu"',
        '}',
        '',
        '# Output configuration',
        'OUTPUT_CONFIG = {',
        f'    "results_dir": "{overrides.get("OUTPUT_CONFIG", {}).get("results_dir", "results/ablation_clean")}",',
        '    "save_models": True,',
        '    "plot_metrics": ["TSS", "HSS", "F1", "MCC"],',
        '    "plot_training_curves": True,',
        '    "plot_metric_curves": True,',
        '    "plot_boxplot": True,',
        '    "plot_test_metrics": True,',
        '}',
        '',
        'def get_model_config():',
        '    """Returns the appropriate model configuration based on CURRENT_MODEL."""',
        '    if CURRENT_MODEL == "LSTM":',
        '        return LSTM_CONFIG',
        '    return MODEL_CONFIG',
        '',
    ])
    
    # Add seed at the end if provided
    if "seed" in overrides and overrides["seed"] is not None:
        config_lines.extend([
            '# Seed for reproducibility',
            f'SEED = {overrides["seed"]}',
ok            '',
            '# Initialize random seeds for reproducibility',
            'import random',
            'import numpy as np',
            'import torch',
            '',
            'def set_seed(seed):',
            '    """Set all random seeds for reproducibility."""',
            '    random.seed(seed)',
            '    np.random.seed(seed)',
            '    torch.manual_seed(seed)',
            '    if torch.cuda.is_available():',
            '        torch.cuda.manual_seed(seed)',
            '        torch.cuda.manual_seed_all(seed)',
            '    # Ensure deterministic behavior',
            '    torch.backends.cudnn.deterministic = True',
            '    torch.backends.cudnn.benchmark = False',
            '',
            '# Set the seed',
            'set_seed(SEED)',
        ])
    
    # Write the config file
    final_content = '\n'.join(config_lines)
    path.write_text(final_content, encoding="utf-8")

# --------- queue script ----------
def write_queue(queue_path, runs, cwd, venv, sleep_s, omp_threads, gpu_id):
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    with open(queue_path, "w") as f:
        f.write("#!/usr/bin/env bash\nset -u\n")
        f.write(f'echo "[ablation_clean] started: $(date -Is)"\n')
        f.write(f"cd {shlex.quote(str(cwd))}\n")
        if venv:
            f.write(f"source {shlex.quote(venv)}\n")
        # threads & single GPU pin
        f.write(f"export OMP_NUM_THREADS={int(omp_threads)}\n")
        f.write(f"export MKL_NUM_THREADS={int(omp_threads)}\n")
        f.write(f"export OPENBLAS_NUM_THREADS={int(omp_threads)}\n")
        f.write(f"export NUMEXPR_NUM_THREADS={int(omp_threads)}\n")
        f.write("export HDF5_USE_FILE_LOCKING=FALSE\n")
        if gpu_id is not None:
            f.write(f"export CUDA_VISIBLE_DEVICES={int(gpu_id)}\n")
        f.write("\n")

        for r in runs:
            f.write(f'echo "\\n=== START {r["name"]} @ $(date -Is) ==="\n')
            if r["done"] and r["skip_if_done"]:
                f.write(f'if [ -f {shlex.quote(r["done"])} ]; then echo "[skip] {r["name"]} (DONE exists)"; sleep {sleep_s}; else\n')
                f.write(f"mkdir -p {shlex.quote(os.path.dirname(r['log']))}\n")
                f.write(f"mkdir -p {shlex.quote(os.path.dirname(r['done']))}\n")
                # Inject the {conf} placeholder at runtime
                cmd = r["cmd"].format(conf=shlex.quote(r["conf"]))
                f.write(f"({cmd}) > {shlex.quote(r['log'])} 2>&1\n")
                f.write("exitcode=$?\n")
                f.write(f'echo "=== END {r["name"]} exit=$exitcode @ $(date -Is) ==="\n')
                f.write(f'if [ $exitcode -eq 0 ]; then touch {shlex.quote(r["done"])}; fi\n')
                f.write(f"sleep {int(sleep_s)}\n")
                f.write("fi\n\n")
            else:
                f.write(f"mkdir -p {shlex.quote(os.path.dirname(r['log']))}\n")
                f.write(f"mkdir -p {shlex.quote(os.path.dirname(r['done']))}\n")
                # Inject the {conf} placeholder at runtime
                cmd = r["cmd"].format(conf=shlex.quote(r["conf"]))
                f.write(f"({cmd}) > {shlex.quote(r['log'])} 2>&1\n")
                f.write("exitcode=$?\n")
                f.write(f'echo "=== END {r["name"]} exit=$exitcode @ $(date -Is) ==="\n')
                f.write(f'if [ $exitcode -eq 0 ]; then touch {shlex.quote(r["done"])}; fi\n')
                f.write(f"sleep {int(sleep_s)}\n\n")

        f.write('echo "[ablation_clean] finished: $(date -Is)"\n')
    os.chmod(queue_path, 0o755)

def main():
    ap = argparse.ArgumentParser(description="Sequential ablation runner for clean dataset (tmux, single GPU).")
    ap.add_argument("--grid", required=True, help="YAML grid.")
    ap.add_argument("--session", default=None, help="tmux session name.")
    ap.add_argument("--venv", default="venv/bin/activate", help="path to venv activate.")
    ap.add_argument("--cwd", default=str(Path.cwd()), help="tmux working dir.")
    ap.add_argument("--sleep", type=int, default=5, help="seconds between runs.")
    ap.add_argument("--omp", type=int, default=1, help="BLAS threads.")
    ap.add_argument("--gpu", type=int, default=0, help="GPU id to pin (CUDA_VISIBLE_DEVICES).")
    ap.add_argument("--kill-existing", action="store_true", help="kill session if exists.")
    ap.add_argument("--dry-run", action="store_true", help="print plan only.")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.grid).read_text())
    base_cmd = cfg["base_command"].strip()
    fixed = cfg.get("fixed", {}) or {}
    sweep = cfg.get("sweep", {}) or {}
    name_tmpl = cfg.get("name_template", "{seed}")
    conf_tmpl = cfg.get("conf_template", "configs/ablation/runs/{name}.py")
    logdir_tmpl = cfg.get("logdir_template", "results/ablation_clean/{name}/logs")
    done_tmpl = cfg.get("done_file_template", "results/ablation_clean/{name}/DONE")
    skip_done = bool(cfg.get("skip_if_done", True))

    # expand sweep
    choices = product_dict(sweep)
    if not choices:
        choices = [dict()]

    runs = []
    for choice in choices:
        # assemble nested overrides from dotted keys
        overrides = {}
        # fixed first
        for k, v in fixed.items():
            if "." in k:
                deep_put(overrides, k, v)
            else:
                overrides[k] = v
        # then the choice
        for k, v in choice.items():
            if "." in k:
                deep_put(overrides, k, v)
            else:
                overrides[k] = v

        # name rendering supports both nested and dotted
        flat = {}
        flatten("", overrides, flat)
        # Create format map with both dotted and underscore versions
        fmt_map = {}
        for k, v in flat.items():
            # Add both dotted and underscore versions
            fmt_map[k] = v
            fmt_map[k.replace(".", "_")] = v
        
        # Add nested structure for direct access (e.g., TRAINING_CONFIG.learning_rate)
        def add_nested_access(d, prefix=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    add_nested_access(v, f"{prefix}{k}.")
                else:
                    fmt_map[f"{prefix}{k}"] = v
        
        add_nested_access(overrides)
        name = name_tmpl.format(**fmt_map)
        conf = conf_tmpl.format(name=name, **fmt_map)
        logdir = logdir_tmpl.format(name=name, **fmt_map)
        done = done_tmpl.format(name=name, **fmt_map)

        # write per-run config
        write_run_config(Path(conf), overrides)

        runs.append({
            "name": name,
            "conf": conf,
            "cmd": base_cmd,
            "log": str(Path(logdir) / "run.log"),
            "done": done,
            "skip_if_done": skip_done,
        })

    queue_path = Path("scripts") / f"_queue_clean_{Path(args.grid).stem}.sh"
    write_queue(queue_path, runs, Path(args.cwd), args.venv, args.sleep, args.omp, args.gpu)

    session = args.session or f"ablate_clean_{Path(args.grid).stem}"
    if args.dry_run:
        plan = { "session": session, "queue": str(queue_path),
                 "runs": [{"name": r["name"], "conf": r["conf"], "log": r["log"], "done": r["done"]} for r in runs] }
        print(json.dumps(plan, indent=2))
        print(f"[dry-run] queue at {queue_path}")
        return

    if args.kill_existing:
        subprocess.run(["tmux", "kill-session", "-t", session], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.check_call(["tmux", "new-session", "-d", "-s", session, "-c", args.cwd])
    subprocess.check_call(["tmux", "send-keys", "-t", session, f"bash {shlex.quote(str(queue_path))}", "C-m"])

    print(f"launched tmux session: {session}")
    print(f"   queue: {queue_path}")
    print("   attach: tmux a -t", session)
    print("   ls:     tmux ls")

if __name__ == "__main__":
    main()

