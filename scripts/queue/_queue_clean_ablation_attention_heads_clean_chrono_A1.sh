#!/usr/bin/env bash
set -u
echo "[ablation_clean] started: $(date -Is)"
BASE_DIR="${SHARP_FLARE_BASE:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$BASE_DIR"
source venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export CUDA_VISIBLE_DEVICES=0

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers2_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers4_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim64_layers6_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers2_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers4_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim128_layers6_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers2_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers4_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads1_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads2_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads4_lr0.001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr5e-05_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0001_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.0005_s2/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s0/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s1/DONE; fi
sleep 5
fi

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2 (DONE exists)"; sleep 5; else
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2/logs
mkdir -p results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2
(python3 train.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2.py) > results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation_clean/ablation_clean_heads/TRANSFORMER_ATTENTION_baseline_dim256_layers6_heads8_lr0.001_s2/DONE; fi
sleep 5
fi

echo "[ablation_clean] finished: $(date -Is)"
