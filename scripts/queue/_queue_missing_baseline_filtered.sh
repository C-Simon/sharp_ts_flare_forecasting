#!/usr/bin/env bash
set -u
echo "[ablation] started: $(date -Is)"
BASE_DIR="${SHARP_FLARE_BASE:-$(cd "$(dirname "$0")/../.." && pwd)}"
cd "$BASE_DIR"
source venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE
export CUDA_VISIBLE_DEVICES=0

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers2_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers4_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers6_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim64_layers8_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers2_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers4_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers6_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim128_layers8_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers2_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers4_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers6_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim256_layers8_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers2_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers4_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers6_lr0.001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0001_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.0005_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2 @ $(date -Is) ==="
if [ -f results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2
mkdir -p results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2
(python3 train.py --config configs/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2.py) > results/ablation/missing_baseline/logs/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/missing_baseline/TRANSFORMER_ATTENTION_baseline_dim512_layers8_lr0.001_s2/DONE; fi
sleep 5

echo "[ablation] finished: $(date -Is)"
