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

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrTrue_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calTrue_thrFalse_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrTrue_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempnone_calFalse_thrFalse_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrTrue_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calTrue_thrFalse_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrTrue_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_tempsinusoidal_calFalse_thrFalse_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrTrue_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calTrue_thrFalse_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrTrue_maskFalse_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskTrue_s2/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s0/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s1/DONE; fi
sleep 5

echo "\n=== START TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2 @ $(date -Is) ==="
if [ -f results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2/DONE ]; then echo "[skip] TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2 (DONE exists)"; sleep 5; continue; fi
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2/logs
mkdir -p results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2
(python3 train.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2.py && python3 analysis/ensemble_evaluation_calibrated.py --config configs/ablation/runs/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2.py) > results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2/logs/run.log 2>&1
exitcode=$?
echo "=== END TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2 exit=$exitcode @ $(date -Is) ==="
if [ $exitcode -eq 0 ]; then touch results/ablation/TRANSFORMER_ATTENTION_temptime_delta_calFalse_thrFalse_maskFalse_s2/DONE; fi
sleep 5

echo "[ablation] finished: $(date -Is)"
