#!/bin/bash
# B1 matched-confound matrix: 2 arms x 3 datasets x 5 seeds = 30 runs.
#
# Queued behind the per-dataset calibration. Waits for its DONE flag, then
# derives each dataset's soft target by INTERPOLATION between measured points.
# If any dataset's points fail to bracket its goal, b1_pick_targets.py exits
# non-zero and this script launches NOTHING -- an uncalibrated target would
# recreate the unmatched-executed-FLOPs defect (R2 #5) that B1 exists to fix.
#
# Matched across both arms: annealed Gumbel tau (1.0->0.1 over 2,500 steps),
# 3x mask-logit LR (already equal in both arms), 10% per-layer min-width floor,
# and executed FLOPs matched via the calibrated soft target.
cd /home/sweilam/Research/KaleidoNet || exit 1
mkdir -p logs results
LOG=logs/b1_matrix_driver.log

waited=0
while [ ! -f logs/b1_ds_DONE.flag ]; do
  sleep 120; waited=$((waited+120))
  if [ $waited -gt 43200 ]; then echo "TIMEOUT waiting for calibration $(date +%s)" >> $LOG; exit 1; fi
done
echo "calibration complete, deriving targets $(date +%s)" >> $LOG

if ! python3 b1_pick_targets.py > logs/b1_targets.log 2>&1; then
  echo "ABORT: targets not bracketed, nothing launched $(date +%s)" >> $LOG
  echo "B1_MATRIX_ABORTED $(date +%s)" > logs/b1_matrix_DONE.flag
  exit 1
fi

get() { python3 -c "import json;print(json.load(open('results/b1_targets.json'))['$1'])"; }

export KN_MIN_WIDTH_FRAC=0.10

lane() { # gpu dataset
  local gpu=$1 ds=$2
  local tgt; tgt=$(get "$ds")
  echo "STARTING $ds target=$tgt $(date +%s)" >> $LOG
  # matched Lagrangian arm: calibrated soft target
  CUDA_VISIBLE_DEVICES=$gpu KN_TARGET_FLOPS_RATIO="$tgt" \
    python3 experiments/run_convergence.py --method b1_lagrangian --dataset "$ds" \
      --seeds 1 2 3 4 5 --steps 50000 --skip-existing > "logs/b1_matrix_lag_$ds.log" 2>&1
  # schedule arm under the identical floor; its own 0.50 budget defines the reference
  CUDA_VISIBLE_DEVICES=$gpu \
    python3 experiments/run_convergence.py --method b1_cubic --dataset "$ds" \
      --seeds 1 2 3 4 5 --steps 50000 --skip-existing > "logs/b1_matrix_cub_$ds.log" 2>&1
  echo "LANE_DONE $ds $(date +%s)" >> $LOG
}

lane 0 cifar10 &
lane 1 cifar100 &
lane 2 tiny_imagenet &
wait
echo "B1_MATRIX_ALL_DONE $(date +%s)" > logs/b1_matrix_DONE.flag
