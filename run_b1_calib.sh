#!/bin/bash
# B1 calibration WITH the 10% per-layer min-width floor (KM approved 21 Aug).
# Split across the three idle cards: ~0.6 h instead of ~1.6 h sequential.
#
# Sweeps target_flops_ratio, NOT lambda. The dual ascent already drives lambda
# until the SOFT proxy meets the target (B2 measured it at 50.02%); the gap is
# that executed != soft. Lowering the target is the knob that moves executed.
cd /home/sweilam/Research/KaleidoNet || exit 1
mkdir -p logs results
export KN_MIN_WIDTH_FRAC=0.10

lane() { # gpu targets tag
  CUDA_VISIBLE_DEVICES=$1 \
  CALIB_TARGETS="$2" \
  CALIB_STEPS=10000 \
  CALIB_OUT="results/b1_calib_$3.json" \
    python3 b1_calib.py > "logs/b1_calib_$3.log" 2>&1
  echo "LANE_DONE $3 $(date +%s)" >> logs/b1_calib_driver.log
}

lane 0 "0.25,0.30" a &
lane 1 "0.35,0.40" b &
lane 2 "0.45"      c &
wait
echo "B1_CALIB_ALL_DONE $(date +%s)" > logs/b1_calib_DONE.flag
