#!/bin/bash
# B1 calibration CONFIRMATION at the real 50k horizon.
# The 10k sweep is only a locator: executed FLOPs drift throughout training in
# this arm, so a 10k reading need not predict 50k. Rather than confirm the
# single interpolated point (0.44), run three points at 50k on the three idle
# cards -- same wall-clock as one run, but it yields the actual 50k curve so
# the target can be interpolated at the horizon that matters.
cd /home/sweilam/Research/KaleidoNet || exit 1
mkdir -p logs results
export KN_MIN_WIDTH_FRAC=0.10

lane() { # gpu target tag
  CUDA_VISIBLE_DEVICES=$1 \
  CALIB_TARGETS="$2" \
  CALIB_STEPS=50000 \
  CALIB_OUT="results/b1_confirm2_$3.json" \
    python3 b1_calib.py > "logs/b1_confirm2_$3.log" 2>&1
  echo "LANE_DONE $3 $(date +%s)" >> logs/b1_confirm2_driver.log
}

lane 0 "0.30" a &
lane 1 "0.33" b &
lane 2 "0.36" c &
wait
echo "B1_CONFIRM2_ALL_DONE $(date +%s)" > logs/b1_confirm2_DONE.flag
