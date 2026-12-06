#!/bin/bash
# Fig. 5 support: kaleidonet CIFAR-100 seeds 1-3 at 50k, determinism pinned.
# Needed for the per-step curve + mask_dist logs, which were never retained
# for these seeds.
#
# Correct queue predicate. The first attempt waited on "no cubic_only process
# running", which is TRUE BEFORE that sweep starts as well as after, so the
# runs fired immediately and competed with masking_only. We now wait for the
# cubic driver to record completion of the lane on this card.
# Note the trailing space in the grep: "cifar10" is a prefix of "cifar100".
cd /home/sweilam/Research/KaleidoNet || exit 1
mkdir -p logs
CONV=results/convergence
DRIVERLOG=logs/cubicpin_driver.log

wait_cubic_lane() { # $1 = dataset of the cubic_only lane on this card
  local waited=0
  while true; do
    if [ -f logs/cubicpin_DONE.flag ]; then return 0; fi
    if [ -f "$DRIVERLOG" ] && grep -q "LANE_DONE $1 " "$DRIVERLOG"; then return 0; fi
    sleep 60
    waited=$((waited+60))
    if [ $waited -gt 108000 ]; then   # 30 h backstop; never park forever
      echo "TIMEOUT waiting for cubic lane $1 $(date +%s)" >> logs/fig5_driver.log
      return 1
    fi
  done
}

run() { # $1 = gpu, $2 = dataset to wait on, rest = seeds
  local gpu=$1 waitds=$2; shift 2
  wait_cubic_lane "$waitds" || return 1
  echo "STARTING gpu$gpu seeds $* $(date +%s)" >> logs/fig5_driver.log
  CUDA_VISIBLE_DEVICES=$gpu python3 experiments/run_convergence.py \
    --method kaleidonet --dataset cifar100 --seeds $* \
    --steps 50000 --skip-existing > logs/fig5_gpu$gpu.log 2>&1
  echo "LANE_DONE gpu$gpu $(date +%s)" >> logs/fig5_driver.log
}

run 0 cifar10  1 3 &
run 1 cifar100 2 &
wait

# Conservative default: leave the published tables untouched. The new pinned
# runs exist for the FIGURE (their curve logs); the table cell keeps its
# original five-seed unpinned set. Both sets are preserved, nothing deleted.
ok=1
for s in 1 2 3; do [ -f $CONV/kaleidonet_cifar100_seed${s}.json ] || ok=0; done
if [ $ok -eq 1 ]; then
  for s in 1 2 3; do
    mv $CONV/kaleidonet_cifar100_seed${s}.json $CONV/_fig5_pinned/
    mv $CONV/_pre_cudnn_pin/kaleidonet_cifar100_seed${s}.json $CONV/
  done
  echo "RESTORED originals; pinned JSONs parked in _fig5_pinned/ $(date +%s)" >> logs/fig5_driver.log
else
  echo "INCOMPLETE - left as-is for manual review $(date +%s)" >> logs/fig5_driver.log
fi
echo "FIG5_ALL_DONE $(date +%s)" > logs/fig5_DONE.flag
