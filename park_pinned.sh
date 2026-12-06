#!/bin/bash
# KM decision 20 Aug: do NOT run the full pinned sweep; tables stay on the
# original run set. So the determinism-pinned cubic_only / masking_only
# re-runs must NOT remain in results/convergence, or they silently become the
# source for Table 3.
#
# Waits for the cubic sweep to finish, then parks the pinned results in
# _pinned_determinism/ and restores the original unpinned files. Nothing is
# deleted; both sets stay on disk. Guarded: if the pinned set is incomplete it
# leaves everything untouched and says so.
cd /home/sweilam/Research/KaleidoNet || exit 1
CONV=results/convergence
PIN=$CONV/_pinned_determinism
ARCH=$CONV/_pre_cudnn_pin
LOG=logs/park_pinned.log
mkdir -p "$PIN"

waited=0
while [ ! -f logs/cubicpin_DONE.flag ]; do
  sleep 120
  waited=$((waited+120))
  if [ $waited -gt 108000 ]; then
    echo "TIMEOUT waiting for cubicpin_DONE.flag $(date +%s)" >> $LOG
    exit 1
  fi
done

# Verify the pinned set is complete before touching anything: 2 arms x 3
# datasets x 5 seeds = 30 files, all currently in results/convergence.
missing=0
for m in cubic_only masking_only; do
  for d in cifar10 cifar100 tiny_imagenet; do
    for s in 1 2 3 4 5; do
      [ -f "$CONV/${m}_${d}_seed${s}.json" ] || missing=$((missing+1))
    done
  done
done
if [ $missing -ne 0 ]; then
  echo "INCOMPLETE: $missing pinned files missing - nothing moved $(date +%s)" >> $LOG
  exit 1
fi

# Verify the originals are all present in the archive before displacing.
missing_arch=0
for m in cubic_only masking_only; do
  for d in cifar10 cifar100 tiny_imagenet; do
    for s in 1 2 3 4 5; do
      [ -f "$ARCH/${m}_${d}_seed${s}.json" ] || missing_arch=$((missing_arch+1))
    done
  done
done
if [ $missing_arch -ne 0 ]; then
  echo "ABORT: $missing_arch originals missing from archive - nothing moved $(date +%s)" >> $LOG
  exit 1
fi

for m in cubic_only masking_only; do
  for d in cifar10 cifar100 tiny_imagenet; do
    for s in 1 2 3 4 5; do
      mv "$CONV/${m}_${d}_seed${s}.json" "$PIN/"
      mv "$ARCH/${m}_${d}_seed${s}.json" "$CONV/"
    done
  done
done
echo "PARKED 30 pinned files in _pinned_determinism/, restored 30 originals $(date +%s)" >> $LOG
echo "PARK_DONE $(date +%s)" > logs/park_DONE.flag
