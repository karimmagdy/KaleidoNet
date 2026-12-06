"""B1 calibration (WITH the 10% min-width floor): find the target_flops_ratio
whose EXECUTED FLOPs land at
the schedule arm's 132.4M on CIFAR-100.

Why target_ratio and not lambda: the dual ascent already drives lambda until
the SOFT proxy meets the target -- it sits at 50.02% when asked for 50%. The
gap is that executed != soft (executed lands ~70%). Tuning lambda therefore
cannot move executed FLOPs; lowering the target can.

Coarse locator at 10k steps. The chosen value MUST be confirmed with a full
50k run before committing the 30-run matrix: executed FLOPs drift throughout
training in this arm, so a 10k reading is not guaranteed to predict 50k.
"""
import json, os, sys, time
sys.path.insert(0, "/home/sweilam/Research/KaleidoNet")
import torch
from experiments.run_convergence import (get_loaders, build_model,
                                         calibrate_flops_budget, measure_final_flops)
from experiments.baselines.lagrangian_pruning import LagrangianPruningTrainer
from kaleidonet.training.trainer import set_seed

DS = os.environ.get("CALIB_DS", "cifar100")
STEPS = int(os.environ.get("CALIB_STEPS", "10000"))
TARGETS = [float(x) for x in os.environ.get("CALIB_TARGETS", "0.25,0.30,0.35,0.40,0.45").split(",")]
GOAL_M = {"cifar10": 130.1, "cifar100": 132.4, "tiny_imagenet": 134.9}[DS]
OUT = os.environ.get("CALIB_OUT", "/home/sweilam/Research/KaleidoNet/results/b1_calib.json")

(tr, va), nc, img, patch = get_loaders(DS)
rows = []
for target in TARGETS:
    set_seed(1)
    model = build_model(nc, img, patch, elastic=True)
    dense_flops, init_active = calibrate_flops_budget(model, img, patch)
    t = LagrangianPruningTrainer(
        model=model, train_loader=tr, val_loader=va,
        target_flops_ratio=target, lr=3e-4, lambda_init=0.01, lambda_lr=0.01,
        max_steps=STEPS, warmup_steps=int(STEPS * 0.05), seed=1,
        log_interval=10**9, eval_interval=10**9,
        gated=True, anneal_tau=True,          # B1: tau matched to the schedule arm
    )
    it = iter(tr); t0 = time.time()
    for step in range(STEPS):
        try: batch = next(it)
        except StopIteration: it = iter(tr); batch = next(it)
        m = t.train_step(batch)
    executed = measure_final_flops(model, img)
    row = dict(target=target, executed_M=executed / 1e6,
               pct_of_active_path=100.0 * executed / init_active,
               soft_frac=m["flops_fraction"], lam=m["lambda"],
               minutes=(time.time() - t0) / 60.0)
    rows.append(row)
    print("target=%.2f -> executed %.1fM (%.1f%% of active path)  soft=%.4f  lambda=%.4f  [%.1f min]"
          % (target, row["executed_M"], row["pct_of_active_path"],
             row["soft_frac"], row["lam"], row["minutes"]), flush=True)

best = min(rows, key=lambda r: abs(r["executed_M"] - GOAL_M))
print("\nclosest to %.1fM: target=%.2f -> %.1fM (%.1f%% off)"
      % (GOAL_M, best["target"], best["executed_M"],
         100.0 * abs(best["executed_M"] - GOAL_M) / GOAL_M))
json.dump({"steps": STEPS, "goal_M": GOAL_M, "rows": rows, "best": best},
          open(OUT, "w"), indent=2)
print("saved", OUT)
