"""Does gradient_masking_enabled actually reach the code path, per dataset?

Counts, at the exact moment clip_grad_norm_ runs (i.e. AFTER the masking
block), how many mask-logit entries are 'pruned' (<= -50) and how many of
those still carry a non-zero gradient. If masking is live, that second
number must be 0 when the flag is on and > 0 when it is off.
"""
import sys, os, json
import torch, torch.nn as nn

ROOT = "/home/sweilam/Research/KaleidoNet"
sys.path.insert(0, ROOT)
from experiments.run_convergence import get_loaders, build_model, calibrate_flops_budget, _make_config
from kaleidonet.training.trainer import KaleidoNetTrainer, set_seed
from kaleidonet.core.elastic import ElasticLinear

dataset = sys.argv[1]
steps   = int(sys.argv[2])
masking = sys.argv[3] == "on"

set_seed(1)
(tr, va), nc, img, patch = get_loaders(dataset)
model = build_model(nc, img, patch, elastic=True)
dense_flops, init_active = calibrate_flops_budget(model, img, patch)
cfg = _make_config(steps, 1, flops_budget=int(init_active * 0.50),
                   gradient_masking_enabled=masking, dual_rate_enabled=False)
trainer = KaleidoNetTrainer(model=model, config=cfg, train_loader=tr, val_loader=va)

stats = []
_orig_clip = nn.utils.clip_grad_norm_

def spy(params, max_norm, *a, **k):
    n_pruned = n_pruned_grad_nz = 0
    for m in trainer.model.modules():
        for attr in ("mask_logits", "head_mask_logits"):
            p = getattr(m, attr, None)
            if p is None or p.grad is None:
                continue
            sel = p.data <= -50
            n_pruned += int(sel.sum())
            n_pruned_grad_nz += int((p.grad[sel] != 0).sum())
    total = _orig_clip(params, max_norm, *a, **k)
    stats.append((trainer.global_step, n_pruned, n_pruned_grad_nz, float(total)))
    return total

nn.utils.clip_grad_norm_ = spy
dev = trainer.device
def batches():
    while True:
        for b in tr:
            yield {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in b.items()}
gen = batches()
for _ in range(steps):
    trainer.train_step(next(gen))
nn.utils.clip_grad_norm_ = _orig_clip

active = [s for s in stats if s[1] > 0]
print(json.dumps({
    "dataset": dataset, "masking": masking, "steps": steps,
    "grad_clip": cfg.grad_clip,
    "sparsity_start_step": cfg.sparsity_start_step,
    "steps_with_pruned_logits": len(active),
    "max_pruned_logits": max((s[1] for s in stats), default=0),
    # the decisive number:
    "pruned_logits_still_carrying_grad_at_clip": max((s[2] for s in stats), default=0),
    "clip_active_frac": round(sum(s[3] > cfg.grad_clip for s in stats) / max(len(stats), 1), 4),
    "median_total_norm": round(sorted(s[3] for s in stats)[len(stats)//2], 5) if stats else None,
    "first_active": active[0] if active else None,
    "last": stats[-1] if stats else None,
}))
