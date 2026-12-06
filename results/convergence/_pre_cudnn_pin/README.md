# masking_only results produced BEFORE cuDNN determinism was pinned

Archived 19 Aug 2026. These are the `masking_only` 50k-step results as they
existed in the rejected SR v2.0 and through 8 Aug 2026.

Why they were set aside: `set_seed()` seeded torch/CUDA but left
`cudnn.deterministic` unset and `cudnn.benchmark` on, so cuDNN was free to
pick nondeterministic conv algorithms. Two runs with identical seed and
identical config diverged on CIFAR-10 (median grad norm 1.71451 vs 1.72634)
while Tiny-ImageNet was bit-identical. The seed-to-seed SD reported from
these files is therefore seed variance PLUS run-to-run variance.

Separately: `gradient_masking_enabled` was measured to be inert. Pruned mask
logits are stamped to -100.0, where the Gumbel-sigmoid derivative underflows
to 0 in fp32, so the masking block zeroes gradients that are already zero.
Verified: 0 pruned logits carried a non-zero gradient at clip time, with the
flag both on AND off, on both datasets.

Superseded by runs made after the pin (cudnn.deterministic=True,
cudnn.benchmark=False in kaleidonet/training/trainer.py:set_seed).

NOTE: stl10 seeds 1-3 were NOT rerun and remain in results/convergence/
unpinned. stl10 is not used in the paper tables.
