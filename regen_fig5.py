"""Regenerate Fig. 5 (fig2_pruning_evolution.pdf) at five seeds.

The original generator is absent from the repo (plot_results.py's function of
that name draws a single-panel 0-5,000-step analytic plot with no accuracy and
no seeds, which is not the shipped figure), so this is a rebuild.

Panel (a): measured elastic-neuron active fraction under the cubic schedule,
           mean across layers then across seeds, from *_mask_dist.csv.
           Analytic linear schedule overlaid for reference.
Panel (b): validation accuracy vs step. KaleidoNet at n=5; the linear arm has
           only seeds 4-5 on CIFAR-100 and is labelled accordingly.

SEED-REGIME MIX (stated in the caption): kaleidonet CIFAR-100 seeds 1-3 come
from determinism-pinned re-runs (20 Aug), seeds 4-5 from the original unpinned
runs (2 Aug). The JSON results were restored to the originals; only these
per-step curve logs carry the pinned provenance.
"""
import csv, os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "/home/sweilam/Research/KaleidoNet"
CUR = os.path.join(ROOT, "results", "convergence", "curves")
OUT = os.path.join(ROOT, "figures_n5")
os.makedirs(OUT, exist_ok=True)
SEEDS = (1, 2, 3, 4, 5)
T0, T1, SF, TMAX = 5000, 40000, 0.70, 50000


def read_curve(m, d, s):
    p = os.path.join(CUR, "%s_%s_seed%d.csv" % (m, d, s))
    if not os.path.exists(p):
        return None
    step, acc = [], []
    with open(p) as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                step.append(int(row["step"])); acc.append(float(row["val_accuracy"]) * 100.0)
            except (ValueError, KeyError, TypeError):
                continue
    return np.array(step), np.array(acc)


def read_frac(m, d, s):
    """Mean frac_active across layers, per step."""
    p = os.path.join(CUR, "%s_%s_seed%d_mask_dist.csv" % (m, d, s))
    if not os.path.exists(p):
        return None
    per = {}
    with open(p) as f:
        f.readline()
        for line in f:
            q = line.rstrip("\n").split(",")
            if len(q) != 9:
                continue
            try:
                st = int(q[0]); fr = float(q[7])
            except ValueError:
                continue
            if st > TMAX:
                continue
            per.setdefault(st, []).append(fr)
    steps = sorted(per)
    return np.array(steps), np.array([np.mean(per[s]) * 100.0 for s in steps])


def stack(series):
    """Align on the common step grid, return steps, mean, sd, n."""
    series = [s for s in series if s is not None]
    if not series:
        return None
    common = set(series[0][0])
    for st, _ in series[1:]:
        common &= set(st)
    grid = np.array(sorted(common))
    vals = []
    for st, v in series:
        idx = {a: b for a, b in zip(st, v)}
        vals.append([idx[g] for g in grid])
    vals = np.array(vals)
    return grid, vals.mean(axis=0), (vals.std(axis=0, ddof=1) if len(vals) > 1 else np.zeros(len(grid))), len(vals)

fig, axes = plt.subplots(2, 1, figsize=(6.5, 7.2))

# ---- (a) active fraction ----
ax = axes[0]
fa = stack([read_frac("kaleidonet", "cifar100", s) for s in SEEDS])
grid, mu, sd, n = fa
ax.plot(grid, mu, color="#4CAF50", lw=2, label="Cubic schedule, measured (n=%d)" % n)
ax.fill_between(grid, mu - sd, mu + sd, color="#4CAF50", alpha=0.20, lw=0)
t = np.clip((grid - T0) / float(T1 - T0), 0, 1)
ax.plot(grid, 100 * (1 - SF * t), color="#F44336", ls="--", lw=1.6, label="Linear schedule (analytic)")
ax.axvline(T0, color="gray", ls=":", lw=1); ax.axvline(T1, color="gray", ls=":", lw=1)
ax.annotate("pruning start", (T0, 34), fontsize=7, color="gray", rotation=90, va="bottom", ha="right")
ax.annotate("pruning end", (T1, 34), fontsize=7, color="gray", rotation=90, va="bottom", ha="right")
ax.set_xlabel("training step"); ax.set_ylabel("active neurons (%)")
ax.set_title("(a) Sparsity schedule", fontsize=11)
ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_xlim(0, TMAX)

# ---- (b) validation accuracy ----
ax = axes[1]
kc = stack([read_curve("kaleidonet", "cifar100", s) for s in SEEDS])
grid, mu, sd, n = kc
ax.plot(grid, mu, color="#4CAF50", lw=2, label="Cubic schedule (control), n=%d" % n)
ax.fill_between(grid, mu - sd, mu + sd, color="#4CAF50", alpha=0.20, lw=0)
lc = stack([read_curve("linear", "cifar100", s) for s in SEEDS])
if lc:
    g2, m2, s2, n2 = lc
    ax.plot(g2, m2, color="#F44336", ls="--", lw=1.6, label="Linear schedule, n=%d" % n2)
    ax.fill_between(g2, m2 - s2, m2 + s2, color="#F44336", alpha=0.15, lw=0)
ax.axvline(T0, color="gray", ls=":", lw=1); ax.axvline(T1, color="gray", ls=":", lw=1)
ax.set_xlabel("training step"); ax.set_ylabel("validation accuracy (%)")
ax.set_title("(b) Convergence on CIFAR-100", fontsize=11)
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3); ax.set_xlim(0, TMAX)

fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "fig2_pruning_evolution." + ext), bbox_inches="tight", dpi=150)
plt.close(fig)

print("panel (a) active fraction: n=%d, final %.2f%% (target %.0f%%)" % (fa[3], fa[1][-1], 100 * (1 - SF)))
print("panel (b) accuracy: kaleidonet n=%d final %.2f +- %.2f" % (kc[3], kc[1][-1], kc[2][-1]))
if lc:
    print("           linear     n=%d final %.2f +- %.2f" % (lc[3], lc[1][-1], lc[2][-1]))
