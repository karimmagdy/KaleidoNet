"""Regenerate Fig 3 (collapse) and Fig 4 (pareto) at five seeds.

Fig 3 adapts experiments/analysis/plot_mechanism.py:fig_collapse() from
seeds (1,2,3) to (1..5). Fig 4 is a NEW generator: the shipped
fig1_pareto.pdf has three panels and a Lagrangian series, which the repo's
plot_results.py:fig1_pareto() does not produce (it makes four panels with no
Lagrangian), so the original script is absent and this rebuilds it from
results/convergence at n=5.
"""
import csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "/home/sweilam/Research/KaleidoNet"
CONV = os.path.join(ROOT, "results", "convergence")
OUT  = os.path.join(ROOT, "figures_n5")
os.makedirs(OUT, exist_ok=True)
SEEDS = (1, 2, 3, 4, 5)


def load_mask_dist(path):
    per_layer = {}
    with open(path) as f:
        f.readline()
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) != 9:
                continue
            try:
                step, layer = int(parts[0]), int(parts[1]); frac = float(parts[7])
            except ValueError:
                continue
            if step > 50000:
                continue
            per_layer.setdefault(layer, []).append((step, frac))
    return per_layer


def fig_collapse():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#9467bd", 5: "#8c564b"}
    used = []
    for seed in SEEDS:
        p = os.path.join(CONV, "curves", "lagrangian_cifar100_seed%d_mask_dist.csv" % seed)
        if not os.path.exists(p):
            print("  MISSING", p); continue
        used.append(seed)
        for layer, pts in load_mask_dist(p).items():
            pts.sort()
            ax.plot([q[0] for q in pts], [q[1] * 100 for q in pts],
                    color=colors[seed], alpha=0.22, lw=0.6)
        ax.plot([], [], color=colors[seed], lw=1.5, label="seed %d" % seed)
    ax.set_xlabel("training step")
    ax.set_ylabel("per-layer soft active fraction (%)")
    ax.axhline(50, color="gray", ls=":", lw=1)
    ax.set_title("(a) per-layer trajectories disperse\n(some layers die at 0%)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # (b) final per-layer logit mean +/- std, averaged over the seeds present
    ax = axes[1]
    stacked_m, stacked_s = [], []
    for seed in used:
        f = os.path.join(CONV, "lagrangian_cifar100_seed%d.json" % seed)
        ms = json.load(open(f)).get("mask_logit_summary")
        if not ms:
            print("  no mask_logit_summary in", f); continue
        stacked_m.append([m["mean"] for m in ms])
        stacked_s.append([m["std"] for m in ms])
    n = min(len(r) for r in stacked_m)
    means = np.array([r[:n] for r in stacked_m]).mean(axis=0)
    stds  = np.array([r[:n] for r in stacked_s]).mean(axis=0)
    ax.errorbar(np.arange(n), means, yerr=stds, fmt="o", ms=3, lw=1, capsize=2,
                color="#d62728", ecolor="#d62728", alpha=0.85)
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("elastic layer index")
    ax.set_ylabel("final mask logits (mean $\\pm$ std)")
    ax.set_title("(b) final state: wide within-layer spread,\nnot uniform suppression")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "fig_collapse_50k." + ext), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("fig_collapse_50k: seeds used =", used, "| panel (b) averaged over", len(stacked_m), "seeds")


METHODS = [
    ("dense",      "Dense",      "#2196F3", "o"),
    ("kaleidonet", "Cubic (control)", "#4CAF50", "s"),
    ("linear",     "Linear",     "#F44336", "v"),
    ("random",     "Random",     "#9C27B0", "D"),
    ("magnitude",  "Magnitude",  "#FF9800", "^"),
    ("lagrangian", "Lagrangian", "#795548", "X"),
]
DSETS = [("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("tiny_imagenet", "Tiny-ImageNet")]


# Active-path FLOPs of the UNPRUNED model, per dataset. Source:
# init_active_flops, which exists only in the steps=5000 top-level files
# (cifar10 237.3M, cifar100 239.5M, tiny 242.0M). It is an initialisation-time
# architectural constant, so it does not depend on training length.
#
# We do NOT use the dense arm's own active_flops from results/convergence
# (680-685M): that is a different meter (it counts every expert, not the
# top-1 active path), so it is 2.85x larger and not comparable with the
# pruned arms' active_flops. Table 1 of the paper uses the active-path meter
# (239.5 -> 132.4 = 1.81x), and this figure follows it.
DENSE_ACTIVE_PATH_M = {"cifar10": 237.3, "cifar100": 239.5, "tiny_imagenet": 242.0}


def fig_pareto():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    report = []
    for ax, (ds, label) in zip(axes, DSETS):
        for key, name, color, marker in METHODS:
            accs, flops = [], []
            for s in SEEDS:
                p = os.path.join(CONV, "%s_%s_seed%d.json" % (key, ds, s))
                if not os.path.exists(p):
                    continue
                d = json.load(open(p))
                a = d.get("val_accuracy")
                f = d.get("active_flops")
                if a is None or f is None:
                    continue
                accs.append(a * 100 if a < 1.5 else a)
                flops.append(DENSE_ACTIVE_PATH_M[ds] if key == "dense" else f / 1e6)
            if not accs:
                continue
            ax.errorbar(np.mean(flops), np.mean(accs),
                        yerr=(np.std(accs, ddof=1) if len(accs) > 1 else 0),
                        xerr=(np.std(flops, ddof=1) if len(flops) > 1 else 0),
                        fmt=marker, color=color, ms=8, capsize=3, lw=1,
                        markeredgecolor="white", markeredgewidth=0.5, zorder=5)
            report.append((ds, name, len(accs), np.mean(accs), np.mean(flops)))
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Active FLOPs (M)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Val Accuracy (%)")
    handles = [plt.Line2D([0], [0], marker=m, color="w", markerfacecolor=c,
                          markersize=8, label=n) for _, n, c, m in METHODS]
    fig.legend(handles=handles, loc="lower center", ncol=len(METHODS),
               bbox_to_anchor=(0.5, -0.04), fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "fig1_pareto." + ext), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print("fig1_pareto: n per (dataset, method):")
    for ds, name, n, a, f in report:
        print("   %-14s %-11s n=%d  acc=%.2f  flops=%.1fM" % (ds, name, n, a, f))


if __name__ == "__main__":
    fig_collapse()
    fig_pareto()
