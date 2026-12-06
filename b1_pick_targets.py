"""Interpolate the per-dataset soft target from the 50k calibration points.

REFUSES to emit a target for any dataset whose measured points do not BRACKET
its goal. Extrapolating is what made the 10k estimate 16% wrong; a matrix
launched on an extrapolated target would reproduce exactly the unmatched-
executed-FLOPs defect (R2 #5) that B1 exists to remove.
"""
import glob, json, os, sys

RES = "/home/sweilam/Research/KaleidoNet/results"
GOAL = {"cifar10": 130.1, "cifar100": 132.4, "tiny_imagenet": 134.9}

pts = {d: [] for d in GOAL}
for f in sorted(glob.glob(os.path.join(RES, "b1_confirm*.json")) +
                glob.glob(os.path.join(RES, "b1_ds_*.json"))):
    try:
        j = json.load(open(f))
    except Exception:
        continue
    # b1_confirm* are CIFAR-100; b1_ds_* record their own dataset
    ds = j.get("dataset") or ("cifar10" if "c10" in os.path.basename(f)
                              else "tiny_imagenet" if "tin" in os.path.basename(f)
                              else "cifar100")
    for r in j.get("rows", []):
        pts[ds].append((r["target"], r["executed_M"]))

out, problems = {}, []
for d in GOAL:
    p = sorted(set(pts[d]))
    goal = GOAL[d]
    print("%-14s goal %.1fM   points: %s" % (d, goal, [(round(t,3), round(e,1)) for t, e in p]))
    below = [(t, e) for t, e in p if e <= goal]
    above = [(t, e) for t, e in p if e > goal]
    if not below or not above:
        problems.append("%s: points do not bracket %.1fM (below=%d above=%d)"
                        % (d, goal, len(below), len(above)))
        continue
    t0, e0 = max(below, key=lambda x: x[1])
    t1, e1 = min(above, key=lambda x: x[1])
    t = t0 + (goal - e0) * (t1 - t0) / (e1 - e0)
    out[d] = round(t, 4)
    print("   bracket %.3f (%.1fM) .. %.3f (%.1fM) -> target %.4f" % (t0, e0, t1, e1, t))

if problems:
    print("\nREFUSING to emit targets:")
    for x in problems:
        print("   -", x)
    sys.exit(1)

json.dump(out, open(os.path.join(RES, "b1_targets.json"), "w"), indent=2)
print("\nTARGETS " + " ".join("%s=%.4f" % (d, out[d]) for d in sorted(out)))
