"""Build tables and figures in results/ from saved predictions. No GPU needed."""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import data as D

MODES = ["normal", "shuffle", "reverse", "static"]
LABELS = {"clip_zeroshot": "CLIP zero-shot", "clip_linear": "CLIP linear probe",
          "k400_full_5x3": "VideoMAE K400, full fine-tune", "k400_linear_5x3": "VideoMAE K400, head only",
          "ucf_full_5x3": "VideoMAE UCF-pretrained, fine-tune", "scratch_5x3": "ViT-B from scratch",
          "author_5x3": "VideoMAE, authors' checkpoint"}
COLORS = dict(zip(LABELS, ["#999999", "#555555", "#0072B2", "#56B4E9", "#009E73", "#D55E00", "#CC79A7"]))


def load(out):
    runs = {}
    for tag in LABELS:
        for m in MODES:
            f = f"{out}/preds/{tag}_{m}.npz"
            if os.path.exists(f):
                z = np.load(f)
                runs[tag, m] = (z["probs"].argmax(1) == z["labels"], z["labels"], list(z["names"]), z["videos"],
                                z["probs"].argmax(1))
    return runs


def group_hits(run, group):
    hit, labels, names = run[:3]
    if group == "all":
        return hit, np.arange(len(hit))
    ids = [names.index(c) for c in group if c in names]
    sel = np.isin(labels, ids)
    return hit[sel], np.flatnonzero(sel)


def ci(hit, videos, n=2000):
    """95% bootstrap CI. Resamples source-video groups: clips from one source are not independent."""
    src = np.array([os.path.basename(v).rsplit("_c", 1)[0] for v in videos])
    _, inv = np.unique(src, return_inverse=True)
    num, den = np.bincount(inv, hit), np.bincount(inv)
    pick = np.random.default_rng(0).integers(0, len(num), (n, len(num)))
    acc = num[pick].sum(1) / den[pick].sum(1)
    return 100 * np.percentile(acc, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = ap.parse_args().out
    runs = load(out)
    os.makedirs(f"{out}/figures", exist_ok=True)
    tags = [t for t in LABELS if (t, "normal") in runs]
    groups = {"all": "all", "appearance": D.APPEARANCE_CLASSES, "motion": D.MOTION_CLASSES}

    lines = ["| Model | Frames | All | Appearance-heavy | Motion-heavy |", "|---|---|---|---|---|"]
    table = {}
    for t in tags:
        for m in MODES:
            if (t, m) not in runs:
                continue
            cells = []
            for g, cls in groups.items():
                h, idx = group_hits(runs[t, m], cls)
                if len(h) == 0:
                    cells.append("n/a")
                    continue
                lo, hi = ci(h, runs[t, m][3][idx])
                table[t, m, g] = (100 * h.mean(), lo, hi)
                cells.append(f"{100 * h.mean():.1f} [{lo:.1f}, {hi:.1f}]")
            lines.append(f"| {LABELS[t]} | {m} | " + " | ".join(cells) + " |")
    with open(f"{out}/ablation_table.md", "w") as f:
        f.write("Top-1 (%) with 95% bootstrap CI over source-video groups.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))

    sub = [t for t in tags if (t, "normal", "motion") in table and (t, "normal", "appearance") in table]
    if sub:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        w = 0.8 / len(sub)
        for i, t in enumerate(sub):
            for j, g in enumerate(("appearance", "motion")):
                v, lo, hi = table[t, "normal", g]
                ax.bar(j + (i - (len(sub) - 1) / 2) * w, v, w * 0.92, color=COLORS[t], label=LABELS[t] if j == 0 else None,
                       yerr=[[max(0, v - lo)], [max(0, hi - v)]], capsize=2, error_kw={"lw": 0.8})
        ax.set_xticks([0, 1], ["Appearance-heavy (10 classes)", "Motion-heavy (10 classes)"])
        ax.set_ylabel("Top-1 accuracy (%)")
        ax.set_ylim(0, 105)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.savefig(f"{out}/figures/motion_vs_appearance.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    per = [t for t in sub if all((t, m, "motion") in table for m in MODES)]
    if per:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
        for ax, g in zip(axes, ("appearance", "motion")):
            for t in per:
                ax.plot(MODES, [table[t, m, g][0] for m in MODES], "o-", color=COLORS[t], label=LABELS[t], ms=4)
            ax.set_title(f"{g.capitalize()}-heavy", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Top-1 accuracy (%)")
        axes[1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
        fig.savefig(f"{out}/figures/temporal_perturbation.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    logs = {t: f"{out}/train/{t}.json" for t in ("k400_full", "k400_linear", "ucf_full", "scratch")}
    logs = {t: json.load(open(f)) for t, f in logs.items() if os.path.exists(f)}
    if logs:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for t, log in logs.items():
            c, lab = COLORS.get(t + "_5x3", "k"), LABELS.get(t + "_5x3", t)
            axes[0].plot([e["epoch"] + 1 for e in log["epochs"]], [e["loss"] for e in log["epochs"]], color=c, label=lab)
            ev = [(e["epoch"] + 1, e["test_1view"]["top1"]) for e in log["epochs"] if "test_1view" in e]
            axes[1].plot(*zip(*ev), "o-", color=c, ms=3, label=lab)
        axes[0].set(xlabel="epoch", ylabel="training loss")
        axes[1].set(xlabel="epoch", ylabel="top-1, 1 view (%)")
        axes[1].legend(fontsize=7, frameon=False)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(f"{out}/figures/training_curves.png", dpi=200)
        plt.close(fig)

    prof = sorted(glob.glob(f"{out}/profile/cost_*_cap16.json"))
    if prof:
        r = json.load(open(prof[0]))
        fig, axes = plt.subplots(1, 2, figsize=(8, 3))
        for ratio, c in ((0.75, "#D55E00"), (0.9, "#0072B2")):
            ok = [x for x in r["pretrain"] if x["mask"] == ratio and x["ok"]]
            axes[0].plot([x["batch"] for x in ok], [x["peak_gb"] for x in ok], "o-", color=c, label=f"mask {ratio:.0%}")
            bad = [x for x in r["pretrain"] if x["mask"] == ratio and not x["ok"]]
            if bad:
                axes[0].plot(bad[0]["batch"], r["cap_gb"], "x", color=c, ms=9, mew=2)
        axes[0].set(xlabel="pretraining batch size", ylabel="peak VRAM (GB)", title="Pretraining (x = OOM)")
        for impl, c in (("naive", "#D55E00"), ("sdpa", "#0072B2")):
            ok = [x for x in r["frames"] if x["attn"] == impl and x["ok"]]
            axes[1].plot([x["frames"] for x in ok], [x["peak_gb"] for x in ok], "o-", color=c, label=f"{impl} attention")
            bad = [x for x in r["frames"] if x["attn"] == impl and not x["ok"]]
            if bad:
                axes[1].plot(bad[0]["frames"], r["cap_gb"], "x", color=c, ms=9, mew=2)
        axes[1].set_xscale("log", base=2)
        axes[1].set(xlabel="frames per clip", ylabel="peak VRAM (GB)", title="Fine-tuning, batch 2 (x = OOM)")
        for ax in axes:
            ax.axhline(r["cap_gb"], color="grey", ls="--", lw=0.8)
            ax.legend(fontsize=7, frameon=False)
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(f"{out}/figures/memory.png", dpi=200)
        plt.close(fig)

    # most frequent confusions inside the motion families, for the failure analysis
    with open(f"{out}/confusions.md", "w") as f:
        for t in tags:
            hit, labels, names, _, pred = runs[t, "normal"]
            ids = [names.index(c) for c in D.MOTION_CLASSES if c in names]
            pairs = {}
            for y, p in zip(labels, pred):
                if y in ids and y != p:
                    pairs[names[y], names[p]] = pairs.get((names[y], names[p]), 0) + 1
            f.write(f"## {LABELS[t]}\n\n| True | Predicted | Clips |\n|---|---|---|\n")
            for (y, p), n in sorted(pairs.items(), key=lambda kv: -kv[1])[:8]:
                f.write(f"| {y} | {p} | {n} |\n")
            f.write("\n")


if __name__ == "__main__":
    main()
