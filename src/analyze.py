"""Build tables and figures in results/ from saved predictions and logs. No GPU needed."""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import data as D
from videomae import cosine_lr

MODES = ["normal", "shuffle", "reverse", "static"]
LABELS = {"clip_zeroshot": "CLIP zero-shot", "clip_linear": "CLIP linear probe",
          "scratch_5x3": "ViT-B from scratch", "k400_linear_5x3": "VideoMAE K400, head only",
          "ucf_full_5x3": "VideoMAE UCF, fine-tuned", "ucf_full_lr4x_5x3": "VideoMAE UCF, fine-tuned, 4x LR",
          "k400_full_5x3": "VideoMAE K400, fine-tuned", "k400_full_lr4x_5x3": "VideoMAE K400, fine-tuned, 4x LR",
          "author_5x3": "VideoMAE UCF, authors' weights"}
GROUPS = {"all": None, "appearance": D.APPEARANCE_CLASSES, "motion": D.MOTION_CLASSES}
APP, MOT = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.titlesize": 9, "axes.titlelocation": "left", "legend.frameon": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight"})


class Run:
    def __init__(self, path):
        z = np.load(path)
        self.labels, self.names, self.videos = z["labels"], list(z["names"]), z["videos"]
        self.pred = z["probs"].argmax(1)
        self.hit = (self.pred == self.labels).astype(float)
        self.source = np.array([os.path.basename(v).rsplit("_c", 1)[0] for v in self.videos])

    def mask(self, group):
        if GROUPS[group] is None:
            return np.ones(len(self.labels), bool)
        return np.isin(self.labels, [self.names.index(c) for c in GROUPS[group]])


def boot(values, source, n=5000, seed=0):
    """Bootstrap means. Resamples source videos: clips cut from one source are not independent."""
    _, inv = np.unique(source, return_inverse=True)
    num, den = np.bincount(inv, values), np.bincount(inv)
    pick = np.random.default_rng(seed).integers(0, len(num), (n, len(num)))
    return 100 * num[pick].sum(1) / den[pick].sum(1)


def est(values, source):
    lo, hi = np.percentile(boot(values, source), [2.5, 97.5])
    return 100 * values.mean(), lo, hi


def main_tables(runs, tags, out):
    acc = {}
    with open(f"{out}/ablation_table.md", "w") as f:
        f.write("Top-1 (%) with 95% bootstrap CI over source videos.\n\n"
                "| Model | Frames | All | Appearance-heavy | Motion-heavy |\n|---|---|---|---|---|\n")
        for t in tags:
            for m in MODES:
                if (t, m) not in runs:
                    continue
                r, cells = runs[t, m], []
                for g in GROUPS:
                    k = r.mask(g)
                    acc[t, m, g] = v = est(r.hit[k], r.source[k])
                    cells.append(f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]")
                f.write(f"| {LABELS[t]} | {m} | " + " | ".join(cells) + " |\n")

    diff = {}
    pairs = [((t, m), (t, "normal")) for t in tags for m in MODES[1:]]
    for a in ("k400_full_5x3", "k400_full_lr4x_5x3", "ucf_full_lr4x_5x3", "author_5x3"):
        pairs += [((a, "normal"), (b, "normal")) for b in ("clip_zeroshot", "clip_linear")]
    pairs += [(("k400_full_lr4x_5x3", "normal"), ("k400_full_5x3", "normal")),
              (("ucf_full_lr4x_5x3", "normal"), ("ucf_full_5x3", "normal"))]
    with open(f"{out}/paired_differences.md", "w") as f:
        f.write("Paired difference in top-1 (points), same test videos, 95% bootstrap CI over source videos.\n"
                "Last column: motion-heavy difference minus appearance-heavy difference.\n\n"
                "| A | B | All | Appearance-heavy | Motion-heavy | Motion - appearance |\n|---|---|---|---|---|---|\n")
        for a, b in pairs:
            if a not in runs or b not in runs:
                continue
            ra, rb, cells = runs[a], runs[b], []
            assert (ra.videos == rb.videos).all()
            d = ra.hit - rb.hit
            for g in GROUPS:
                k = ra.mask(g)
                diff[a, b, g] = v = est(d[k], ra.source[k])
                cells.append(f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]")
            km, ka = ra.mask("motion"), ra.mask("appearance")
            dd = boot(d[km], ra.source[km], seed=1) - boot(d[ka], ra.source[ka], seed=2)
            lo, hi = np.percentile(dd, [2.5, 97.5])
            cells.append(f"{100 * (d[km].mean() - d[ka].mean()):+.1f} [{lo:+.1f}, {hi:+.1f}]")
            name = lambda x: LABELS[x[0]] + ("" if x[1] == "normal" else f" ({x[1]})")
            f.write(f"| {name(a)} | {name(b)} | " + " | ".join(cells) + " |\n")
    return acc, diff


def dots(ax, rows, get, labels=True):
    """One row per model, one dot with CI per class group."""
    for i, t in enumerate(rows):
        for g, c, dy in (("appearance", APP, -0.13), ("motion", MOT, 0.13)):
            v, lo, hi = get(t, g)
            ax.plot([lo, hi], [i + dy] * 2, color=c, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(v, i + dy, "o" if g == "appearance" else "s", color=c, ms=5.5, mec="white", mew=0.8, zorder=3,
                    label=f"{g.capitalize()}-heavy (10 classes)" if i == 0 else None)
    ax.set_yticks(range(len(rows)), [LABELS[t] for t in rows] if labels else [""] * len(rows))
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)


def fig_groups(acc, tags, out):
    fig, ax = plt.subplots(figsize=(2.45, 0.27 * len(tags) + 0.7))  # prints at one IEEE column
    dots(ax, tags, lambda t, g: acc[t, "normal", g])
    ax.set(xlabel="Top-1 accuracy (%)", xlim=(0, 102))
    ax.tick_params(labelsize=7)
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, 1.0), ncol=2, fontsize=7, columnspacing=1.0, handletextpad=0.2)
    fig.savefig(f"{out}/figures/motion_vs_appearance.png")
    plt.close(fig)


def fig_perturb(diff, tags, out):
    rows = [t for t in tags if ((t, "shuffle"), (t, "normal"), "all") in diff and t != "clip_zeroshot"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.34 * len(rows) + 1.0), gridspec_kw={"wspace": 0.12})
    titles = {"shuffle": "Frames shuffled", "reverse": "Frames reversed", "static": "Middle frame repeated"}
    for ax, m in zip(axes, MODES[1:]):
        dots(ax, rows, lambda t, g: diff[(t, m), (t, "normal"), g], labels=ax is axes[0])
        ax.axvline(0, color=INK2, lw=0.8, zorder=1)
        ax.set_title(titles[m])
        ax.set_xlim((-95, 8) if m == "static" else (-38, 8))
    axes[1].set_xlabel("Change in top-1 relative to normal frame order (points), 95% CI. Note the wider scale on the right.")
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2)
    fig.savefig(f"{out}/figures/temporal_perturbation.png")
    plt.close(fig)


def fig_lr_budget(out):
    """Our UCF101-pretrained runs against the authors' log. Same initial weights."""
    with open(f"{out}/reference/author_ucf101_finetune_log.txt") as f:
        author = [json.loads(x) for x in f if '"epoch"' in x]
    steps_author = 9537 // 128
    curves = {"authors (batch 128, 100 epochs)": (
        [e["epoch"] + 1 for e in author], np.cumsum([e["train_lr"] * steps_author for e in author]),
        [e["val_acc1"] for e in author], INK2)}
    for name, label, c in (("ucf_full", "ours, paper's LR scaling", "#84b9f3"), ("ucf_full_lr4x", "ours, 4x LR", "#1757ac")):
        p = f"{out}/train/{name}.json"
        if not os.path.exists(p):
            continue
        with open(p) as f:
            log = json.load(f)
        a = log["args"]
        spe = log["n_train"] // (a["batch"] * a["accum"])
        s = a["batch"] * a["accum"] / 256
        total = a["epochs"] * spe
        cum = np.cumsum([cosine_lr(i, total, int(a["warmup"] * spe), a["lr"] * s, a["min_lr"] * s) for i in range(total)])
        ev = [(e["epoch"] + 1, e["test_1view"]["top1"]) for e in log["epochs"] if "test_1view" in e]
        curves[label] = ([e for e, _ in ev], [cum[e * spe - 1] for e, _ in ev], [v for _, v in ev], c)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for label, (ep, cum, acc, c) in curves.items():
        ours = label.startswith("ours")
        for ax, x in zip(axes, (ep, cum)):
            ax.plot(x, acc, "o-" if ours else "-", color=c, lw=2, ms=5 if ours else 0, mec="white", mew=0.8, label=label)
        print(f"[lr budget] {label}: sum of LR {cum[-1]:.3f}, last 1-view top-1 {acc[-1]:.1f}")
    axes[0].set(xlabel="epoch", ylabel="top-1, single view (%)", ylim=(0, 100))
    axes[1].set(xlabel="learning rate summed over all steps so far")
    axes[1].legend(loc="lower right")
    fig.savefig(f"{out}/figures/lr_budget.png")
    plt.close(fig)


def fig_memory(out):
    cap = sorted(glob.glob(f"{out}/profile/cost_NVIDIA_A100*_cap16.json"))
    full = sorted(glob.glob(f"{out}/profile/cost_NVIDIA_A100*_cap1000.json"))
    if not (cap and full):
        return
    with open(cap[0]) as f1, open(full[0]) as f2:
        cap, full = json.load(f1), json.load(f2)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.25})
    for ratio, c, dy in ((0.75, "#257de0", 6), (0.9, "#f47230", -12)):
        r = [x for x in full["pretrain"] if x["mask"] == ratio and x["ok"]]
        axes[0].plot([x["batch"] for x in r], [x["peak_gb"] for x in r], "o-", color=c, lw=2, ms=5, mec="white",
                     label=f"{ratio:.0%} masked")
    axes[0].set(xlabel="batch size (clips)", ylabel="peak VRAM (GB)", title="Pretraining step, 16 frames", ylim=(0, 60))
    axes[0].axvline(192, color=AXIS, lw=0.8, ls=":")
    axes[0].annotate("paper's UCF101\nbatch (192)", (192, 3), xytext=(-4, 0), textcoords="offset points", ha="right",
                     color=INK2, fontsize=7)
    for impl, c, label in (("naive", "#f47230", "explicit attention matrix (official code)"),
                           ("sdpa", "#257de0", "PyTorch SDPA (ours)")):
        r = [x for x in full["frames"] if x["attn"] == impl and x["ok"]]
        axes[1].plot([x["frames"] for x in r], [x["peak_gb"] for x in r], "o-", color=c, lw=2, ms=5, mec="white", label=label)
        bad = [x for x in full["frames"] if x["attn"] == impl and not x["ok"]]
        if bad:
            axes[1].annotate(f"{bad[0]['frames']} frames: out of memory\neven with {full['cap_gb']:.0f} GB",
                             (r[-1]["frames"], r[-1]["peak_gb"]), xytext=(8, 4), textcoords="offset points",
                             fontsize=7, color=INK2)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([8, 16, 32, 64, 128], ["8", "16", "32", "64", "128"])
    axes[1].set(xlabel="frames per clip", title="Fine-tuning step, batch of 2 clips", ylim=(0, 32))
    for ax, x in zip(axes, (8, 8)):
        ax.axhline(16, color=INK2, lw=0.8, ls="--")
        ax.annotate("16 GB", (x, 16), xytext=(0, 3), textcoords="offset points", fontsize=7, color=INK2)
        ax.legend(loc="upper left", fontsize=7)
    fig.savefig(f"{out}/figures/memory.png")
    plt.close(fig)


def confusions(runs, tags, out):
    with open(f"{out}/confusions.md", "w") as f:
        f.write("Most frequent errors on the motion-heavy classes.\n\n")
        for t in tags:
            r, pairs = runs[t, "normal"], {}
            for y, p in zip(r.labels[r.mask("motion")], r.pred[r.mask("motion")]):
                if y != p:
                    pairs[r.names[y], r.names[p]] = pairs.get((r.names[y], r.names[p]), 0) + 1
            f.write(f"## {LABELS[t]}\n\n| True | Predicted | Clips |\n|---|---|---|\n")
            for (y, p), n in sorted(pairs.items(), key=lambda kv: -kv[1])[:8]:
                f.write(f"| {y} | {p} | {n} |\n")
            f.write("\n")


def order_sensitivity(runs, out):
    """Per-class change under shuffling, for our best model and the authors' model."""
    ours, author = "k400_full_lr4x_5x3", "author_5x3"
    if any((t, m) not in runs for t in (ours, author) for m in ("normal", "shuffle")):
        return
    names, labels = runs[ours, "normal"].names, runs[ours, "normal"].labels
    drop = {t: np.array([100 * (runs[t, "shuffle"].hit - runs[t, "normal"].hit)[labels == c].mean()
                         for c in range(len(names))]) for t in (ours, author)}
    r = np.corrcoef(drop[ours], drop[author])[0, 1]
    with open(f"{out}/order_sensitivity.md", "w") as f:
        f.write(f"Change in top-1 (points) when frames are shuffled, by class. Correlation between models: {r:.2f}.\n\n"
                "| Class | Group | Ours (K400, 4x LR) | Authors' weights |\n|---|---|---|---|\n")
        for c in np.argsort(drop[ours]):
            g = next((g for g in ("motion", "appearance") if names[c] in GROUPS[g]), "")
            f.write(f"| {names[c]} | {g} | {drop[ours][c]:+.1f} | {drop[author][c]:+.1f} |\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = ap.parse_args().out
    runs = {(t, m): Run(f"{out}/preds/{t}_{m}.npz") for t in LABELS for m in MODES
            if os.path.exists(f"{out}/preds/{t}_{m}.npz")}
    tags = [t for t in LABELS if (t, "normal") in runs]
    os.makedirs(f"{out}/figures", exist_ok=True)
    acc, diff = main_tables(runs, tags, out)
    fig_groups(acc, tags, out)
    fig_perturb(diff, tags, out)
    if os.path.exists(f"{out}/train/ucf_full.json") and os.path.exists(f"{out}/reference"):
        fig_lr_budget(out)
    fig_memory(out)
    confusions(runs, tags, out)
    order_sensitivity(runs, out)
    for t in tags:
        print(f"{LABELS[t]:36s} " + "  ".join(f"{g} {acc[t, 'normal', g][0]:.1f}" for g in GROUPS))


if __name__ == "__main__":
    main()
