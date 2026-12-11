"""Frame strips for the most frequent motion-class errors of one model.

Selection is fixed, not hand-picked: the top confusions, and for each the first clip in test-list order.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data as D
from analyze import LABELS, Run


def select(run, n):
    pairs = {}
    for i in run.mask("motion").nonzero()[0]:
        if run.pred[i] != run.labels[i]:
            pairs.setdefault((run.labels[i], run.pred[i]), []).append(i)
    return [(v[0], len(v)) for _, v in sorted(pairs.items(), key=lambda kv: -len(kv[1]))[:n]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--list", action="store_true", help="print the needed videos and exit")
    a = ap.parse_args()
    run = Run(f"{a.out}/preds/{a.tag}_normal.npz")
    clip = Run(f"{a.out}/preds/clip_linear_normal.npz")
    cases = select(run, a.n)
    if a.list:
        print("\n".join(run.videos[i] for i, _ in cases))
        return
    fig, axes = plt.subplots(a.n, a.frames, figsize=(7.2, 1.22 * a.n), gridspec_kw={"wspace": 0.03, "hspace": 0.32})
    for row, (i, count) in zip(axes, cases):
        path = os.path.join(a.videos, run.videos[i])
        idx = D.test_indices(D.num_frames(path), 1)[0]
        pick = idx[[round(k * (len(idx) - 1) / (a.frames - 1)) for k in range(a.frames)]]
        for ax, img in zip(row, D.decode(path, pick)):
            ax.imshow(img)
            ax.axis("off")
        n = run.names
        row[0].set_title(f"True: {n[run.labels[i]]}.  VideoMAE: {n[run.pred[i]]} ({count} clips with this error).  "
                         f"CLIP linear probe: {n[clip.pred[i]]}", fontsize=7.5, loc="left")
    fig.savefig(f"{a.out}/figures/failure_cases.png")
    print(LABELS[a.tag], [run.videos[i] for i, _ in cases])


if __name__ == "__main__":
    main()
