"""Multi-view evaluation (5 clips x 3 crops, as in the paper) with optional temporal perturbation.

Saves per-video probabilities so every table and plot can be rebuilt without a GPU.
"""
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import common as C
import data as D
import videomae as V


@torch.no_grad()
def predict(model, items, root, device, segments=5, crops=3, batch=8, workers=8, perturb="normal", seed=0):
    """Average softmax over all views. Returns (probs [N, K], labels [N])."""
    model.eval()
    loader = DataLoader(D.TestClips(items, root, segments), batch_size=batch, num_workers=workers,
                        pin_memory=device.type == "cuda")
    gen = torch.Generator().manual_seed(seed)
    probs, labels = [], []
    for clips, y, _ in loader:
        B, S = clips.shape[:2]
        x = D.normalize(clips.to(device, non_blocking=True).flatten(0, 1))
        x = D.perturb_time(x, perturb, gen)
        total = 0
        for view in D.spatial_views(x, crops):
            with C.autocast(device):
                logits = model(view.transpose(1, 2))
            total = total + logits.float().softmax(-1)
        probs.append((total / crops).view(B, S, -1).mean(1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def summarize(probs, labels):
    top5 = np.argsort(-probs, axis=1)[:, :5]
    hit = top5[:, 0] == labels
    per_class = [hit[labels == c].mean() for c in np.unique(labels)]
    return {"top1": 100 * float(hit.mean()), "top5": 100 * float((top5 == labels[:, None]).any(1).mean()),
            "mean_class": 100 * float(np.mean(per_class)), "n": int(len(labels))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--videos", required=True, help="folder with <Class>/<video>.avi")
    ap.add_argument("--splits", required=True, help="ucfTrainTestlist folder")
    ap.add_argument("--classes", default=None, help="comma separated subset; must match training order")
    ap.add_argument("--segments", type=int, default=5)
    ap.add_argument("--crops", type=int, default=3)
    ap.add_argument("--perturb", nargs="+", default=["normal"], choices=["normal", "shuffle", "reverse", "static"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0, help="debug: evaluate only N videos")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    C.set_seed(0)
    device = C.get_device()
    classes = a.classes.split(",") if a.classes else None
    items, names = D.load_split(a.splits, train=False, classes=classes)
    if a.limit:
        items = items[::max(1, len(items) // a.limit)][:a.limit]
    model = V.VideoMAEClassifier(len(names))
    V.load_weights(model, V.load_checkpoint(a.ckpt), keep_head=True)
    model.to(device)
    for mode in a.perturb:
        t0 = time.time()
        probs, labels = predict(model, items, a.videos, device, a.segments, a.crops, a.batch, a.workers, mode)
        res = summarize(probs, labels)
        res.update(perturb=mode, views=f"{a.segments}x{a.crops}", ckpt=a.ckpt, seconds=round(time.time() - t0, 1),
                   env=C.env_info())
        name = f"{a.tag}_{a.segments}x{a.crops}_{mode}"
        os.makedirs(f"{a.out}/preds", exist_ok=True)
        np.savez_compressed(f"{a.out}/preds/{name}.npz", probs=probs.astype(np.float16), labels=labels,
                            names=np.array(names), videos=np.array([i[0] for i in items]))
        C.save_json(res, f"{a.out}/eval/{name}.json")
        print(f"[eval] {name}: top1 {res['top1']:.2f}  top5 {res['top5']:.2f}  ({res['seconds']}s, n={res['n']})", flush=True)


if __name__ == "__main__":
    main()
