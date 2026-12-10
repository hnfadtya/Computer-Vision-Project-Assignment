"""CLIP with temporal mean pooling on UCF101: zero-shot, plus a linear probe.

The assignment compares zero-shot CLIP with a fine-tuned VideoMAE. That mixes two factors:
temporal modelling and label supervision. The linear probe on the same pooled CLIP features
gets the same labels as VideoMAE but still has no access to frame order, so it separates them.
"""
import argparse
import os
import re

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import common as C
import data as D
from evaluate import summarize

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
TEMPLATES = ["a photo of a person {}.", "a video of a person {}.", "a person doing {}.",
             "a video frame of {}.", "{}, a kind of human action."]


class UniformFrames(Dataset):
    def __init__(self, items, root, frames):
        self.items, self.root, self.frames = items, root, frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path = os.path.join(self.root, self.items[i][0])
        n = D.num_frames(path)
        # centres of equal segments across the whole video
        idx = ((np.arange(self.frames) + 0.5) * n / self.frames).astype(int).clip(0, n - 1)
        return D.to_fixed_size(D.decode(path, idx)), self.items[i][1]


def feats(out):
    return out.pooler_output if hasattr(out, "pooler_output") else out


def readable(name):
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


@torch.no_grad()
def video_features(model, items, root, device, frames, batch, workers):
    """Per-frame unit-norm CLIP embeddings, (N, T, D)."""
    mean = torch.tensor(CLIP_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(3, 1, 1)
    out, ys = [], []
    for x, y in DataLoader(UniformFrames(items, root, frames), batch_size=batch, num_workers=workers):
        B, T = x.shape[:2]
        x = x.to(device).flatten(0, 1).float() / 255
        x = torch.nn.functional.interpolate(x, (224, 299), mode="bicubic", align_corners=False, antialias=True)
        x = (x[..., 37:261].clamp(0, 1) - mean) / std
        with C.autocast(device):
            f = feats(model.get_image_features(pixel_values=x)).float()
        out.append(torch.nn.functional.normalize(f, dim=-1).view(B, T, -1).cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--videos", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--classes", default=None)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    from transformers import AutoTokenizer, CLIPModel

    C.set_seed(0)
    device = C.get_device()
    classes = a.classes.split(",") if a.classes else None
    test, names = D.load_split(a.splits, False, classes=classes)
    train, _ = D.load_split(a.splits, True, classes=classes)
    if a.limit:
        test = test[::max(1, len(test) // a.limit)][:a.limit]
        train = train[::max(1, len(train) // a.limit)][:a.limit]
    model = CLIPModel.from_pretrained(a.model).to(device).eval()
    tok = AutoTokenizer.from_pretrained(a.model)

    with torch.no_grad():
        W = []
        for n in names:
            t = tok([s.format(readable(n)) for s in TEMPLATES], return_tensors="pt", padding=True).to(device)
            e = torch.nn.functional.normalize(feats(model.get_text_features(**t)).float(), dim=-1).mean(0)
            W.append(torch.nn.functional.normalize(e, dim=-1))
        W = torch.stack(W).cpu()

    Fte, yte = video_features(model, test, a.videos, device, a.frames, a.batch, a.workers)
    Ftr, ytr = video_features(model, train, a.videos, device, a.frames, a.batch, a.workers)

    def pool(F, mode):
        F = {"normal": F, "shuffle": F[:, torch.randperm(F.shape[1])], "reverse": F.flip(1),
             "static": F[:, F.shape[1] // 2:F.shape[1] // 2 + 1]}[mode]
        return torch.nn.functional.normalize(F.mean(1), dim=-1)

    from sklearn.linear_model import LogisticRegression
    # C=10 fixed a priori: there is no validation split, so it is not tuned on test
    probe = LogisticRegression(C=10, max_iter=2000).fit(pool(Ftr, "normal").numpy(), ytr.numpy())
    os.makedirs(f"{a.out}/preds", exist_ok=True)
    for mode in ["normal", "shuffle", "reverse", "static"]:
        f = pool(Fte, mode)
        zs = (100 * f @ W.T).softmax(-1).numpy()
        lp = np.zeros_like(zs)
        lp[:, probe.classes_] = probe.predict_proba(f.numpy())
        for tag, p in [("clip_zeroshot", zs), ("clip_linear", lp)]:
            res = {**summarize(p, yte.numpy()), "perturb": mode, "model": a.model, "frames": a.frames,
                   "templates": TEMPLATES}
            np.savez_compressed(f"{a.out}/preds/{tag}_{mode}.npz", probs=p.astype(np.float16), labels=yte.numpy(),
                                names=np.array(names), videos=np.array([i[0] for i in test]))
            C.save_json(res, f"{a.out}/eval/{tag}_{mode}.json")
            print(f"[clip] {tag} {mode}: top1 {res['top1']:.2f} top5 {res['top5']:.2f}", flush=True)


if __name__ == "__main__":
    main()
