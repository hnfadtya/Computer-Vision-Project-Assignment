"""Fine-tune VideoMAE ViT-B on UCF101 (official recipe, shortened schedule).

Regimes: --mode full     fine-tune everything (paper protocol)
         --mode linear   freeze the encoder, train the head only
         --init none     random initialisation ("from scratch" row of Table 2)
Resumes automatically from <ckpt_dir>/<name>_last.pt.
"""
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import common as C
import data as D
import evaluate as E
import videomae as V


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", required=True, help="pretrained checkpoint path, or 'none'")
    ap.add_argument("--videos", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--classes", default=None)
    ap.add_argument("--mode", choices=["full", "linear"], default="full")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--warmup", type=float, default=2)
    # batch counts videos; with --repeats 2 the GPU sees 2x clips. Same convention as the paper.
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-4, help="base LR, scaled by batch*accum/256")
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--layer-decay", type=float, default=0.7)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop-path", type=float, default=0.2)
    ap.add_argument("--head-dropout", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=5, help="epochs between resume checkpoints (~1 GB each)")
    ap.add_argument("--max-steps", type=int, default=0, help="debug / speed test: stop after N steps")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N videos")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--out", default="results")
    return ap.parse_args()


def main():
    a = parse()
    C.set_seed(a.seed)
    device = C.get_device()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    classes = a.classes.split(",") if a.classes else None
    train_items, names = D.load_split(a.splits, True, classes=classes)
    test_items, _ = D.load_split(a.splits, False, classes=classes)
    if a.limit:
        train_items = train_items[::max(1, len(train_items) // a.limit)][:a.limit]
        test_items = test_items[::max(1, len(test_items) // a.limit)][:a.limit]
    K, linear = len(names), a.mode == "linear"

    model = V.VideoMAEClassifier(K, drop_path=0.0 if linear else a.drop_path,
                                 head_dropout=0.0 if linear else a.head_dropout)
    if a.init != "none":
        V.load_weights(model, V.load_checkpoint(a.init), keep_head=False)
    if linear:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(("head.", "fc_norm."))
    model.to(device)
    groups = V.param_groups(model, a.wd, 1.0 if linear else a.layer_decay)
    opt = torch.optim.AdamW(groups, lr=1.0, betas=(0.9, 0.999))
    use_scaler = device.type == "cuda" and C.amp_dtype() == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    g = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(D.TrainClips(train_items, a.videos, a.repeats, augment=not linear), batch_size=a.batch,
                        shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        pin_memory=device.type == "cuda", persistent_workers=a.workers > 0)
    steps_per_epoch = len(loader) // a.accum
    scale = a.batch * a.accum / 256
    total = a.epochs * steps_per_epoch
    warm = int(a.warmup * steps_per_epoch)

    os.makedirs(a.ckpt_dir, exist_ok=True)
    last = f"{a.ckpt_dir}/{a.name}_last.pt"
    log = {"args": vars(a), "env": C.env_info(), "n_train": len(train_items), "n_test": len(test_items),
           "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad), "epochs": []}
    start, step = 0, 0
    if os.path.exists(last) and not a.max_steps:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, step, log = ck["epoch"] + 1, ck["step"], ck["log"]
        print(f"[resume] from epoch {start}")
    print(f"[train] {a.name}: {len(train_items)} videos, {K} classes, {steps_per_epoch} steps/epoch, "
          f"peak lr {a.lr * scale:.2e}, device {device}")

    stop = False
    for epoch in range(start, a.epochs):
        model.train()
        t0, losses, times, tick = time.time(), [], [], time.time()
        opt.zero_grad(set_to_none=True)
        for it, (clips, y) in enumerate(loader):
            if it >= steps_per_epoch * a.accum:
                break
            x = D.normalize(clips.to(device, non_blocking=True).flatten(0, 1))
            y = y.flatten().to(device)
            # repeats are adjacent, so the batch-flip inside mixup pairs different videos
            x = D.random_resized_crop_flip(x)
            if linear:
                x, target = D.mixup_cutmix(x, y, K, smoothing=0.0, mixup=0, cutmix=0)
            else:
                x, target = D.mixup_cutmix(D.random_erase(x), y, K)
            with C.autocast(device):
                logits = model(x.transpose(1, 2))
            loss = -(target * logits.float().log_softmax(-1)).sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} at step {step}")
            scaler.scale(loss / a.accum).backward()
            losses.append(loss.detach())
            if (it + 1) % a.accum:
                continue
            lr = V.cosine_lr(step, total, warm, a.lr * scale, a.min_lr * scale)
            for grp in opt.param_groups:
                grp["lr"] = lr * grp["lr_scale"]
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            times.append(time.time() - tick)
            tick = time.time()
            if step % 50 == 0 or a.max_steps:
                print(f"  ep {epoch} step {step}/{total} loss {losses[-1].item():.3f} lr {lr:.2e} "
                      f"{np.median(times[-50:]):.2f}s/step", flush=True)
            if a.max_steps and step >= a.max_steps:
                stop = True
                break
        rec = {"epoch": epoch, "loss": torch.stack(losses).mean().item(), "lr": lr,
               "seconds": round(time.time() - t0, 1), "median_step_s": float(np.median(times))}
        if device.type == "cuda":
            rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if stop:
            clips_s = a.batch * a.accum * a.repeats / rec["median_step_s"]
            print(f"[speed] {clips_s:.0f} clips/s, est. {rec['median_step_s'] * total / 3600:.2f} h for "
                  f"{a.epochs} epochs, peak VRAM {rec.get('peak_vram_gb')} GB")
            C.save_json({**rec, "clips_per_s": clips_s, "args": vars(a), "env": C.env_info()},
                        f"{a.out}/train/{a.name}_speed.json")
            return
        if (epoch + 1) % a.eval_every == 0 or epoch == a.epochs - 1:
            # single view, for monitoring only. UCF101 has no validation split, so this is the
            # test set: we always report the LAST epoch and never pick a checkpoint from this curve.
            p, l = E.predict(model, test_items, a.videos, device, 1, 1, 16, a.workers)
            rec["test_1view"] = E.summarize(p, l)
        log["epochs"].append(rec)
        print(f"[epoch {epoch}] loss {rec['loss']:.3f} {rec['seconds']}s "
              f"top1(1 view) {rec.get('test_1view', {}).get('top1', float('nan')):.2f}", flush=True)
        if (epoch + 1) % a.save_every == 0 or epoch == a.epochs - 1:
            tmp = last + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "step": step, "log": log}, tmp)
            os.replace(tmp, last)
        C.save_json(log, f"{a.out}/train/{a.name}.json")
    torch.save({"model": {k: v.half() for k, v in model.state_dict().items()}, "names": names},
               f"{a.ckpt_dir}/{a.name}.pt")
    print(f"[done] {a.ckpt_dir}/{a.name}.pt")


if __name__ == "__main__":
    main()
