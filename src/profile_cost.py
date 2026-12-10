"""Why from-scratch VideoMAE pretraining does not fit on one 16 GB GPU, measured.

A. pretraining: peak VRAM and step time vs batch size, then extrapolation to the paper's schedules
B. fine-tuning: peak VRAM and step time vs clip length, naive attention vs SDPA
--cap-gb 16 limits the allocator, so a large card fails where a 16 GB card would.
"""
import argparse
import gc
import time

import torch

import common as C
import videomae as V

# (videos, epochs, paper batch size) from Sec. 7 of the paper and the official scripts
SCHEDULES = {"UCF101, 3200 ep (Table 2)": (9537, 3200, 192), "K400, 800 ep (Table 2)": (240_000, 800, 1024)}


def measure(build, make_batch, loss_fn, steps, device):
    """Run real optimiser steps on random data. Returns peak VRAM and median step time, or the OOM."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = opt = batch = None
    try:
        model = build().to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        batch = make_batch()
        scaler = torch.amp.GradScaler("cuda", enabled=C.amp_dtype() == torch.float16)
        ts = []
        for _ in range(steps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with C.autocast(device):
                loss = loss_fn(model, batch)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        ts = sorted(ts[2:])  # first steps include kernel selection
        return {"ok": True, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gb": torch.cuda.max_memory_reserved() / 2**30, "step_s": ts[len(ts) // 2]}
    except torch.OutOfMemoryError as e:
        return {"ok": False, "error": str(e).split("\n")[0][:400]}
    finally:
        del model, opt, batch
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-gb", type=float, default=16)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    device = C.get_device()
    assert device.type == "cuda", "this study needs an NVIDIA GPU"
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    if a.cap_gb < total:
        torch.cuda.set_per_process_memory_fraction(a.cap_gb / total)
    res = {"env": C.env_info(), "cap_gb": min(a.cap_gb, total), "amp": str(C.amp_dtype()), "pretrain": [], "frames": []}

    for ratio in (0.75, 0.9):
        for bs in (8, 16, 24, 32, 48, 64, 96, 128, 192):
            def batch():
                return torch.randn(bs, 3, 16, 224, 224, device=device)
            r = measure(V.VideoMAEPretrain, batch,
                        lambda m, v: m(v, m.tube_mask(len(v), ratio, device)), a.steps, device)
            res["pretrain"].append({"mask": ratio, "batch": bs, **r})
            print("pretrain", res["pretrain"][-1], flush=True)
            if not r["ok"]:
                break

    for impl in ("naive", "sdpa"):
        for T in (8, 16, 32, 64, 128):
            def batch():
                return torch.randn(2, 3, T, 224, 224, device=device)
            r = measure(lambda: V.VideoMAEClassifier(101, frames=T, attn_impl=impl), batch,
                        lambda m, v: m(v).float().logsumexp(-1).mean(), a.steps, device)
            res["frames"].append({"attn": impl, "frames": T, "tokens": T // 2 * 196, "batch": 2, **r})
            print("frames", res["frames"][-1], flush=True)
            if not r["ok"]:
                break

    res["extrapolation"] = []
    for name, (videos, epochs, paper_bs) in SCHEDULES.items():
        ratio = 0.75 if "UCF" in name else 0.9
        ok = [r for r in res["pretrain"] if r["ok"] and r["mask"] == ratio]
        best = max(ok, key=lambda r: r["batch"] / r["step_s"])
        rate = best["batch"] / best["step_s"]
        res["extrapolation"].append({
            "schedule": name, "mask": ratio, "clips": videos * epochs, "best_batch": best["batch"],
            "clips_per_s": rate, "gpu_days": videos * epochs / rate / 86400, "paper_batch": paper_bs,
            "max_batch_under_cap": max(r["batch"] for r in ok)})
        print("extrapolation", res["extrapolation"][-1], flush=True)
    tag = res["env"]["gpu"].replace(" ", "_")
    C.save_json(res, f"{a.out}/profile/cost_{tag}_cap{int(a.cap_gb)}.json")


if __name__ == "__main__":
    main()
