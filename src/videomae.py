"""VideoMAE ViT in plain PyTorch (Tong et al., NeurIPS 2022).

Parameter names follow the official repo (MCG-NJU/VideoMAE), so the authors'
checkpoints load directly. Hugging Face checkpoints are renamed on load.
Attention uses F.scaled_dot_product_attention; `attn_impl="naive"` reproduces
the official code path that materialises the full N x N attention matrix.
"""
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoid_table(n_pos: int, dim: int) -> torch.Tensor:
    pos = np.arange(n_pos)[:, None]
    i = np.arange(dim)[None, :]
    angle = pos / np.power(10000, 2 * (i // 2) / dim)
    angle[:, 0::2] = np.sin(angle[:, 0::2])
    angle[:, 1::2] = np.cos(angle[:, 1::2])
    return torch.tensor(angle, dtype=torch.float32).unsqueeze(0)


class DropPath(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class Attention(nn.Module):
    def __init__(self, dim, heads, attn_impl="sdpa"):
        super().__init__()
        self.heads = heads
        self.attn_impl = attn_impl
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        qkv = F.linear(x, self.qkv.weight, bias)
        q, k, v = qkv.reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        if self.attn_impl == "naive":
            attn = (q * (C // self.heads) ** -0.5) @ k.transpose(-2, -1)
            x = attn.softmax(dim=-1) @ v
        else:
            x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim, heads, drop_path=0.0, attn_impl="sdpa"):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, attn_impl)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    """Cube embedding: each token covers 2 frames x 16 x 16 pixels."""

    def __init__(self, dim, patch=16, tubelet=2):
        super().__init__()
        self.proj = nn.Conv3d(3, dim, (tubelet, patch, patch), (tubelet, patch, patch))

    def forward(self, x):  # (B, 3, T, H, W) -> (B, N, dim)
        return self.proj(x).flatten(2).transpose(1, 2)


class VideoMAEClassifier(nn.Module):
    def __init__(self, num_classes, frames=16, size=224, dim=768, depth=12, heads=12,
                 drop_path=0.0, head_dropout=0.0, attn_impl="sdpa"):
        super().__init__()
        self.patch_embed = PatchEmbed(dim)
        n = (frames // 2) * (size // 16) ** 2
        self.register_buffer("pos_embed", sinusoid_table(n, dim), persistent=False)
        rates = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList([Block(dim, heads, r, attn_impl) for r in rates])
        self.fc_norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc_dropout = nn.Dropout(head_dropout)
        self.head = nn.Linear(dim, num_classes)
        self.apply(self._init)
        # official init_scale=0.001: near-zero head, so training starts from uniform logits
        self.head.weight.data.mul_(0.001)
        self.head.bias.data.mul_(0.001)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward_features(self, x):
        x = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.fc_norm(x.mean(1))

    def forward(self, x):
        return self.head(self.fc_dropout(self.forward_features(x)))


class VideoMAEPretrain(nn.Module):
    """Asymmetric encoder-decoder used for the pretraining cost study."""

    def __init__(self, frames=16, size=224, dim=768, depth=12, heads=12,
                 dec_dim=384, dec_depth=4, dec_heads=6, attn_impl="sdpa"):
        super().__init__()
        n = (frames // 2) * (size // 16) ** 2
        self.frames, self.size = frames, size
        self.patch_embed = PatchEmbed(dim)
        self.register_buffer("pos_embed", sinusoid_table(n, dim), persistent=False)
        self.register_buffer("dec_pos_embed", sinusoid_table(n, dec_dim), persistent=False)
        self.blocks = nn.ModuleList([Block(dim, heads, 0.0, attn_impl) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.encoder_to_decoder = nn.Linear(dim, dec_dim, bias=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_blocks = nn.ModuleList([Block(dec_dim, dec_heads, 0.0, attn_impl) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dec_dim, eps=1e-6)
        self.dec_head = nn.Linear(dec_dim, 3 * 2 * 16 * 16)

    def tube_mask(self, batch, ratio, device):
        """Same spatial mask for every time step. True = masked."""
        per_frame = (self.size // 16) ** 2
        n_mask = int(ratio * per_frame)
        rank = torch.rand(batch, per_frame, device=device).argsort(1).argsort(1)
        return (rank < n_mask).repeat(1, self.frames // 2)

    def target(self, video):
        """Per-cube normalised pixels, the paper's reconstruction target."""
        B, C, T, H, W = video.shape
        p = video.reshape(B, C, T // 2, 2, H // 16, 16, W // 16, 16)
        p = p.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(B, -1, 2 * 16 * 16, C)
        p = (p - p.mean(2, keepdim=True)) / (p.var(2, keepdim=True).sqrt() + 1e-6)
        return p.flatten(2)

    def forward(self, video, mask):
        B = video.shape[0]
        x = self.patch_embed(video) + self.pos_embed
        x = x[~mask].reshape(B, -1, x.shape[-1])
        for blk in self.blocks:
            x = blk(x)
        x = self.encoder_to_decoder(self.norm(x))
        pos = self.dec_pos_embed.expand(B, -1, -1)
        pos_vis = pos[~mask].reshape(B, -1, x.shape[-1])
        pos_msk = pos[mask].reshape(B, -1, x.shape[-1])
        x = torch.cat([x + pos_vis, self.mask_token + pos_msk], dim=1)
        for blk in self.dec_blocks:
            x = blk(x)
        pred = self.dec_head(self.dec_norm(x[:, -pos_msk.shape[1]:]))
        with torch.no_grad():
            tgt = self.target(video)[mask].reshape(B, -1, pred.shape[-1])
        return F.mse_loss(pred.float(), tgt.float())


# ------------------------------------------------------------------ checkpoints

def hf_to_official(sd: dict) -> dict:
    """Rename Hugging Face VideoMAE keys to the official names (q,k,v -> qkv)."""
    out = {}
    for k, v in sd.items():
        k = k.removeprefix("videomae.")
        if k.startswith(("decoder.", "encoder_to_decoder", "mask_token")):
            continue
        k = k.replace("embeddings.patch_embeddings.projection", "patch_embed.proj")
        k = re.sub(r"^encoder\.layer\.(\d+)\.", r"blocks.\1.", k)
        k = k.replace("layernorm_before", "norm1").replace("layernorm_after", "norm2")
        k = k.replace("attention.output.dense", "attn.proj")
        k = k.replace("attention.attention.", "attn.")
        k = k.replace("intermediate.dense", "mlp.fc1").replace("output.dense", "mlp.fc2")
        k = k.replace("classifier.", "head.")
        out[k] = v
    for i in range(1000):
        p = f"blocks.{i}.attn."
        if p + "query.weight" not in out:
            break
        out[p + "qkv.weight"] = torch.cat([out.pop(p + f"{n}.weight") for n in ("query", "key", "value")])
        # some exports store bias inside query/value instead of q_bias/v_bias
        for src, dst in (("query.bias", "q_bias"), ("value.bias", "v_bias")):
            if p + src in out:
                out[p + dst] = out.pop(p + src)
        out.pop(p + "key.bias", None)
    return out


def load_checkpoint(path: str) -> dict:
    """Read an official .pth or an HF .safetensors file as an official-style state dict."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return hf_to_official(load_file(path))
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "module"):
        if key in ck:
            ck = ck[key]
            break
    if any(k.startswith("videomae.") for k in ck):
        return hf_to_official(ck)
    return {k.removeprefix("encoder."): v.float() for k, v in ck.items()
            if not k.startswith(("decoder.", "encoder_to_decoder", "mask_token"))}


def load_weights(model: VideoMAEClassifier, sd: dict, keep_head: bool) -> None:
    """Load encoder weights and fail loudly if any encoder tensor is missing."""
    sd = {k: v for k, v in sd.items() if k in model.state_dict()}
    if not keep_head:
        sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    missing, _ = model.load_state_dict(sd, strict=False)
    allowed = () if keep_head else ("head.", "fc_norm.")
    bad = [k for k in missing if not k.startswith(allowed)] if allowed else missing
    if bad:
        raise RuntimeError(f"checkpoint does not cover {len(bad)} tensors, e.g. {bad[:5]}")
    print(f"[ckpt] loaded {len(sd)} tensors; newly initialised: {missing}")


def param_groups(model, weight_decay, layer_decay):
    """Layer-wise LR decay: earlier layers get lr * decay^(depth + 1 - layer_id)."""
    depth = len(model.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("patch_embed"):
            layer = 0
        elif name.startswith("blocks."):
            layer = int(name.split(".")[1]) + 1
        else:
            layer = depth + 1
        wd = 0.0 if p.ndim <= 1 else weight_decay
        g = groups.setdefault((layer, wd), {
            "params": [], "weight_decay": wd, "lr_scale": layer_decay ** (depth + 1 - layer)})
        g["params"].append(p)
    return list(groups.values())


def cosine_lr(step, total, warmup, peak, floor, start=0.0):
    if step < warmup:
        return start + (peak - start) * step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * t))
