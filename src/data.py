"""UCF101 loading, official train/test sampling, GPU augmentation, frame perturbations."""
import os

import av
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import v2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
RAW_H, RAW_W = 240, 320  # native UCF101 resolution
CLIP_LEN, STRIDE = 16, 4

# Fixed BEFORE looking at any result.
# Motion-heavy: families that share scene and pose, so one frame is ambiguous.
MOTION_CLASSES = ["BodyWeightSquats", "Lunges", "JumpingJack", "HandstandPushups", "PushUps",
                  "FrontCrawl", "BreastStroke", "HammerThrow", "ThrowDiscus", "Shotput"]
# Appearance-heavy: a distinctive object or scene gives the class away in one frame.
APPEARANCE_CLASSES = ["Billiards", "Bowling", "HorseRiding", "IceDancing", "Knitting",
                      "PlayingGuitar", "PlayingPiano", "SkyDiving", "Surfing", "Typing"]


def load_class_names(split_dir):
    with open(os.path.join(split_dir, "classInd.txt")) as f:
        return [line.split()[1] for line in f if line.strip()]


def load_split(split_dir, train, split=1, classes=None):
    """Official UCF101 split. Returns [(relative path, label)].

    The split separates video *groups* (g01..g25), so clips cut from the same
    source video never appear in both train and test.
    """
    names = load_class_names(split_dir)
    use = list(classes) if classes else names
    to_idx = {c: i for i, c in enumerate(use)}
    items = []
    with open(os.path.join(split_dir, f"{'train' if train else 'test'}list{split:02d}.txt")) as f:
        for line in f:
            if not line.strip():
                continue
            rel = line.split()[0]
            cls = rel.split("/")[0]
            if cls in to_idx:
                items.append((rel, to_idx[cls]))
    return items, use


def num_frames(path):
    with av.open(path) as c:
        n = c.streams.video[0].frames
        return n if n > 0 else sum(1 for _ in c.decode(video=0))


def decode(path, indices):
    """Decode the requested frame indices as uint8 (T, H, W, 3). Repeats the last frame if short."""
    want = set(int(i) for i in indices)
    last_needed, got, last = max(want), {}, None
    with av.open(path) as c:
        c.streams.video[0].thread_type = "NONE"
        for i, frame in enumerate(c.decode(video=0)):
            last = frame
            if i in want:
                got[i] = frame.to_ndarray(format="rgb24")
            if i >= last_needed:
                break
    if last is None:
        raise RuntimeError(f"no frames decoded from {path}")
    if len(got) < len(want):
        tail = last.to_ndarray(format="rgb24")
        got.update({i: tail for i in want if i not in got})
    return np.stack([got[int(i)] for i in indices])


def to_fixed_size(frames):
    """(T,H,W,3) uint8 -> (T,3,240,320) uint8."""
    x = torch.from_numpy(frames).permute(0, 3, 1, 2)
    if x.shape[-2:] != (RAW_H, RAW_W):
        x = F.interpolate(x.float(), (RAW_H, RAW_W), mode="bilinear", align_corners=False)
        x = x.round().clamp(0, 255).byte()
    return x


def train_indices(n, rng):
    """Official dense sampling: 16 frames spread over a random 64-frame window."""
    span = CLIP_LEN * STRIDE
    if n <= span:
        idx = np.linspace(0, n, num=n // STRIDE)
        idx = np.concatenate([idx, np.ones(CLIP_LEN - n // STRIDE) * n])
        return np.clip(idx, 0, n - 1).astype(np.int64)
    end = int(rng.integers(span, n))
    idx = np.linspace(end - span, end, num=CLIP_LEN)
    return np.clip(idx, end - span, end - 1).astype(np.int64)


def test_indices(n, segments):
    """Official test sampling: every 4th frame, then `segments` evenly spaced 16-frame clips."""
    idx = list(range(0, n, STRIDE))
    idx += [idx[-1]] * max(0, CLIP_LEN - len(idx))
    room = len(idx) - CLIP_LEN
    if segments == 1:
        starts = [room // 2]
    else:
        starts = [int(k * room / (segments - 1)) for k in range(segments)]
    return np.array([idx[s:s + CLIP_LEN] for s in starts])


class TrainClips(Dataset):
    """Returns `repeats` augmented clips per video (repeated augmentation)."""

    def __init__(self, items, root, repeats=2, augment=True):
        self.items, self.root, self.repeats = items, root, repeats
        # Official timm policy is rand-m7-n4-mstd0.5-inc1: magnitude 7 of 10, 4 ops, each
        # applied with p=0.5. torchvision counts 31 bins and always applies its ops, so the
        # equivalent here is magnitude 21 and 2 ops. Passing m=7, n=4 would be a different policy.
        self.aug = v2.RandAugment(num_ops=2, magnitude=21, fill=[124, 116, 104]) if augment else None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel, label = self.items[i]
        path = os.path.join(self.root, rel)
        rng = np.random.default_rng(int(torch.randint(2**31, (1,))))
        # as in the official loader, the repeats share one temporal window
        clip = to_fixed_size(decode(path, train_indices(num_frames(path), rng)))
        # v2 transforms draw parameters once per call, so all frames get the same op
        clips = [self.aug(clip) if self.aug else clip for _ in range(self.repeats)]
        return torch.stack(clips), torch.full((self.repeats,), label)


class TestClips(Dataset):
    """Returns (segments, 16, 3, 240, 320) uint8, label, video index."""

    def __init__(self, items, root, segments=5):
        self.items, self.root, self.segments = items, root, segments

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel, label = self.items[i]
        path = os.path.join(self.root, rel)
        idx = test_indices(num_frames(path), self.segments)
        frames = to_fixed_size(decode(path, idx.reshape(-1)))
        return frames.view(self.segments, CLIP_LEN, 3, RAW_H, RAW_W), label, i


# ------------------------------------------------------------------ on-device ops

def normalize(x):
    """uint8 or float [0,255] (..., 3, H, W) -> normalised float."""
    m = torch.tensor(MEAN, device=x.device).view(3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(3, 1, 1)
    return (x.float() / 255.0 - m) / s


def random_resized_crop_flip(x, size=224, scale=(0.08, 1.0), ratio=(0.75, 4 / 3)):
    """Clip-consistent random resized crop + horizontal flip. x: (B, T, 3, H, W) float."""
    B, T, C, H, W = x.shape
    theta = torch.zeros(B, 2, 3)
    for b in range(B):
        for _ in range(10):
            area = H * W * torch.empty(1).uniform_(*scale).item()
            r = float(np.exp(torch.empty(1).uniform_(np.log(ratio[0]), np.log(ratio[1])).item()))
            w, h = (area * r) ** 0.5, (area / r) ** 0.5
            if w <= W and h <= H:
                break
        else:
            w = h = min(H, W)
        x0 = torch.rand(1).item() * (W - w)
        y0 = torch.rand(1).item() * (H - h)
        flip = -1.0 if torch.rand(1).item() < 0.5 else 1.0
        theta[b] = torch.tensor([[flip * w / W, 0, (2 * x0 + w) / W - 1],
                                 [0, h / H, (2 * y0 + h) / H - 1]])
    grid = F.affine_grid(theta, (B, C, size, size), align_corners=False).to(x.device)
    grid = grid.repeat_interleave(T, 0)
    out = F.grid_sample(x.flatten(0, 1), grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out.view(B, T, C, size, size)


def random_erase(x, p=0.25, area=(0.02, 1 / 3), ratio=(0.3, 3.3)):
    """Erase one box per clip with noise, same box in every frame. x: (B, T, 3, H, W)."""
    B, T, C, H, W = x.shape
    for b in range(B):
        if torch.rand(1).item() >= p:
            continue
        for _ in range(10):
            a = H * W * torch.empty(1).uniform_(*area).item()
            r = float(np.exp(torch.empty(1).uniform_(np.log(ratio[0]), np.log(ratio[1])).item()))
            h, w = int(round((a * r) ** 0.5)), int(round((a / r) ** 0.5))
            if h < H and w < W:
                y, z = int(torch.randint(H - h + 1, (1,))), int(torch.randint(W - w + 1, (1,)))
                x[b, :, :, y:y + h, z:z + w] = torch.randn(T, C, h, w, device=x.device)
                break
    return x


def mixup_cutmix(x, y, num_classes, smoothing=0.1, mixup=0.8, cutmix=1.0):
    """Batch-mode mixup or cutmix (50/50) with label smoothing. Returns soft targets."""
    off = smoothing / num_classes
    onehot = torch.full((len(y), num_classes), off, device=x.device)
    onehot.scatter_(1, y[:, None], 1.0 - smoothing + off)
    if mixup <= 0 and cutmix <= 0:
        return x, onehot
    if torch.rand(1).item() < 0.5:
        lam = float(np.random.beta(mixup, mixup))
        x = x * lam + x.flip(0) * (1 - lam)
    else:
        lam = float(np.random.beta(cutmix, cutmix))
        H, W = x.shape[-2:]
        h, w = int(H * (1 - lam) ** 0.5), int(W * (1 - lam) ** 0.5)
        cy, cx = np.random.randint(H), np.random.randint(W)
        y0, y1 = max(cy - h // 2, 0), min(cy + h // 2, H)
        x0, x1 = max(cx - w // 2, 0), min(cx + w // 2, W)
        x[..., y0:y1, x0:x1] = x.flip(0)[..., y0:y1, x0:x1].clone()
        lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    return x, onehot * lam + onehot.flip(0) * (1 - lam)


def spatial_views(x, crops=3, size=224):
    """Resize short side to 224, then take left/centre/right crops. x: (B, T, 3, H, W)."""
    B, T, C, H, W = x.shape
    nw = int(round(W * size / H))
    x = F.interpolate(x.flatten(0, 1), (size, nw), mode="bilinear", align_corners=False)
    x = x.view(B, T, C, size, nw)
    room = nw - size
    starts = [room // 2] if crops == 1 else [int(i * room / (crops - 1)) for i in range(crops)]
    return [x[..., s:s + size] for s in starts]


def perturb_time(clips, mode, generator=None):
    """Change temporal content only; the set of visible frames stays the same except 'static'.

    clips: (B, T, 3, H, W). 'static' repeats the middle frame, which removes all motion.
    """
    T = clips.shape[1]
    if mode == "normal":
        return clips
    if mode == "reverse":
        return clips.flip(1)
    if mode == "static":
        return clips[:, T // 2:T // 2 + 1].expand(-1, T, -1, -1, -1)
    if mode == "shuffle":
        perm = torch.stack([torch.randperm(T, generator=generator) for _ in range(len(clips))]).to(clips.device)
        return torch.stack([c[p] for c, p in zip(clips, perm)])
    raise ValueError(mode)
