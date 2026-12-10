"""Checks that need no dataset: parameter counts, parity with Hugging Face, sampling, perturbations.

Run: python tests/test_model.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import data as D
import videomae as V


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_param_counts_match_author_logs():
    # values printed in the authors' released UCF101 logs (MODEL_ZOO.md)
    assert n_params(V.VideoMAEClassifier(101)) == 86_304_869
    assert n_params(V.VideoMAEPretrain()) == 94_210_944


def test_matches_huggingface():
    """Random HF weights -> save -> our loader -> same logits."""
    from transformers import VideoMAEConfig, VideoMAEForVideoClassification
    cfg = VideoMAEConfig(num_labels=7, hidden_size=96, num_attention_heads=4, num_hidden_layers=3,
                         intermediate_size=384, use_mean_pooling=True)
    torch.manual_seed(0)
    hf = VideoMAEForVideoClassification(cfg).eval()
    with torch.no_grad():  # make the biases non-trivial
        for n, p in hf.named_parameters():
            if "bias" in n:
                p.normal_(std=0.1)
    with tempfile.TemporaryDirectory() as d:
        hf.save_pretrained(d)
        sd = V.load_checkpoint(os.path.join(d, "model.safetensors"))
    for impl in ("sdpa", "naive"):
        ours = V.VideoMAEClassifier(7, dim=96, depth=3, heads=4, attn_impl=impl).eval()
        V.load_weights(ours, sd, keep_head=True)
        x = torch.randn(2, 16, 3, 224, 224)
        with torch.no_grad():
            a, b = hf(x).logits, ours(x.transpose(1, 2))
        err = (a - b).abs().max().item()
        print(f"  max |HF - ours| ({impl}) = {err:.2e}  (logit std {a.std():.3f})")
        assert err < 1e-4


def test_tube_mask():
    m = V.VideoMAEPretrain(dim=48, depth=1, heads=4, dec_dim=48, dec_depth=1, dec_heads=4)
    mask = m.tube_mask(2, 0.9, "cpu")
    assert mask.shape == (2, 1568) and mask.sum(1).tolist() == [176 * 8] * 2
    per_t = mask.view(2, 8, 196)
    assert (per_t == per_t[:, :1]).all(), "tube mask must be identical over time"
    loss = m(torch.randn(2, 3, 16, 224, 224), mask)
    loss.backward()
    assert torch.isfinite(loss)


def test_sampling_in_range():
    rng = np.random.default_rng(0)
    for n in (5, 29, 63, 64, 65, 180, 1000):
        for _ in range(20):
            idx = D.train_indices(n, rng)
            assert len(idx) == 16 and idx.min() >= 0 and idx.max() < n, (n, idx)
        for s in (1, 5):
            t = D.test_indices(n, s)
            assert t.shape == (s, 16) and t.min() >= 0 and t.max() < n


def test_perturbations_and_augment():
    x = torch.arange(16.).view(1, 16, 1, 1, 1).expand(2, 16, 3, 240, 320).clone()
    assert torch.equal(D.perturb_time(x, "reverse")[0, :, 0, 0, 0], torch.arange(15., -1, -1))
    assert (D.perturb_time(x, "static")[0, :, 0, 0, 0] == 8).all()
    s = D.perturb_time(x, "shuffle", torch.Generator().manual_seed(0))[0, :, 0, 0, 0]
    assert sorted(s.tolist()) == list(range(16)) and s.tolist() != list(range(16))
    c = D.random_resized_crop_flip(x)
    assert c.shape == (2, 16, 3, 224, 224)
    assert torch.allclose(c[0, :, 0, 100, 100], torch.arange(16.), atol=1e-3), "frame order must survive"
    v = D.spatial_views(x)
    assert len(v) == 3 and v[2].shape[-2:] == (224, 224)
    xm, y = D.mixup_cutmix(c.clone(), torch.tensor([1, 2]), 10)
    assert torch.allclose(y.sum(1), torch.ones(2), atol=1e-5)


def test_layer_decay_covers_all_params():
    m = V.VideoMAEClassifier(101)
    g = V.param_groups(m, 0.05, 0.7)
    assert sum(len(x["params"]) for x in g) == len(list(m.parameters()))
    assert max(x["lr_scale"] for x in g) == 1.0
    assert abs(min(x["lr_scale"] for x in g) - 0.7 ** 13) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
