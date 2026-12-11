Paired difference in top-1 (points), same test videos, 95% bootstrap CI over source videos.
Last column: motion-heavy difference minus appearance-heavy difference.

| A | B | All | Appearance-heavy | Motion-heavy | Motion - appearance |
|---|---|---|---|---|---|
| CLIP zero-shot (shuffle) | CLIP zero-shot | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| CLIP zero-shot (reverse) | CLIP zero-shot | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| CLIP zero-shot (static) | CLIP zero-shot | -4.0 [-5.2, -2.8] | -1.0 [-2.4, +0.0] | -0.8 [-5.3, +3.3] | +0.2 [-4.5, +4.6] |
| CLIP linear probe (shuffle) | CLIP linear probe | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| CLIP linear probe (reverse) | CLIP linear probe | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| CLIP linear probe (static) | CLIP linear probe | -4.4 [-5.6, -3.4] | -0.5 [-1.3, +0.0] | -5.9 [-10.4, -1.7] | -5.4 [-9.7, -1.2] |
| ViT-B from scratch (shuffle) | ViT-B from scratch | -2.5 [-4.0, -1.1] | -6.7 [-11.7, -1.9] | +0.3 [-1.1, +2.0] | +6.9 [+1.8, +12.4] |
| ViT-B from scratch (reverse) | ViT-B from scratch | -0.4 [-0.9, +0.0] | -0.5 [-2.0, +0.8] | +0.0 [-1.1, +1.1] | +0.5 [-1.1, +2.4] |
| ViT-B from scratch (static) | ViT-B from scratch | -11.8 [-14.1, -9.8] | -21.8 [-30.5, -13.5] | -4.2 [-7.6, -1.4] | +17.6 [+8.7, +27.1] |
| VideoMAE K400, head only (shuffle) | VideoMAE K400, head only | -23.4 [-26.2, -20.7] | -12.6 [-17.5, -8.2] | -23.9 [-33.8, -14.5] | -11.3 [-22.0, -0.4] |
| VideoMAE K400, head only (reverse) | VideoMAE K400, head only | -1.5 [-2.5, -0.6] | -0.3 [-1.1, +0.5] | -1.4 [-4.4, +1.1] | -1.1 [-4.1, +1.6] |
| VideoMAE K400, head only (static) | VideoMAE K400, head only | -38.8 [-42.1, -35.5] | -40.8 [-52.3, -29.2] | -39.0 [-50.1, -28.6] | +1.7 [-14.3, +17.4] |
| VideoMAE UCF, fine-tuned (shuffle) | VideoMAE UCF, fine-tuned | -9.8 [-12.1, -7.6] | -1.8 [-4.3, +0.8] | -9.6 [-17.7, -1.7] | -7.8 [-16.6, +0.4] |
| VideoMAE UCF, fine-tuned (reverse) | VideoMAE UCF, fine-tuned | -2.0 [-3.1, -0.9] | -0.5 [-1.3, +0.0] | -0.8 [-3.6, +2.4] | -0.3 [-3.1, +3.0] |
| VideoMAE UCF, fine-tuned (static) | VideoMAE UCF, fine-tuned | -55.9 [-59.3, -52.4] | -54.9 [-65.8, -44.1] | -66.0 [-76.1, -55.3] | -11.1 [-26.6, +4.3] |
| VideoMAE UCF, fine-tuned, 4x LR (shuffle) | VideoMAE UCF, fine-tuned, 4x LR | -8.1 [-10.0, -6.3] | +0.3 [-1.6, +2.6] | -4.5 [-9.6, +0.3] | -4.8 [-10.1, +0.4] |
| VideoMAE UCF, fine-tuned, 4x LR (reverse) | VideoMAE UCF, fine-tuned, 4x LR | -2.0 [-2.9, -1.1] | +0.3 [+0.0, +0.8] | -2.2 [-4.4, -0.3] | -2.5 [-4.6, -0.6] |
| VideoMAE UCF, fine-tuned, 4x LR (static) | VideoMAE UCF, fine-tuned, 4x LR | -59.6 [-62.9, -56.2] | -49.5 [-60.7, -39.0] | -68.8 [-78.8, -58.4] | -19.3 [-34.4, -4.3] |
| VideoMAE K400, fine-tuned (shuffle) | VideoMAE K400, fine-tuned | -16.2 [-18.8, -13.8] | -3.8 [-7.6, -1.0] | -17.1 [-24.7, -9.9] | -13.3 [-21.3, -5.3] |
| VideoMAE K400, fine-tuned (reverse) | VideoMAE K400, fine-tuned | -0.9 [-1.8, -0.1] | +0.3 [-0.7, +1.6] | -0.3 [-1.7, +1.1] | -0.5 [-2.5, +1.2] |
| VideoMAE K400, fine-tuned (static) | VideoMAE K400, fine-tuned | -59.5 [-62.8, -56.1] | -45.9 [-57.3, -34.9] | -73.9 [-82.8, -63.6] | -28.0 [-42.8, -13.1] |
| VideoMAE K400, fine-tuned, 4x LR (shuffle) | VideoMAE K400, fine-tuned, 4x LR | -10.7 [-12.6, -8.9] | -4.1 [-8.5, -0.5] | -4.5 [-9.1, -0.3] | -0.4 [-6.4, +5.5] |
| VideoMAE K400, fine-tuned, 4x LR (reverse) | VideoMAE K400, fine-tuned, 4x LR | -1.2 [-1.9, -0.4] | -0.3 [-0.8, +0.0] | +1.1 [+0.3, +2.3] | +1.4 [+0.3, +2.7] |
| VideoMAE K400, fine-tuned, 4x LR (static) | VideoMAE K400, fine-tuned, 4x LR | -60.2 [-63.5, -56.9] | -40.0 [-51.6, -28.6] | -66.0 [-76.8, -54.1] | -26.0 [-41.7, -9.9] |
| VideoMAE UCF, authors' weights (shuffle) | VideoMAE UCF, authors' weights | -8.1 [-9.8, -6.4] | -1.0 [-3.4, +1.5] | -3.9 [-8.1, -0.5] | -2.9 [-7.7, +1.3] |
| VideoMAE UCF, authors' weights (reverse) | VideoMAE UCF, authors' weights | -2.0 [-2.9, -1.2] | +0.5 [+0.0, +1.3] | +0.0 [-2.0, +1.9] | -0.5 [-2.7, +1.5] |
| VideoMAE UCF, authors' weights (static) | VideoMAE UCF, authors' weights | -65.1 [-68.4, -61.9] | -53.1 [-64.4, -42.4] | -72.5 [-81.6, -62.6] | -19.4 [-34.0, -4.6] |
| VideoMAE K400, fine-tuned | CLIP zero-shot | +8.6 [+5.0, +12.2] | -3.1 [-6.3, -0.7] | +37.6 [+23.3, +51.1] | +40.7 [+25.9, +54.8] |
| VideoMAE K400, fine-tuned | CLIP linear probe | -8.5 [-10.9, -6.1] | -2.8 [-6.0, -0.3] | +6.5 [-3.1, +16.2] | +9.3 [-0.8, +19.5] |
| VideoMAE K400, fine-tuned, 4x LR | CLIP zero-shot | +20.4 [+17.3, +23.5] | -3.1 [-6.2, -0.8] | +50.0 [+38.4, +61.0] | +53.1 [+41.1, +64.9] |
| VideoMAE K400, fine-tuned, 4x LR | CLIP linear probe | +3.3 [+1.4, +5.2] | -2.8 [-5.8, -0.5] | +18.8 [+10.5, +27.3] | +21.6 [+12.9, +31.1] |
| VideoMAE UCF, fine-tuned, 4x LR | CLIP zero-shot | +11.9 [+8.6, +15.3] | -6.4 [-10.6, -2.9] | +42.1 [+30.4, +53.6] | +48.5 [+36.3, +60.8] |
| VideoMAE UCF, fine-tuned, 4x LR | CLIP linear probe | -5.2 [-7.4, -3.0] | -6.2 [-10.2, -2.8] | +11.0 [+1.4, +20.5] | +17.1 [+7.2, +27.9] |
| VideoMAE UCF, authors' weights | CLIP zero-shot | +18.1 [+14.8, +21.4] | -5.1 [-9.2, -1.9] | +48.6 [+36.3, +60.3] | +53.7 [+40.8, +66.2] |
| VideoMAE UCF, authors' weights | CLIP linear probe | +0.9 [-1.1, +3.0] | -4.9 [-8.8, -1.8] | +17.4 [+8.7, +26.4] | +22.3 [+12.9, +32.3] |
| VideoMAE K400, fine-tuned, 4x LR | VideoMAE K400, fine-tuned | +11.8 [+9.9, +13.7] | +0.0 [-3.1, +2.9] | +12.4 [+6.3, +19.2] | +12.4 [+5.5, +19.8] |
| VideoMAE UCF, fine-tuned, 4x LR | VideoMAE UCF, fine-tuned | +10.1 [+8.0, +12.2] | -1.8 [-4.7, +0.5] | +12.4 [+4.8, +20.2] | +14.2 [+6.2, +22.9] |
