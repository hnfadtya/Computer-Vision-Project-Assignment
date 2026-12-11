Top-1 (%) with 95% bootstrap CI over source videos.

| Model | Frames | All | Appearance-heavy | Motion-heavy |
|---|---|---|---|---|
| CLIP zero-shot | normal | 73.1 [70.1, 76.1] | 100.0 [100.0, 100.0] | 42.4 [31.7, 53.2] |
| CLIP zero-shot | shuffle | 73.1 [70.1, 76.1] | 100.0 [100.0, 100.0] | 42.4 [31.7, 53.2] |
| CLIP zero-shot | reverse | 73.1 [70.1, 76.1] | 100.0 [100.0, 100.0] | 42.4 [31.7, 53.2] |
| CLIP zero-shot | static | 69.1 [66.1, 71.9] | 99.0 [97.6, 100.0] | 41.6 [31.8, 51.5] |
| CLIP linear probe | normal | 90.2 [88.3, 92.1] | 99.7 [99.2, 100.0] | 73.6 [64.0, 82.9] |
| CLIP linear probe | shuffle | 90.2 [88.3, 92.1] | 99.7 [99.2, 100.0] | 73.6 [64.0, 82.9] |
| CLIP linear probe | reverse | 90.2 [88.3, 92.1] | 99.7 [99.2, 100.0] | 73.6 [64.0, 82.9] |
| CLIP linear probe | static | 85.8 [83.7, 87.7] | 99.2 [97.9, 100.0] | 67.7 [58.2, 77.2] |
| ViT-B from scratch | normal | 19.1 [16.6, 21.8] | 42.3 [31.7, 53.0] | 10.1 [4.9, 16.2] |
| ViT-B from scratch | shuffle | 16.7 [14.2, 19.2] | 35.6 [26.1, 45.8] | 10.4 [4.9, 16.8] |
| ViT-B from scratch | reverse | 18.7 [16.1, 21.3] | 41.8 [31.2, 52.4] | 10.1 [4.9, 16.2] |
| ViT-B from scratch | static | 7.3 [5.4, 9.3] | 20.5 [12.1, 30.0] | 5.9 [1.8, 11.0] |
| VideoMAE K400, head only | normal | 72.8 [70.0, 75.6] | 88.7 [82.0, 94.6] | 72.2 [62.9, 81.3] |
| VideoMAE K400, head only | shuffle | 49.4 [46.2, 52.6] | 76.2 [68.5, 83.0] | 48.3 [37.9, 58.8] |
| VideoMAE K400, head only | reverse | 71.3 [68.4, 74.1] | 88.5 [81.7, 94.4] | 70.8 [61.1, 80.2] |
| VideoMAE K400, head only | static | 34.0 [30.8, 37.2] | 47.9 [36.7, 59.0] | 33.1 [23.6, 42.9] |
| VideoMAE UCF, fine-tuned | normal | 74.9 [72.1, 77.5] | 95.4 [91.9, 98.3] | 72.2 [62.6, 81.1] |
| VideoMAE UCF, fine-tuned | shuffle | 65.1 [62.2, 68.0] | 93.6 [89.7, 96.8] | 62.6 [53.4, 71.9] |
| VideoMAE UCF, fine-tuned | reverse | 72.9 [70.1, 75.7] | 94.9 [91.2, 97.9] | 71.3 [61.8, 80.4] |
| VideoMAE UCF, fine-tuned | static | 19.1 [16.2, 22.1] | 40.5 [29.6, 51.3] | 6.2 [1.2, 12.7] |
| VideoMAE UCF, fine-tuned, 4x LR | normal | 85.0 [82.8, 87.2] | 93.6 [89.4, 97.1] | 84.6 [76.3, 91.5] |
| VideoMAE UCF, fine-tuned, 4x LR | shuffle | 76.9 [74.4, 79.5] | 93.8 [89.7, 97.3] | 80.1 [71.4, 87.5] |
| VideoMAE UCF, fine-tuned, 4x LR | reverse | 83.0 [80.7, 85.3] | 93.8 [89.8, 97.2] | 82.3 [73.3, 89.9] |
| VideoMAE UCF, fine-tuned, 4x LR | static | 25.4 [22.3, 28.6] | 44.1 [32.8, 55.1] | 15.7 [7.9, 24.4] |
| VideoMAE K400, fine-tuned | normal | 81.7 [79.3, 84.0] | 96.9 [93.7, 99.3] | 80.1 [72.1, 87.5] |
| VideoMAE K400, fine-tuned | shuffle | 65.5 [62.2, 68.6] | 93.1 [88.3, 97.0] | 62.9 [53.2, 73.0] |
| VideoMAE K400, fine-tuned | reverse | 80.8 [78.3, 83.2] | 97.2 [94.2, 99.5] | 79.8 [71.6, 87.3] |
| VideoMAE K400, fine-tuned | static | 22.2 [19.2, 25.2] | 51.0 [39.5, 62.1] | 6.2 [1.7, 11.9] |
| VideoMAE K400, fine-tuned, 4x LR | normal | 93.4 [92.1, 94.8] | 96.9 [93.8, 99.2] | 92.4 [86.9, 96.8] |
| VideoMAE K400, fine-tuned, 4x LR | shuffle | 82.7 [80.4, 84.9] | 92.8 [87.7, 97.2] | 87.9 [80.9, 93.9] |
| VideoMAE K400, fine-tuned, 4x LR | reverse | 92.3 [90.7, 93.8] | 96.7 [93.4, 99.2] | 93.5 [88.1, 97.8] |
| VideoMAE K400, fine-tuned, 4x LR | static | 33.3 [30.1, 36.5] | 56.9 [45.5, 68.2] | 26.4 [16.9, 36.7] |
| VideoMAE UCF, authors' weights | normal | 91.1 [89.4, 92.8] | 94.9 [90.8, 98.1] | 91.0 [84.4, 96.5] |
| VideoMAE UCF, authors' weights | shuffle | 83.1 [80.9, 85.2] | 93.8 [89.7, 97.3] | 87.1 [80.3, 92.9] |
| VideoMAE UCF, authors' weights | reverse | 89.1 [87.2, 91.0] | 95.4 [91.6, 98.5] | 91.0 [84.3, 96.5] |
| VideoMAE UCF, authors' weights | static | 26.0 [23.0, 29.1] | 41.8 [30.5, 52.6] | 18.5 [10.4, 27.7] |
