# VideoMAE on UCF101: a reproducibility study

IF5152 individual project, **track V2 (Video Transformers)**.
Paper: Tong et al., *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*, NeurIPS 2022.

| Setting (ViT-B, 16 frames, UCF101 split 1, top-1 %) | Paper | Ours, paper's LR scaling | Ours, 4x LR |
|---|---|---|---|
| Authors' fine-tuned checkpoint, evaluation only | 91.3 | 91.1 | |
| Pretrained on Kinetics-400, fine-tuned (Table 4) | 96.1 | 81.7 | **93.4** |
| Pretrained on UCF101, fine-tuned (Table 2) | 91.3 | 74.9 | **85.0** |
| From scratch (Table 2) | 51.4 | 19.1 | |
| CLIP ViT-B/16, zero-shot / linear probe | | 73.1 / 90.2 | |

We fine-tune for 20 epochs on one A100; the paper uses 100 epochs on 8 GPUs. Full analysis: [`report.pdf`](report.pdf) (IEEE format; source: [`report.tex`](report.tex), build with `tectonic report.tex`).

## Reproduce

Run the notebooks in Colab. They download the data and weights and write to Google Drive.

1. `notebooks/videomae_ucf101.ipynb` (A100, High-RAM, about 5 hours): all first runs, CLIP baselines, A100 profiling.
2. `notebooks/followup_lr_budget.ipynb` (A100, High-RAM, about 3 hours): the two runs with 4x learning rate.
3. `notebooks/profile_t4.ipynb` (T4, about 10 minutes): pretraining cost on a 16 GB card.

Individual steps:

```bash
pip install -r requirements.txt
python tests/test_model.py    # parity and sampling checks, no data needed
python src/train.py --name k400_full_lr4x --init model.safetensors --lr 2e-3 --epochs 20 --videos UCF-101 --splits ucfTrainTestlist
python src/evaluate.py --ckpt checkpoints/k400_full_lr4x.pt --tag k400_full_lr4x --perturb normal shuffle reverse static --videos UCF-101 --splits ucfTrainTestlist
python src/clip_baseline.py --videos UCF-101 --splits ucfTrainTestlist
python src/profile_cost.py --cap-gb 16
python src/analyze.py          # tables and figures, no GPU needed
```

`model.safetensors` is the encoder from Hugging Face `MCG-NJU/videomae-base`. Data, weights and checkpoints are not committed. Seeds are fixed to 0.

## Layout

| Path | Content |
|---|---|
| `src/videomae.py` | Model, checkpoint loading, layer-wise LR decay |
| `src/data.py` | Official split and sampling, augmentation, temporal perturbations, class groups |
| `src/train.py`, `src/evaluate.py` | Fine-tuning and 5 x 3 view evaluation |
| `src/clip_baseline.py` | CLIP zero-shot and linear probe |
| `src/profile_cost.py` | VRAM and time of pretraining, 16 GB cap |
| `src/analyze.py` | Tables and figures from saved predictions |
| `src/failure_cases.py` | Frame strips of the most frequent errors |
| `results/` | Metrics, per-video predictions, logs, tables and figures |
| `docs/ai_audit_log.md` | Notes for the AI usage audit |
