# Object-centric learning with developmental constraints

Course project: does training an unsupervised object-centric model on blurred / greyscale video, as infants see it,
improve object segmentation?

## Phase 1: Task 1 - STEVE running with the authors' code (64x64)

Algorithm: **STEVE** (Singh, Wu & Ahn, NeurIPS 2022), using the authors' official code
(<https://github.com/singhgautam/steve>), 64x64 input, tested on a **MOVi** dataset (the datasets provided by the
authors' repository). Metric: **FG-ARI**.

**Status:** the code is in place, but the model has **not been trained or evaluated yet**, so the result below is
still empty. The scripts in this folder have not been run by me.

### Result

| Dataset | Input size | Training | FG-ARI (mean +- std) |
|---|---|---|---|
| MOVi-A (TBD: confirm level) | 64x64 | TBD (epochs / steps, number of videos) | TBD |

### Files

All of these are the authors' files, copied without changes (see [Provenance](#provenance)):

| File | Purpose |
|---|---|
| `steve.py`, `dvae.py`, `transformer.py`, `utils.py` | STEVE model |
| `train.py` | training script (original, epoch-based) |
| `data.py` | dataset classes (training clips, and clips with masks for evaluation) |
| `download_movi.py` | downloads a MOVi dataset (frames only, for training) |
| `download_movi_with_masks.py` | downloads a MOVi dataset with ground-truth masks (for FG-ARI) |
| `ari.py`, `eval_fgari_video.py` | video FG-ARI evaluation |

### How to reproduce

```bash
pip install -r requirements.txt

# 1. Data. Training videos (frames only) and evaluation videos (frames + masks).
python download_movi.py            --out_path data/      --level a --split train      --image_size 128
python download_movi_with_masks.py --out_path eval_data/ --level a --split validation --image_size 128

# 2. Train at 64x64
python train.py --data_path 'data/*' --image_size 64 --epochs <N> --log_path logs/

# 3. Evaluate FG-ARI (use the best_model.pt that training wrote under logs/<timestamp>/)
python eval_fgari_video.py --image_size 64 --data_path 'eval_data/*' \
    --trained_model_paths logs/<timestamp>/best_model.pt
```

Notes:

* `--level` selects MOVi-A..E. `--image_size` of the download scripts is the resolution of the stored TFDS version;
  the training and evaluation data loaders resize the frames to `--image_size 64`. I have not checked whether a 64x64
  TFDS version of every level exists; downloading at 128 and letting the loader resize works in any case.
* `download_movi.py` saves every video into its own folder as it goes, so it can be interrupted once enough videos
  are downloaded if the full dataset is too large for your storage or time limits.
* Training length is controlled by `--epochs`. One epoch has about `0.7 * N_videos * (T // 3) / batch_size` steps for
  `N_videos` downloaded videos of `T` frames each (the loader uses the first 70% of the video folders for training and
  chunks them into 3-frame episodes). If you train for fewer steps than the original 200k, scale
  `--lr_warmup_steps`, `--tau_steps` and `--lr_half_life` by the same factor.
* The evaluation script uses 6-frame clips, assigns every pixel to its arg-max slot, drops the background mask
  (index 0) and reports `100 * ARI`. Pass one model path for a single run; the script averages over all paths given.
* Training checkpoints go to `logs/<timestamp>/checkpoint.pt.tar`; to resume, pass
  `--checkpoint_path logs/<timestamp>/checkpoint.pt.tar`. A resumed run writes into a new timestamped folder.
* `tensorflow` / `tensorflow-datasets` are only needed by the two download scripts.

### Training configuration

To be filled in with the values actually used (the defaults are those of the authors' `train.py`):

| | Value |
|---|---|
| Input size | 64x64 |
| Batch size | 24 (default) |
| Epochs / total steps | TBD |
| LR (dVAE / encoder / decoder) | 3e-4 / 1e-4 / 3e-4 (default) |
| LR warm-up steps / half-life | 30000 / 250000 (default; scale if training is shortened) |
| Gumbel temperature | 1.0 -> 0.1 over `tau_steps` = 30000 (default) |
| Slots | 15 (default) |
| Seed | 0 (default) |

## Provenance

The code is copied unmodified from <https://github.com/singhgautam/steve> (MIT licence, see `LICENSE`):
`steve.py`, `dvae.py`, `transformer.py`, `utils.py`, `train.py`, `download_movi.py` from `master`
(commit `b8de3e6`); `ari.py`, `eval_fgari_video.py`, `download_movi_with_masks.py`, `data.py` from the `evaluate`
branch (commit `0ed1254`).

```
@inproceedings{singh2022simple,
  title={Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos},
  author={Gautam Singh and Yi-Fu Wu and Sungjin Ahn},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```
