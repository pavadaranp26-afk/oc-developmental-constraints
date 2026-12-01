# Object-centric learning with developmental constraints

Course project: does training an unsupervised object-centric model on blurred / greyscale video, as infants see it,
improve object segmentation?

## Phase 1: Task 1 - STEVE running with the authors' code (64x64)

Algorithm: **STEVE** (Singh, Wu & Ahn, NeurIPS 2022), using the authors' official code
(<https://github.com/singhgautam/steve>), 64x64 input, trained and tested on **MOVi-A**, one of the datasets provided
by the authors' repository. Metric: **FG-ARI**.

STEVE is used in the mode the assignment asks for: slots are initialised randomly (sampled from a learned Gaussian, no
conditioning), and the training target is the RGB frame (through the dVAE tokens); no optical flow is used.

### Result

| Dataset | Input | Training | Evaluation | FG-ARI (x100) |
|---|---|---|---|---|
| MOVi-A | 64x64 | 34 epochs (about 37k steps), best checkpoint at epoch 34 | 249 validation videos with masks, 6-frame clips | **48.6** |

* FG-ARI is the authors' video FG-ARI, multiplied by 100 as in their evaluation script (`eval_fgari_video.py`), so
  48.6 means an ARI of 0.486. Chance level is about 0.
* It comes from one trained model and one random slot initialisation, so there is no standard deviation to report.
  The running mean over the 41 evaluation batches (984 clips) ended at 48.645; it varied between 46 and 52 over the
  first batches and settled at about 48.5.
* The run was planned for 46 epochs but stopped during epoch 35 (see [Notes on the run](#notes-on-the-run)). The
  evaluated model is the best-validation-loss checkpoint, from epoch 34.

Sample segmentations from the final model are in the output of the last cell of
`kaggle_notebooks/Phase1.ipynb` (rows: input / ground truth / STEVE slots). The slots follow the objects, the
background mostly goes to one slot, and some clips show over-fragmented objects.

### Files

| File | Purpose |
|---|---|
| `steve.py`, `dvae.py`, `transformer.py`, `utils.py` | STEVE model (authors') |
| `train.py` | training script (authors', epoch-based) |
| `data.py` | dataset classes (authors') |
| `download_movi.py` | downloads a MOVi dataset, frames only, for training (authors') |
| `download_movi_with_masks.py` | downloads a MOVi dataset with ground-truth masks, for FG-ARI (authors') |
| `ari.py`, `eval_fgari_video.py` | video FG-ARI evaluation (authors') |
| `visualize_masks.py` | saves input / ground-truth / predicted slot masks and prints slot usage (**not** the authors' code) |
| `kaggle_notebooks/Phase1.ipynb` | the Kaggle notebook of the run reported above, with its outputs |

All files marked "authors'" are copied without changes (see [Provenance](#provenance)).

### How to reproduce

```bash
pip install -r requirements.txt

# 1. Data: training videos (frames only) and evaluation videos (frames + masks).
python download_movi.py            --out_path data/      --level a --split train      --image_size 128
python download_movi_with_masks.py --out_path eval_data/ --level a --split validation --image_size 128

# 2. Train at 64x64 with the paper's 64x64 architecture
python train.py --data_path 'data/*' --image_size 64 --epochs 46 --log_path logs/ \
    --num_decoder_blocks 4 --cnn_hidden_size 32 \
    --lr_warmup_steps 7500 --tau_steps 7500 --lr_half_life 62500

# 3. Evaluate FG-ARI (best_model.pt is written under logs/<timestamp>/)
python eval_fgari_video.py --image_size 64 --num_decoder_blocks 4 --cnn_hidden_size 32 \
    --data_path 'eval_data/*' --trained_model_paths logs/<timestamp>/best_model.pt

# 4. (optional) slot masks next to the ground truth
python visualize_masks.py --checkpoint logs/<timestamp>/best_model.pt \
    --num_decoder_blocks 4 --cnn_hidden_size 32 --data_path 'eval_data/*'
```

The evaluation and visualisation commands need the same `--num_decoder_blocks` and `--cnn_hidden_size` as training,
otherwise the checkpoint does not load.

* **Input size.** `--image_size 64` selects the 64x64 version of the model (encoder stride 1). The paper uses different
  architecture sizes for 64x64 and 128x128 inputs (Table 5 and Table 2 of the paper: 4 decoder blocks and 32 CNN
  channels at 64x64, 8 and 64 at 128x128), but the code's defaults are the 128x128 values, so the two flags above are
  needed to get the paper's 64x64 model.
* **MOVi-A has no native 64x64 version.** `gs://kubric-public/tfds/movi_a/64x64` does not exist, so the frames are
  downloaded at 128x128 and the data loader resizes them to 64x64 before the model sees them.
* **Interrupting the download.** The download scripts save one folder per video as they go. They were stopped with
  `timeout` (900 s for training, 240 s for evaluation). The last folder is probably half-written, so it was deleted
  (see the notebook).
* **Resuming.** Checkpoints go to `logs/<timestamp>/checkpoint.pt.tar`; resume by passing
  `--checkpoint_path logs/<timestamp>/checkpoint.pt.tar`. A resumed run writes into a new timestamped folder.
* `tensorflow` / `tensorflow-datasets` are only needed by the two download scripts.

### Training configuration

| | Value used |
|---|---|
| Input size | 64x64 (frames resized from the 128x128 download) |
| Architecture | paper's 64x64 setting: 4 decoder blocks, 32 CNN channels; slot size 192, 15 slots, 2 slot-attention iterations |
| Training data | 4,708 MOVi-A training videos downloaded (24 frames each); the authors' loader uses the first 70% (3,295 videos) for training and the next 15% for validation |
| Evaluation data | 249 MOVi-A validation videos with masks, 6-frame clips |
| Batch size / episode length | 24 / 3 frames (default) |
| Learning rates (dVAE / encoder / decoder) | 3e-4 / 1e-4 / 3e-4 (default), gradient-norm clip 0.05 |
| LR warm-up / half-life | 7,500 / 62,500 steps (the paper's 30,000 / 250,000 scaled to a quarter) |
| Gumbel temperature | 1.0 to 0.1 over 7,500 steps (the paper's 30,000, scaled to a quarter) |
| Planned length | 46 epochs of 1,098 steps (about 50k steps; the paper trains 200k) |
| Completed | 34 full epochs (about 37k steps) |
| Hardware | Kaggle, Tesla T4 GPU(s); the cell took 5 h 24 min |
| Seed | 0 (default) |

This is a reduced budget compared with the authors' setup (200k steps on larger datasets, about two days per the paper),
as the assignment allows.

### Notes on the run

* **Interrupted during epoch 35.** The log shows epoch 35 slowing down to about 3 s per step, and then no output until
  `IOStream.flush timed out`; the training cell ended at 5 h 24 min. I do not know the cause. The checkpoint
  evaluated is the best-validation-loss one (epoch 34, validation loss 180.96). The validation loss is noisy from
  epoch to epoch (182.7 at epoch 29, 207.6 at epoch 33).
* **Checks on the evaluation.** Feeding the ground-truth masks to `evaluate_ari` as if they were predictions gives
  100.0 on 90 evaluation videos.

## Phase 2: Task 2.a - STEVE on DAVIS 2017 (64x64)

STEVE (authors' model code) trained and tested on DAVIS 2017, 64x64 input, with FG-ARI and mBO on the test videos.

### Test setup

The 90 videos of the unsupervised 480p train/validation set are split at random by video (seed 0, list in
`split.json` written by `prepare_davis.py`):

| Part | Videos | Frames | Use |
|---|---|---|---|
| train | 64 | 4,410 | training (all overlapping 3-frame clips: 4,282) |
| val | 8 | 600 | validation loss, selection of the best checkpoint |
| test | 18 | 1,198 | FG-ARI and mBO |

Test videos: blackswan, breakdance, breakdance-flare, car-turn, color-run, dog-agility, dogs-jump, drift-turn,
flamingo, judo, kite-surf, koala, mallard-fly, miami-surf, parkour, rallye, soccerball, walking.

Evaluation: non-overlapping 6-frame clips (193 clips), pixels assigned to their arg-max slot, scores computed per clip
over the whole clip and averaged. FG-ARI uses the authors' `ari.py` on the foreground pixels; mBO is the mean over
ground-truth objects of the best IoU with a slot mask. Both are multiplied by 100. The evaluation was repeated 5 times
with different random slot initialisations.

### Results (test videos)

| Dataset | Input | Checkpoint | FG-ARI (x100) | mBO (x100) |
|---|---|---|---|---|
| DAVIS 2017 | 64x64 | best validation loss (step 8,000 of 40,000) | **6.83** | **25.79** |

Std over the 5 evaluations: 0.08 (FG-ARI), 0.17 (mBO). Std over the 18 test videos: 13.19 (FG-ARI), 9.40 (mBO).

### Sample segmentations

![DAVIS test samples](results/davis_test_samples.png)

Columns: clips from 8 test videos (blackswan, breakdance-flare, dog-agility, drift-turn, kite-surf, mallard-fly,
rallye, walking). Rows: input frame, ground-truth objects, STEVE slots (colours arbitrary).

### Notes on the result

* The slots mostly split the scene into large regions of similar colour and texture (water, grass, road). The objects
  are separated only partly: in most clips an object is merged with part of the background or cut across several
  slots, and small objects are not separated cleanly.
* FG-ARI is low because it penalises an object that is split across several slots or merged with the background,
  which is what happens in most clips; mBO only takes the best-matching slot of each object, so it is higher (25.79).
  The likely reasons are the small training set (64 videos, 4,410 frames), the low 64x64 resolution and the
  real-world content (camera motion, varied scenes), which is harder than the synthetic MOVi-A of Phase 1 (FG-ARI 48.6).
* The scores vary a lot between videos (std over videos larger than the FG-ARI itself); with 18 test videos the result
  depends on which videos are in the test set.
* The validation loss was lowest at step 8,000 (777.0) and rose to about 920 by step 40,000 while the training loss
  kept falling (about 860 to 370), so the model overfits the 64 training videos. The checkpoint from step 8,000 is
  the one evaluated. The FG-ARI on the 8 validation videos was about 11-14 throughout the run.

### Training configuration

| | Value |
|---|---|
| Model | 64x64 setting of the paper: 4 decoder blocks, 32 CNN channels, slot size 192, 15 slots, 2 slot-attention iterations |
| Batch size / episode length | 24 / 3 frames |
| Learning rates (dVAE / encoder / decoder) | 3e-4 / 1e-4 / 3e-4, gradient-norm clip 0.05 |
| Steps | 40,000 (paper: 200k) |
| LR warm-up / half-life | 6,000 / 50,000 steps (paper: 30,000 / 250,000) |
| Gumbel temperature | 1.0 to 0.1 over 6,000 steps (paper: 30,000) |
| Validation | every 2,000 steps on the 8 validation videos |
| Seed | 0 |
| Hardware / time | Kaggle, 2x Tesla T4, about 0.4 s per step |

The run is `kaggle_notebooks/Phase2a.ipynb`.

### How to run

```bash
pip install -r requirements.txt
# DAVIS-2017-Unsupervised-trainval-480p.zip extracted to DAVIS/
python prepare_davis.py --root DAVIS --out data/davis64
python train_davis.py --max_steps 40000 --out_dir runs/steve_davis64
python eval_davis.py --checkpoint runs/steve_davis64/best_model.pt --split test --repeats 5
```

`eval_davis.py` prints FG-ARI and mBO and writes `results_test.json` (with per-video scores) and `samples_test.png`
next to the checkpoint.

### Phase 2 files

| File | Purpose |
|---|---|
| `prepare_davis.py` | 64x64 data and the random video split |
| `davis_data.py`, `davis_metrics.py` | clip dataset; FG-ARI and mBO |
| `train_davis.py` | training (step-based version of the authors' `train.py`, with checkpoint resume) |
| `eval_davis.py` | test evaluation and sample images |
| `kaggle_notebooks/Phase2a.ipynb` | Kaggle notebook of the reported run |
| `results/davis_test_samples.png` | sample segmentations |

## Provenance

The code is copied unmodified from <https://github.com/singhgautam/steve> (MIT licence, see `LICENSE`):
`steve.py`, `dvae.py`, `transformer.py`, `utils.py`, `train.py`, `download_movi.py` from `master`
(commit `b8de3e6`); `ari.py`, `eval_fgari_video.py`, `download_movi_with_masks.py`, `data.py` from the `evaluate`
branch (commit `0ed1254`). `visualize_masks.py` and the Phase 2 files listed above are new.

```
@inproceedings{singh2022simple,
  title={Simple Unsupervised Object-Centric Learning for Complex and Naturalistic Videos},
  author={Gautam Singh and Yi-Fu Wu and Sungjin Ahn},
  booktitle={Advances in Neural Information Processing Systems},
  year={2022}
}
```
