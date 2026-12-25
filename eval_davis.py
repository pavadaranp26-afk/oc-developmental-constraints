"""Evaluate a trained STEVE on a part of the DAVIS split (default: the held-out test videos): FG-ARI and mBO.

    python eval_davis.py --checkpoint runs/steve_davis64/best_model.pt --split test

Clips of 6 consecutive frames (as in STEVE's evaluation), non-overlapping, never crossing videos; every pixel goes to
its arg-max slot; scores are per clip (see davis_metrics.py) and averaged over all clips with a foreground object.
Slots are initialised randomly, so the whole evaluation is repeated `--repeats` times and the mean / std over the
repeats are reported. Per-video scores and a figure of sample segmentations are written next to the checkpoint.
(Not part of the authors' code.)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as vutils
from torch.utils.data import DataLoader

from steve import STEVE
from davis_data import DavisClips
from davis_metrics import clip_scores
from visual_diet import Diet

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required=True, help='state dict (best_model.pt / last_model.pt)')
parser.add_argument('--data_path', default='data/davis64')
parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
parser.add_argument('--batch_size', type=int, default=24)
parser.add_argument('--ep_len', type=int, default=6)
parser.add_argument('--repeats', type=int, default=5)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--num_samples', type=int, default=8, help='sample clips (from different videos) to draw')
parser.add_argument('--out_dir', default=None, help='default: folder of the checkpoint')
parser.add_argument('--blur_sigma', type=float, default=0.0, help='test videos are blurred with this Gaussian sigma (pixels)')
parser.add_argument('--greyscale', action='store_true', help='test videos are converted to greyscale')
parser.add_argument('--tag', default='', help='suffix of the output files, e.g. _blur')

# model arguments: the paper's 64x64 setting, same as train_davis.py
parser.add_argument('--image_size', type=int, default=64)
parser.add_argument('--img_channels', type=int, default=3)
parser.add_argument('--num_iterations', type=int, default=2)
parser.add_argument('--num_slots', type=int, default=15)
parser.add_argument('--cnn_hidden_size', type=int, default=32)
parser.add_argument('--slot_size', type=int, default=192)
parser.add_argument('--mlp_hidden_size', type=int, default=192)
parser.add_argument('--num_predictor_blocks', type=int, default=1)
parser.add_argument('--num_predictor_heads', type=int, default=4)
parser.add_argument('--predictor_dropout', type=int, default=0.0)
parser.add_argument('--vocab_size', type=int, default=4096)
parser.add_argument('--num_decoder_blocks', type=int, default=4)
parser.add_argument('--num_decoder_heads', type=int, default=4)
parser.add_argument('--d_model', type=int, default=192)
parser.add_argument('--dropout', type=int, default=0.1)
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
diet = Diet(args.blur_sigma, args.greyscale)
print('test videos:', diet)
out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.checkpoint))
os.makedirs(out_dir, exist_ok=True)

model = STEVE(args)
model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
model = model.to(device).eval()

dataset = DavisClips(os.path.join(args.data_path, f'{args.split}.npz'), ep_len=args.ep_len, with_masks=True)
loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
clip_seq = np.asarray(dataset.clip_seq)
print(f'{args.split}: {len(dataset.seq_names)} videos, {len(dataset)} clips of {args.ep_len} frames')

per_repeat = []                                           # (fg_ari, mbo) of every repeat
video_scores = [[] for _ in dataset.seq_names]            # per video: list of (fg_ari, mbo) over clips and repeats
with torch.no_grad():
    for r in range(args.repeats):
        torch.manual_seed(args.seed + r)
        scores, i = [], 0
        for video, gt in loader:
            _, _, attn = model.encode(diet(video.to(device)))   # B, T, K, 1, H, W
            pred = attn[:, :, :, 0].cpu().numpy()
            for b in range(len(video)):
                s = clip_scores(gt[b].numpy(), pred[b])
                if s is not None:
                    scores.append(s)
                    video_scores[clip_seq[i + b]].append(s)
            i += len(video)
        scores = 100 * np.asarray(scores)
        per_repeat.append(scores.mean(axis=0))
        print(f'repeat {r}: FG-ARI = {per_repeat[-1][0]:.2f}   mBO = {per_repeat[-1][1]:.2f}   ({len(scores)} clips)')

per_repeat = np.asarray(per_repeat)
per_video = {str(n): (100 * np.mean(v, axis=0)).tolist() for n, v in zip(dataset.seq_names, video_scores) if v}
pv = np.asarray(list(per_video.values()))
result = {
    'checkpoint': args.checkpoint, 'split': args.split, 'test_videos': str(diet), 'ep_len': args.ep_len, 'repeats': args.repeats,
    'num_videos': len(per_video), 'num_clips': len(scores),
    'fg_ari_mean': float(per_repeat[:, 0].mean()), 'fg_ari_std_over_repeats': float(per_repeat[:, 0].std()),
    'mbo_mean': float(per_repeat[:, 1].mean()), 'mbo_std_over_repeats': float(per_repeat[:, 1].std()),
    'fg_ari_std_over_videos': float(pv[:, 0].std()), 'mbo_std_over_videos': float(pv[:, 1].std()),
    'per_repeat_fg_ari_mbo': per_repeat.tolist(),
    'per_video_fg_ari_mbo': per_video,
}
print(f'\n{args.split}: FG-ARI = {result["fg_ari_mean"]:.2f} +- {result["fg_ari_std_over_repeats"]:.2f} (std over repeats), '
      f'{result["fg_ari_std_over_videos"]:.2f} (std over videos)')
print(f'{args.split}: mBO    = {result["mbo_mean"]:.2f} +- {result["mbo_std_over_repeats"]:.2f} (std over repeats), '
      f'{result["mbo_std_over_videos"]:.2f} (std over videos)')
with open(os.path.join(out_dir, f'results_{args.split}{args.tag}.json'), 'w') as f:
    json.dump(result, f, indent=1)

# ---------------------------------------------------------------- sample segmentations
# one clip (the middle one) from each of `num_samples` videos spread over the split; columns = clips,
# rows = input / ground truth / STEVE slots, for the first frame of the clip (colours of slots are arbitrary)
vids = np.unique(clip_seq)
vids = vids[np.linspace(0, len(vids) - 1, min(args.num_samples, len(vids))).round().astype(int)]
sel = [int(np.where(clip_seq == v)[0][len(np.where(clip_seq == v)[0]) // 2]) for v in vids]
video = diet(torch.stack([dataset[i][0] for i in sel]).to(device)).cpu()   # the frames the model sees
gt = torch.stack([dataset[i][1] for i in sel])
torch.manual_seed(args.seed)
with torch.no_grad():
    _, _, attn = model.encode(video.to(device))
pred = attn[:, :, :, 0].cpu().argmax(dim=2)               # N, T, H, W

g = torch.Generator().manual_seed(1)
palette = torch.rand(max(args.num_slots, 32) + 1, 3, generator=g)
palette[0] = 0.                                           # black = background


def up(x):
    return F.interpolate(x, scale_factor=3, mode='nearest')


def colorize(ids):
    return palette[ids].permute(0, 3, 1, 2)


rows = torch.cat([up(video[:, 0]), up(colorize(gt[:, 0])), up(colorize(pred[:, 0] + 1))])
path = os.path.join(out_dir, f'samples_{args.split}{args.tag}.png')
vutils.save_image(rows, path, nrow=len(sel), padding=2, pad_value=0.8)
print('saved', path, '(rows: input / ground truth / STEVE slots; videos:', ', '.join(str(dataset.seq_names[v]) for v in vids) + ')')
