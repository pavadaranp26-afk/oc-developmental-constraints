"""Diagnostic: save the slot masks of a trained STEVE next to the ground truth.

    python visualize_masks.py --checkpoint logs/<timestamp>/best_model.pt --data_path 'eval_data/*'

Writes masks.png with one column per clip (first frame of the clip) and three rows:
input / ground-truth objects / STEVE slot masks (arg-max slot per pixel).
Also prints, per clip, how many slots own at least 1% of the pixels and the share of the largest slot.
(Not part of the authors' code.)
"""
import argparse

import torch
import torchvision.utils as vutils
from torch.utils.data import DataLoader

from steve import STEVE
from data import GlobVideoDatasetWithMasks

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--data_path', default='eval_data/*')
parser.add_argument('--num_clips', type=int, default=8)
parser.add_argument('--out', default='masks.png')
parser.add_argument('--data_num_segs_per_frame', type=int, default=25)
parser.add_argument('--ep_len', type=int, default=6)

# model arguments: same defaults as the authors' train.py / eval_fgari_video.py
parser.add_argument('--image_size', type=int, default=64)
parser.add_argument('--img_channels', type=int, default=3)
parser.add_argument('--num_iterations', type=int, default=2)
parser.add_argument('--num_slots', type=int, default=15)
parser.add_argument('--cnn_hidden_size', type=int, default=64)
parser.add_argument('--slot_size', type=int, default=192)
parser.add_argument('--mlp_hidden_size', type=int, default=192)
parser.add_argument('--num_predictor_blocks', type=int, default=1)
parser.add_argument('--num_predictor_heads', type=int, default=4)
parser.add_argument('--predictor_dropout', type=int, default=0.0)
parser.add_argument('--vocab_size', type=int, default=4096)
parser.add_argument('--num_decoder_blocks', type=int, default=8)
parser.add_argument('--num_decoder_heads', type=int, default=4)
parser.add_argument('--d_model', type=int, default=192)
parser.add_argument('--dropout', type=int, default=0.1)
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = STEVE(args)
model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
model = model.to(device).eval()

ds = GlobVideoDatasetWithMasks(root=args.data_path, img_size=args.image_size,
                               num_segs=args.data_num_segs_per_frame, ep_len=args.ep_len,
                               img_glob='????????_image.png')
# take clips from different videos (every 4th clip = a new 24-frame video)
idx = [i * (len(ds) // args.num_clips) for i in range(args.num_clips)]
video = torch.stack([ds[i][0] for i in idx])
masks = torch.stack([ds[i][1] for i in idx])          # N, T, 25, 1, H, W

with torch.no_grad():
    _, _, attn = model.encode(video.to(device))        # N, T, K, 1, H, W
pred = attn[:, :, :, 0].cpu().argmax(dim=2)            # N, T, H, W   (slot index)
gt = masks[:, :, :, 0].argmax(dim=2)                   # N, T, H, W   (0 = background)

g = torch.Generator().manual_seed(1)
palette = torch.rand(max(args.num_slots, args.data_num_segs_per_frame) + 1, 3, generator=g)


def colorize(ids):                                      # (N, H, W) -> (N, 3, H, W)
    return palette[ids].permute(0, 3, 1, 2)


rows = torch.cat([video[:, 0], colorize(gt[:, 0]), colorize(pred[:, 0])])
vutils.save_image(rows, args.out, nrow=len(idx), padding=2, pad_value=0.8)
print('saved', args.out, '(rows: input / ground truth / STEVE slots)')

for n in range(len(idx)):
    share = torch.bincount(pred[n].flatten(), minlength=args.num_slots).float() / pred[n].numel()
    print(f'clip {n}: slots owning >=1% of pixels = {(share >= 0.01).sum().item():2d}/{args.num_slots}, '
          f'largest slot share = {share.max().item():.2f}, '
          f'ground-truth objects = {len(torch.unique(gt[n])) - 1}')
