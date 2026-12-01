"""Pre-process DAVIS 2017 (unsupervised, 480p) into 64x64 .npz files with a random 80/20 split by video.

The 90 videos of the unsupervised train/val package (60 train + 30 val) are pooled and split at random, by video:
    20%  (18 videos)  -> test.npz
    80%  (72 videos)  -> training and validation: 8 videos -> val.npz, the other 64 -> train.npz
The split is made with a fixed seed and written to split.json. Each .npz holds
    frames    uint8 (N, S, S, 3)   RGB frames resized to SxS (bicubic, as the STEVE data loader does)
    masks     uint8 (N, S, S)      ground-truth object ids (0 = background), nearest-neighbour resized
    seq_ids   int32 (N,)           index (into seq_names) of the video each frame belongs to
    seq_names str   (num_videos,)
Frames of one video are in temporal order.

    python prepare_davis.py --root /path/to/DAVIS --out data/davis64
    python prepare_davis.py --zip DAVIS-2017-Unsupervised-trainval-480p.zip --out data/davis64
"""
import argparse
import json
import os
import tempfile
import zipfile

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--zip', default=None, help='DAVIS-2017-Unsupervised-trainval-480p.zip')
parser.add_argument('--root', default=None, help='extracted DAVIS folder (alternative to --zip)')
parser.add_argument('--out', default='data/davis64')
parser.add_argument('--size', type=int, default=64)
parser.add_argument('--resolution', default='480p')
parser.add_argument('--seed', type=int, default=0, help='seed of the random video split')
parser.add_argument('--test_frac', type=float, default=0.2)
parser.add_argument('--num_val', type=int, default=8, help='videos taken out of the 80%% for validation')
args = parser.parse_args()

assert (args.zip is None) != (args.root is None), 'give exactly one of --zip / --root'

tmp = None
root = args.root
if args.zip is not None:
    tmp = tempfile.TemporaryDirectory()
    print(f'extracting {args.zip} ...')
    with zipfile.ZipFile(args.zip) as z:
        z.extractall(tmp.name)
    root = os.path.join(tmp.name, 'DAVIS')

img_dir = os.path.join(root, 'JPEGImages', args.resolution)
ann_dir = os.path.join(root, 'Annotations_unsupervised', args.resolution)
assert os.path.isdir(img_dir), f'missing {img_dir}'
assert os.path.isdir(ann_dir), f'missing {ann_dir}: use the *Unsupervised* train/val package'

# ---- random split by video
seqs = []
for s in ['train', 'val']:
    with open(os.path.join(root, 'ImageSets', '2017', f'{s}.txt')) as f:
        seqs += [l.strip() for l in f if l.strip()]
seqs = sorted(set(seqs))
rng = np.random.RandomState(args.seed)
perm = [seqs[i] for i in rng.permutation(len(seqs))]
n_test = int(round(args.test_frac * len(seqs)))
split = {'test': sorted(perm[:n_test]),
         'val': sorted(perm[n_test:n_test + args.num_val]),
         'train': sorted(perm[n_test + args.num_val:])}
print({k: len(v) for k, v in split.items()}, 'videos')

os.makedirs(args.out, exist_ok=True)
with open(os.path.join(args.out, 'split.json'), 'w') as f:
    json.dump({'seed': args.seed, **split}, f, indent=1)

# ---- write one .npz per part
for part, names in split.items():
    frames, masks, seq_ids = [], [], []
    for sid, seq in enumerate(names):
        for n in sorted(os.listdir(os.path.join(img_dir, seq))):
            im = Image.open(os.path.join(img_dir, seq, n)).convert('RGB')
            frames.append(np.asarray(im.resize((args.size, args.size), Image.BICUBIC)))
            ann = Image.open(os.path.join(ann_dir, seq, n.replace('.jpg', '.png')))  # palette image: value = object id
            masks.append(np.asarray(ann.resize((args.size, args.size), Image.NEAREST)))
            seq_ids.append(sid)
    frames, masks = np.stack(frames).astype(np.uint8), np.stack(masks).astype(np.uint8)
    out_path = os.path.join(args.out, f'{part}.npz')
    np.savez_compressed(out_path, frames=frames, masks=masks,
                        seq_ids=np.asarray(seq_ids, dtype=np.int32), seq_names=np.asarray(names))
    print(f'{part}: {len(names)} videos, {len(frames)} frames -> {out_path}')

if tmp is not None:
    tmp.cleanup()
