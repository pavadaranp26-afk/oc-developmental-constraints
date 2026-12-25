"""Build the 64x64 CO3D (v2) data set for Task 2.b without downloading whole categories.

* Categories: the 50+ CO3D categories sorted alphabetically; `--group first` = the first 10, `--group second` = the
  second 10 (use `first` for an odd index number, `second` for an even one).
* Per category, `--num_instances` (100) videos are chosen at random (seed) from all videos of the category. The first
  `--num_train` (80) of them are for training and validation (the last `--num_val` (8) of these 80 are the validation
  videos), the remaining 20 are the test videos.
* CO3D categories are stored as ~20 GB zip parts. Only the zip directories are read, then only the needed frames and
  foreground masks are fetched with HTTP range requests (co3d_remote.py): every `--frame_stride`-th frame, at most
  `--max_frames` per video, resized to 64x64 (frames bicubic, masks nearest; mask value 1 = the CO3D foreground object).
* A category that is finished is cached in `<out>/cache/<category>.npz`, so an interrupted run can be repeated.

Output: <out>/{train,val,test}.npz with the same arrays as prepare_davis.py (frames, masks, seq_ids, seq_names) and
<out>/split.json (categories and the video lists).

    python prepare_co3d.py --group second --out data/co3d64
    python prepare_co3d.py --categories bowl --num_instances 10 --num_train 8 --num_val 1 --out data/co3d_smoke
"""
import argparse
import io
import json
import os
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from co3d_remote import fetch_member, list_members

LINKS_URL = 'https://raw.githubusercontent.com/facebookresearch/co3d/main/co3d/links.json'

parser = argparse.ArgumentParser()
parser.add_argument('--out', default='data/co3d64')
parser.add_argument('--group', default=None, choices=['first', 'second'], help='first / second 10 categories (alphabetical)')
parser.add_argument('--categories', default=None, help='comma-separated list, instead of --group')
parser.add_argument('--num_instances', type=int, default=100)
parser.add_argument('--num_train', type=int, default=80, help='of the instances: first N for training + validation')
parser.add_argument('--num_val', type=int, default=8, help='of those, the last N are validation videos')
parser.add_argument('--frame_stride', type=int, default=4)
parser.add_argument('--max_frames', type=int, default=48)
parser.add_argument('--min_frames', type=int, default=12, help='videos with fewer (subsampled) frames are not used')
parser.add_argument('--size', type=int, default=64)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--workers', type=int, default=16)
parser.add_argument('--dry_run', action='store_true', help='only list and select the videos, fetch no frames')
args = parser.parse_args()
assert (args.group is None) != (args.categories is None), 'give exactly one of --group / --categories'

with urllib.request.urlopen(LINKS_URL, timeout=60) as r:
    links = json.load(r)['full']
all_categories = sorted(c for c in links if c.upper() != 'METADATA')
if args.categories:
    categories = args.categories.split(',')
    assert all(c in links for c in categories), f'unknown category in {categories}'
else:
    categories = all_categories[:10] if args.group == 'first' else all_categories[10:20]
print(f'{len(all_categories)} categories in CO3D; using {categories}', flush=True)

cache_dir = os.path.join(args.out, 'cache')
os.makedirs(cache_dir, exist_ok=True)


def index_category(cat):
    """{video: {'url': part url, 'frames': {stem: (image entry, mask entry)}}} over all parts of the category."""
    parts = [u for u in links[cat] if not u.endswith('_000.zip')]   # part 000 only holds the metadata
    with ThreadPoolExecutor(min(4, len(parts))) as ex:
        listings = list(ex.map(list_members, parts))
    videos = {}
    for url, members in zip(parts, listings):
        for entry in members:
            _, seq, kind, fn = entry[0].split('/')
            v = videos.setdefault(seq, {'url': url, 'images': {}, 'masks': {}})
            v[kind][os.path.splitext(fn)[0]] = entry
    out = {}
    for seq, v in videos.items():
        stems = sorted(set(v['images']) & set(v['masks']))[::args.frame_stride][:args.max_frames]
        if len(stems) >= args.min_frames:
            out[seq] = {'url': v['url'], 'frames': [(v['images'][s], v['masks'][s]) for s in stems]}
    return out


def decode(url, img_entry, mask_entry):
    import numpy as np
    from PIL import Image
    im = Image.open(io.BytesIO(fetch_member(url, img_entry))).convert('RGB')
    mk = Image.open(io.BytesIO(fetch_member(url, mask_entry))).convert('L')
    S = args.size
    return (np.asarray(im.resize((S, S), Image.BICUBIC)),
            (np.asarray(mk.resize((S, S), Image.NEAREST)) > 127).astype(np.uint8))


selection = {}
for cat in categories:
    cache_path = os.path.join(cache_dir, f'{cat}.npz')
    print(f'--- {cat}', flush=True)
    videos = index_category(cat)
    names = sorted(videos)
    rng = random.Random(f'{args.seed}-{cat}')
    chosen = rng.sample(names, min(args.num_instances, len(names)))        # random order = the "first 80 / rest" order
    n_val = min(args.num_val, args.num_train)
    split = {'train': chosen[:args.num_train - n_val],
             'val': chosen[args.num_train - n_val:args.num_train],
             'test': chosen[args.num_train:]}
    selection[cat] = split
    print(f'{len(names)} usable videos; chosen {len(chosen)}: ' + ', '.join(f'{k} {len(v)}' for k, v in split.items()), flush=True)
    if args.dry_run or os.path.isfile(cache_path):
        continue

    import numpy as np
    tasks, owner = [], []
    for k, seqs in split.items():
        for seq in seqs:
            for img_e, mask_e in videos[seq]['frames']:
                tasks.append((videos[seq]['url'], img_e, mask_e))
                owner.append((k, seq))
    with ThreadPoolExecutor(args.workers) as ex:
        decoded = list(ex.map(lambda t: decode(*t), tasks))
    order = [(k, s) for k in split for s in split[k]]
    seq_index = {ks: i for i, ks in enumerate(order)}
    np.savez_compressed(
        cache_path,
        frames=np.stack([d[0] for d in decoded]).astype(np.uint8),
        masks=np.stack([d[1] for d in decoded]).astype(np.uint8),
        seq_ids=np.asarray([seq_index[o] for o in owner], dtype=np.int32),
        seq_names=np.asarray([f'{cat}/{s}' for _, s in order]),
        seq_split=np.asarray([k for k, _ in order]))
    print(f'{cat}: {len(decoded)} frames cached', flush=True)

with open(os.path.join(args.out, 'split.json'), 'w') as f:
    json.dump({'seed': args.seed, 'categories': categories, 'args': vars(args), 'videos': selection}, f, indent=1)
if args.dry_run:
    raise SystemExit

import numpy as np
for part in ['train', 'val', 'test']:
    frames, masks, seq_ids, names = [], [], [], []
    for cat in categories:
        d = np.load(os.path.join(cache_dir, f'{cat}.npz'))
        c_frames, c_masks, c_ids, c_names, c_split = d['frames'], d['masks'], d['seq_ids'], d['seq_names'], d['seq_split']
        for local_id in np.where(c_split == part)[0]:
            sel = c_ids == local_id
            frames.append(c_frames[sel])
            masks.append(c_masks[sel])
            seq_ids.append(np.full(sel.sum(), len(names), dtype=np.int32))
            names.append(str(c_names[local_id]))
    out_path = os.path.join(args.out, f'{part}.npz')
    np.savez_compressed(out_path, frames=np.concatenate(frames), masks=np.concatenate(masks),
                        seq_ids=np.concatenate(seq_ids), seq_names=np.asarray(names))
    print(f'{part}: {len(names)} videos, {sum(len(f) for f in frames)} frames -> {out_path}')
