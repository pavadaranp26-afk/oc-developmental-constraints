"""Train STEVE (Singh et al., 2022) on DAVIS 2017 at 64x64 (training part of the random 80/20 video split).

Model, loss, optimiser groups and LR / temperature schedules are those of the official STEVE `train.py`.
Differences (needed for a small dataset and for Kaggle/Colab session limits):
  * training is step-based (`--max_steps`) instead of epoch-based,
  * the latest state is checkpointed every `--ckpt_every` steps and training resumes automatically,
  * validation (label-free loss -> best-model selection) and FG-ARI monitoring every `--val_every` steps,
  * runs on CPU / 1 GPU / several GPUs (DataParallel, as in the original).
Defaults are the paper's 64x64 setting (4 decoder blocks, 32 CNN channels); the LR warm-up / half-life / temperature
schedules are the paper's scaled by 1/5 to match the 40k-step budget (paper: 200k steps).
"""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
import torchvision.utils as vutils
from torch.nn import DataParallel as DP
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from steve import STEVE
from utils import cosine_anneal, linear_warmup

from davis_data import DavisClips
from davis_metrics import clip_scores
from visual_diet import Diet

parser = argparse.ArgumentParser()

parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--batch_size', type=int, default=24)
parser.add_argument('--num_workers', type=int, default=2)
parser.add_argument('--image_size', type=int, default=64)
parser.add_argument('--img_channels', type=int, default=3)
parser.add_argument('--ep_len', type=int, default=3)
parser.add_argument('--train_stride', type=int, default=1, help='step between training clip starts (1 = all overlapping 3-frame windows)')

parser.add_argument('--data_path', default='data/davis64', help='folder with train.npz / val.npz / test.npz from prepare_davis.py')
parser.add_argument('--out_dir', default='runs/steve_davis64')

parser.add_argument('--lr_dvae', type=float, default=3e-4)
parser.add_argument('--lr_enc', type=float, default=1e-4)
parser.add_argument('--lr_dec', type=float, default=3e-4)
parser.add_argument('--lr_warmup_steps', type=int, default=6000)
parser.add_argument('--lr_half_life', type=int, default=50000)
parser.add_argument('--clip', type=float, default=0.05)
parser.add_argument('--max_steps', type=int, default=40000)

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

parser.add_argument('--tau_start', type=float, default=1.0)
parser.add_argument('--tau_final', type=float, default=0.1)
parser.add_argument('--tau_steps', type=int, default=6000)

parser.add_argument('--blur_sigma', type=float, default=0.0, help='Gaussian blur (sigma in pixels of the 64x64 frame) of all videos')
parser.add_argument('--greyscale', action='store_true', help='greyscale videos')
parser.add_argument('--curriculum_steps', type=int, default=0,
                    help='>0: finetuning curriculum, blur (and greyscale) are removed linearly over this many steps')
parser.add_argument('--init_checkpoint', default=None,
                    help='state dict to start from (finetuning); the step counter and the optimiser start fresh')

parser.add_argument('--hard', action='store_true')
parser.add_argument('--no_dp', action='store_true', help='do not wrap the model in DataParallel')

parser.add_argument('--val_every', type=int, default=2000, help='validate every N steps')
parser.add_argument('--ckpt_every', type=int, default=1000, help='save resumable checkpoint every N steps')
parser.add_argument('--log_every', type=int, default=100)
parser.add_argument('--eval_ep_len', type=int, default=6, help='clip length used for the FG-ARI monitor (STEVE uses 6)')
parser.add_argument('--resume', default=None, help='checkpoint to resume from (default: <out_dir>/checkpoint.pt if it exists)')

args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
diet = Diet(args.blur_sigma, args.greyscale, args.curriculum_steps)
print('visual diet:', diet)
use_dp = (device.type == 'cuda') and torch.cuda.device_count() > 1 and not args.no_dp

os.makedirs(args.out_dir, exist_ok=True)
writer = SummaryWriter(os.path.join(args.out_dir, 'tb'))
writer.add_text('hparams', '__'.join(f'{k}={v}' for k, v in vars(args).items()))

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

# ---------------------------------------------------------------- data
train_set = DavisClips(os.path.join(args.data_path, 'train.npz'), ep_len=args.ep_len, stride=args.train_stride)
val_set = DavisClips(os.path.join(args.data_path, 'val.npz'), ep_len=args.ep_len)
val_eval_set = DavisClips(os.path.join(args.data_path, 'val.npz'), ep_len=args.eval_ep_len, with_masks=True)
print(f'train clips: {len(train_set)}  val clips: {len(val_set)}  FG-ARI monitor clips: {len(val_eval_set)}')

loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == 'cuda')
train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kwargs)
val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_kwargs)
val_eval_loader = DataLoader(val_eval_set, shuffle=False, drop_last=False, **loader_kwargs)


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


# ---------------------------------------------------------------- model / optimiser
model = STEVE(args).to(device)

optimizer = Adam([
    {'params': [p for n, p in model.named_parameters() if 'dvae' in n], 'lr': args.lr_dvae},
    {'params': [p for n, p in model.named_parameters() if 'steve_encoder' in n], 'lr': 0.0},
    {'params': [p for n, p in model.named_parameters() if 'steve_decoder' in n], 'lr': 0.0},
])

step = 0
best_val_loss = math.inf
best_step = 0
ckpt_path = args.resume or os.path.join(args.out_dir, 'checkpoint.pt')
if os.path.isfile(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    step, best_val_loss, best_step = ckpt['step'], ckpt['best_val_loss'], ckpt['best_step']
    print(f'resumed from {ckpt_path} at step {step} (best val loss {best_val_loss:.4f} @ {best_step})')
elif args.init_checkpoint:
    model.load_state_dict(torch.load(args.init_checkpoint, map_location='cpu'))
    print(f'initialised from {args.init_checkpoint}')

net = DP(model) if use_dp else model


def save_atomic(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint():
    save_atomic({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                 'best_val_loss': best_val_loss, 'best_step': best_step, 'args': vars(args)},
                os.path.join(args.out_dir, 'checkpoint.pt'))


@torch.no_grad()
def validate(tau):
    net.eval()
    ce_sum = mse_sum = n = 0.
    for video in val_loader:
        video = diet(video.to(device), step)
        _, cross_entropy, mse, _ = net(video, tau, args.hard)
        ce_sum += cross_entropy.mean().item() * len(video)
        mse_sum += mse.mean().item() * len(video)
        n += len(video)

    aris = []
    sample = None
    for video, gt in val_eval_loader:
        video = diet(video.to(device), step)
        _, _, attn = model.encode(video)                         # attn: B, T, K, 1, H, W
        for b in range(len(video)):
            s = clip_scores(gt[b].numpy(), attn[b, :, :, 0].cpu().numpy())
            if s is not None:
                aris.append(s[0])
        if sample is None:
            sample = (video[:4].cpu(), attn[:4].cpu())
    net.train()
    return ce_sum / n, mse_sum / n, 100 * float(np.mean(aris)), sample


def log_sample(sample, tag):
    video, attn = sample                                         # (B,T,3,H,W), (B,T,K,1,H,W)
    rows = []
    for b in range(len(video)):
        t = 0
        rows.append(torch.cat([video[b, t][None], (video[b, t][None] * attn[b, t] + (1 - attn[b, t]))]))
    writer.add_image(tag, vutils.make_grid(torch.cat(rows), nrow=args.num_slots + 1, pad_value=0.8), step)


# ---------------------------------------------------------------- training
print(f'device={device}  dp={use_dp}  start step={step}  max_steps={args.max_steps}')
torch.manual_seed(args.seed + step)  # different data order after every resume
batches = infinite(train_loader)
net.train()
t0 = time.time()

while step < args.max_steps:
    video = diet(next(batches).to(device), step)

    tau = cosine_anneal(step, args.tau_start, args.tau_final, 0, args.tau_steps)
    lr_warmup = linear_warmup(step, 0., 1.0, 0., args.lr_warmup_steps)
    lr_decay = math.exp(step / args.lr_half_life * math.log(0.5))
    optimizer.param_groups[0]['lr'] = args.lr_dvae
    optimizer.param_groups[1]['lr'] = lr_decay * lr_warmup * args.lr_enc
    optimizer.param_groups[2]['lr'] = lr_decay * lr_warmup * args.lr_dec

    optimizer.zero_grad()
    recon, cross_entropy, mse, attns = net(video, tau, args.hard)
    mse, cross_entropy = mse.mean(), cross_entropy.mean()
    loss = mse + cross_entropy
    loss.backward()
    clip_grad_norm_(model.parameters(), args.clip, 'inf')
    optimizer.step()
    step += 1

    if step % args.log_every == 0:
        print(f'step {step:7d}/{args.max_steps}  loss {loss.item():.4f}  mse {mse.item():.4f}  '
              f'ce {cross_entropy.item():.4f}  tau {tau:.3f}  {(time.time() - t0) / args.log_every:.2f}s/step', flush=True)
        t0 = time.time()
        for k, v in [('loss', loss), ('cross_entropy', cross_entropy), ('mse', mse)]:
            writer.add_scalar(f'TRAIN/{k}', v.item(), step)
        writer.add_scalar('TRAIN/tau', tau, step)
        writer.add_scalar('TRAIN/lr_enc', optimizer.param_groups[1]['lr'], step)

    if step % args.val_every == 0 or step == args.max_steps:
        val_ce, val_mse, val_fgari, sample = validate(tau)
        val_loss = val_ce + val_mse
        print(f'==> step {step}: val loss {val_loss:.4f} (mse {val_mse:.4f}, ce {val_ce:.4f})  val FG-ARI {val_fgari:.2f}', flush=True)
        writer.add_scalar('VAL/loss', val_loss, step)
        writer.add_scalar('VAL/mse', val_mse, step)
        writer.add_scalar('VAL/cross_entropy', val_ce, step)
        writer.add_scalar('VAL/FG-ARI', val_fgari, step)
        log_sample(sample, 'VAL/attention')
        # model selection uses the label-free loss only, never the masks; not in a curriculum, where the input
        # changes during training and the final (sharp, colour) model is the one that is used
        if args.curriculum_steps == 0 and val_loss < best_val_loss:
            best_val_loss, best_step = val_loss, step
            save_atomic(model.state_dict(), os.path.join(args.out_dir, 'best_model.pt'))
            print(f'    new best model (val loss {best_val_loss:.4f})', flush=True)
        save_checkpoint()
        t0 = time.time()
    elif step % args.ckpt_every == 0:
        save_checkpoint()

save_checkpoint()
save_atomic(model.state_dict(), os.path.join(args.out_dir, 'last_model.pt'))
print(f'finished. best val loss {best_val_loss:.4f} @ step {best_step}')
writer.close()
