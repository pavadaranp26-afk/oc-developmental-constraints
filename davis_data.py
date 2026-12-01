import numpy as np
import torch
from torch.utils.data import Dataset


class DavisClips(Dataset):
    """Clips of `ep_len` consecutive frames from a .npz file made by prepare_davis.py (clips never cross videos).

    `stride` is the step between clip starts (default `ep_len` = non-overlapping, like the STEVE loader).
    __getitem__ returns video (T, 3, S, S) float in [0, 1] and, with `with_masks`, ground-truth ids (T, S, S).
    `transform` is an optional callable on the float video (hook for blur / greyscale).
    """

    def __init__(self, npz_path, ep_len=3, stride=None, with_masks=False, transform=None):
        d = np.load(npz_path)
        self.frames = torch.from_numpy(d['frames']).permute(0, 3, 1, 2).contiguous()  # N, 3, S, S  uint8
        self.masks = torch.from_numpy(d['masks']).long()                                # N, S, S
        self.seq_names = d['seq_names']
        self.with_masks, self.transform = with_masks, transform
        stride = stride or ep_len
        seq_ids = d['seq_ids']
        self.clips, self.clip_seq = [], []          # (start, end) frame indices; video index of each clip
        for sid in np.unique(seq_ids):
            idx = np.where(seq_ids == sid)[0]
            for s in range(idx[0], idx[-1] + 2 - ep_len, stride):
                self.clips.append((s, s + ep_len))
                self.clip_seq.append(int(sid))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        s, e = self.clips[i]
        video = self.frames[s:e].float() / 255.
        if self.transform is not None:
            video = self.transform(video)
        return (video, self.masks[s:e]) if self.with_masks else video
