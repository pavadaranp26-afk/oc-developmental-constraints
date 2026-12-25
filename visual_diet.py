"""Visual 'diet' of the videos: Gaussian blur and greyscale, fixed or as a curriculum (not part of the authors' code).

Blur is a Gaussian low-pass filter with `blur_sigma` pixels (of the 64x64 frame); greyscale is the luminance replicated
to 3 channels (blur and greyscale commute, so "blur, then greyscale" is the same in either order).

Fixed diet      (curriculum_steps = 0): every video gets blur_sigma / greyscale, at training and test time.
Curriculum      (curriculum_steps = N > 0): at step s the blur is blur_sigma * (1 - s / N) and, with `greyscale`, the
                colour is mixed back in linearly, (1 - s / N) grey + (s / N) original; from step N on the videos are
                sharp and in colour.
"""
import math

import torch
import torch.nn.functional as F


def gaussian_blur(video, sigma):
    """video (..., 3, H, W) float tensor."""
    if sigma <= 1e-3:
        return video
    shape = video.shape
    x = video.reshape(-1, *shape[-3:])
    c = x.shape[1]
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    kh = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    kv = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), kh, groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), kv, groups=c)
    return x.reshape(shape)


def to_grey(video):
    w = torch.tensor([0.299, 0.587, 0.114], device=video.device, dtype=video.dtype).view(3, 1, 1)
    return (video * w).sum(dim=-3, keepdim=True).expand_as(video)


class Diet:
    def __init__(self, blur_sigma=0.0, greyscale=False, curriculum_steps=0):
        self.blur_sigma, self.greyscale, self.curriculum_steps = blur_sigma, greyscale, curriculum_steps

    @property
    def active(self):
        return self.blur_sigma > 0 or self.greyscale

    def at(self, step):
        """(blur sigma, weight of the greyscale version) at a training step."""
        f = max(0., 1. - step / self.curriculum_steps) if self.curriculum_steps > 0 else 1.
        return self.blur_sigma * f, (f if self.greyscale else 0.)

    def __call__(self, video, step=0):
        sigma, grey_w = self.at(step)
        video = gaussian_blur(video, sigma)
        if grey_w > 0:
            grey = to_grey(video)
            video = grey if grey_w >= 1 else grey_w * grey + (1 - grey_w) * video
        return video

    def __str__(self):
        s = f'blur sigma {self.blur_sigma}, greyscale {self.greyscale}'
        return s + (f', curriculum over {self.curriculum_steps} steps' if self.curriculum_steps > 0 else ', fixed')
