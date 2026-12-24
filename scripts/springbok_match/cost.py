"""Calibrated, fixed Torch correlation features for the trainable matcher. No optical flow inputs."""

import torch
from torch.nn import functional as F

# Wide camera, nine rows x 15 anchor columns. Search horizontal and vertical displacement.
ROWS = 9
COLS = 15
PATCHES = 2 * ROWS * COLS
BINS = 73
BANDS = 6
WIDTH = PATCHES * 6 + BINS * BANDS


def gray(x):
    return (
        x[..., :4, :, :]
        .float()
        .reshape(*x.shape[:-3], 2, 2, 128, 256)
        .transpose(-4, -2)
        .transpose(-1, -2)
        .reshape(*x.shape[:-3], 256, 512)
    )


def tracks(prev, now, coarse=False):
    b = len(now)
    dev = now.device
    spacing = 10 if coarse else 12
    radius = 7 * spacing
    cx, cy = (128, 76) if coarse else (256, 152)
    xs = torch.arange(-7, 8, device=dev) * spacing
    ys = torch.arange(-4, 5, device=dev) * (9 if coarse else 14)

    # Sample 7x7 patches on a stride-two lattice, keeping subpixel peak interpolation.
    def descriptors(y, search):
        step = 1 if search else spacing
        r = 6 if search else 0
        pad = 48 if search else 0
        strips = y[
            :,
            cy + ys[:, None] + torch.arange(-6 - r, 7 + r, device=dev),
            cx - radius - 6 - pad : cx + radius + 7 + pad,
        ]
        crop = strips.flatten(0, 1)[:, None]
        p = F.unfold(crop, kernel_size=(7, 7), dilation=2, stride=step)
        p = p - p.mean(1, keepdim=True)
        return F.normalize(p, dim=1, eps=7.0)

    a = descriptors(prev, True)
    c = descriptors(now, False)
    scores = (c.transpose(1, 2) @ a).view(b, ROWS, COLS, 13, 2 * radius + 97)
    # Limit the shift relative to each anchor, so strong distant patches cannot steal a match.
    ix = xs[:, None] + radius + torch.arange(97, device=dev)
    scores = scores.gather(-1, ix[None, None, :, None].expand(b, ROWS, COLS, 13, -1))
    scores = scores.flatten(1, 2)
    peak, idx = scores.flatten(-2).max(-1)
    u = idx % 97
    v = idx // 97

    # Quadratic subpixel refinement.
    def refine(k):
        flat = scores.flatten(-2)
        left = flat.gather(-1, (idx - k).clamp_min(0)[..., None]).squeeze(-1)
        right = flat.gather(-1, (idx + k).clamp_max(1260)[..., None]).squeeze(-1)
        return (0.5 * (right - left) / (2 * peak - left - right).clamp_min(1e-4)).clamp(-0.5, 0.5)

    du = u - 48 + refine(1)
    dv = v - 6 + refine(97)
    if coarse:
        du, dv = du * 2, dv * 2
    conf = (peak - 0.55).clamp_min(0).square()
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    x, y = xx.flatten().float(), yy.flatten().float() + 0.2
    rad = torch.sqrt(x.square() + y.square()).clamp_min(2.0)
    q = torch.stack([y / rad, -x / rad], -1)
    z = q[:, 0] * du + q[:, 1] * dv
    return torch.stack([*q.T.expand(b, -1, -1).unbind(1), z, conf, du, dv], -1)


def rotation(p, learned=None):
    # Robust epipolar fit, in pixels. Translation on each ray cancels in the normal direction.
    a, b, z, conf, du, dv = p.unbind(-1)
    x = torch.zeros_like(z[..., :1])
    y = x
    if learned is not None:
        conf = conf * learned
    for s in (7.0, 3.0, 1.5, 0.9, 0.6, 0.5):
        weight = conf / (1 + ((z - x * a - y * b) / s).square())

        def dot(u, v):
            return (weight * u * v).sum(-1, keepdim=True)

        aa = dot(a, a) + 0.002
        ab = dot(a, b)
        bb = dot(b, b) + 0.002
        az = dot(a, z)
        bz = dot(b, z)
        det = (aa * bb - ab.square()).clamp_min(1e-6)
        x = (az * bb - bz * ab) / det
        y = (bz * aa - az * ab) / det
    return x.squeeze(-1) / 455.0, y.squeeze(-1) / 455.0


def surface(first, second, yaw, pitch):
    # Local normalized contrast and inverse projection to the road plane.
    b = len(second)
    dev = second.device
    z = torch.cat([first, second])[:, None]
    z = z - F.avg_pool2d(z, 11, 1, 5, count_include_pad=False)
    z = z * torch.rsqrt(F.avg_pool2d(z.square(), 11, 1, 5, count_include_pad=False) + 3.0)
    dist = 6.5 + torch.arange(145, device=dev)[:, None] * 0.125
    side = (torch.arange(144, device=dev)[None, :] - 71.5) * 0.05
    u = side / dist
    v = 1.35 / dist
    dx = F.pad(yaw, (0, b))[:, None, None]
    dy = F.pad(pitch, (0, b))[:, None, None]
    ox = u + (1 + u.square()) * dx + u * v * dy
    oy = v + (1 + v.square()) * dy + u * v * dx
    grid = torch.stack([(256 + 910 * ox) / 255.5 - 1, (47.6 + 910 * oy) / 127.5 - 1], -1)
    x, y = F.grid_sample(z, grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0].chunk(2)
    # Cross-correlate every near/far, left/right patch with all 73 forward shifts and 25 side shifts.
    left = torch.stack([x[:, i : i + 96, j - 12 : j + 60] for i in (0, 24, 48) for j in (24, 72)], 1)
    right = torch.stack([y[:, i : i + 24, j : j + 48] for i in (0, 24, 48) for j in (24, 72)], 1)
    right = F.normalize((right - right.mean((-1, -2), keepdim=True)).flatten(-2), dim=-1, eps=0.25).view_as(
        right
    )
    # Linear correlation over valid shifts via Fourier transform, normalized using integral images.
    fft = torch.fft.rfft2
    raw = torch.fft.irfft2(fft(left) * fft(right, s=(96, 72)).conj(), s=(96, 72))[:, :, :73, :25]

    def area(img):
        ii = F.pad(img.cumsum(-2).cumsum(-1), (1, 0, 1, 0))
        return ii[:, :, 24:, 48:] - ii[:, :, 24:, :-48] - ii[:, :, :-24, 48:] + ii[:, :, :-24, :-48]

    denom = (area(left.square()) - area(left).square() / 1152).clamp_min(0.25).sqrt()
    return (raw / denom).amax(-1).clamp(-1, 1)


def pair_cost(prev, now):
    a = gray(prev)
    b = gray(now)
    p = torch.cat(
        [tracks(a[:, 1], b[:, 1]), tracks(F.avg_pool2d(a[:, 1], 2), F.avg_pool2d(b[:, 1], 2), True)], 1
    )
    yaw, pitch = rotation(p)
    volume = surface(a[:, 0], b[:, 0], yaw, pitch)
    return torch.cat([p.flatten(1), volume.flatten(1)], 1)


def sequence(images):
    with torch.autocast(images.device.type, enabled=False):
        a, b = images[:, :-1].flatten(0, 1), images[:, 1:].flatten(0, 1)
        return torch.cat([pair_cost(x, y) for x, y in zip(a.split(12), b.split(12), strict=True)]).reshape(
            len(images), -1, WIDTH
        )


def unpack(cost):
    return cost[..., : PATCHES * 6].unflatten(-1, (PATCHES, 6)), cost[..., PATCHES * 6 :].unflatten(
        -1, (BANDS, BINS)
    )
