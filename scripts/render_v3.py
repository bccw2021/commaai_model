"""Render all 384 evaluated windows, with plots in the local vehicle coordinate frame."""

import cv2
import numpy as np
from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, Writer, label
from segment import TIMES
from springbok import IMAGES
from springbok_v3 import OUT, read, sha

BLUE = (132, 190, 255)
PANEL = (22, 36, 51)
COLORS = (GOLD, GREEN, BLUE)


def legend(d, x, y):
    for i, (name, color) in enumerate(zip(("上一版", "V3", "定位参考"), COLORS, strict=True)):
        xx = x + 150 * i
        d.line((xx, y, xx + 25, y), color, 4)
        label(d, (xx + 34, y), name, 18, color)


def speed_chart(d, speeds, rect, cursor=None):
    x, y, w, h = rect
    high = max(5, np.ceil((speeds.max() + 0.5) / 5) * 5)
    lo = max(0, np.floor((speeds.min() - 0.5) / 5) * 5)
    for frac in (0, 0.5, 1):
        py = y + h * (1 - frac)
        d.line((x, py, x + w, py), GRID)
        label(d, (x - 10, py), f"{lo + frac * (high - lo):g}", 15, MUTED, anchor="rm")
    for sec in (2, 15, 30, 49):
        px = x + w * (sec - 2) / 47
        label(d, (px, y + h + 18), f"{sec}s", 15, MUTED, anchor="mm")
    for i in (0, 2, 1):
        points = [(x + j * w / 47, y + h * (high - v) / (high - lo)) for j, v in enumerate(speeds[i])]
        d.line(points, COLORS[i], 3 if i != 2 else 2, joint="curve")
        if cursor is not None:
            cx, cy = points[cursor]
            d.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), COLORS[i])
    if cursor is not None:
        px = x + cursor * w / 47
        d.line((px, y, px, y + h), WHITE, 1)


def overview(names, speed, rows):
    im = Image.new("RGB", (1512, 1260), BG)
    d = ImageDraw.Draw(im)
    label(d, (48, 52), "Springbok-V3    /    视觉车速估计", 36, WHITE, True)
    label(d, (1464, 52), "GB10    ·    31 段训练    /    8 段验证    ·    384 个窗口", 20, MUTED, anchor="rm")
    for i, (title, field, unit) in enumerate(
        (("初速 MAE", "speed_mae_mps", "m/s"), ("5 秒 ADE", "ade5_m", "m"), ("5 秒 FDE", "fde5_m", "m"))
    ):
        x = 48 + 478 * i
        d.rounded_rectangle((x, 105, x + 457, 237), 12, PANEL)
        old, new = (rows[k][field] for k in ("old", "v3"))
        label(d, (x + 23, 140), title, 21, WHITE, True)
        label(d, (x + 432, 140), f"下降 {100 * (1 - new / old):.1f}%", 19, GREEN, anchor="rm")
        label(d, (x + 23, 193), f"{old:.3f}", 31, GOLD, True)
        label(d, (x + 153, 193), "→", 31, MUTED)
        label(d, (x + 215, 193), f"{new:.3f} {unit}", 31, GREEN, True)
    label(d, (48, 284), "各验证片段的车速曲线    /    m/s", 24, WHITE, True)
    legend(d, 1024, 283)
    for i, name in enumerate(names):
        x, y = 48 + (i % 2) * 724, 342 + (i // 2) * 212
        label(d, (x, y), f"{i + 1:02d}   {name[:8]}", 19, WHITE, True)
        a, b = (rows[k]["clips"][i]["speed_mae_mps"] for k in ("old", "v3"))
        label(d, (x + 660, y), f"MAE    {a:.3f}  →  {b:.3f}", 18, MUTED, anchor="rm")
        speed_chart(d, speed[:, i * 48 : (i + 1) * 48], (x + 43, y + 38, 604, 112))
    d.line((48, 1180, 1464, 1180), GRID, 2)
    label(
        d,
        (48, 1218),
        "每秒评估一次，纵轴按片段缩放。V3 使用冻结的 FastViT 位姿头与新训练的 GRU。定位参考仅用于监督和评分。",
        19,
        MUTED,
    )
    im.save(OUT / "overview.png")


def image_rgb(x):
    yuv = np.empty((384, 512), np.uint8)
    for k in range(4):
        yuv[k % 2 : 256 : 2, k // 2 :: 2] = x[k]
    yuv[256:] = x[4:].reshape(128, 512)
    return Image.fromarray(cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420))


def plots(d, coord, errors):
    # Longitudinal and lateral traces share a time axis, so timing errors remain visible.
    for k, name in enumerate(("前向位置", "横向位置（右为正）")):
        x, y, w, h = 810, 149 + k * 277, 506, 164
        v = coord[:, :, k]
        lo = min(0, np.floor(v.min()))
        hi = max(5 if not k else 1, np.ceil(v.max()))
        if k:
            hi = max(-lo, hi, 2)
            lo = -hi
        label(d, (764, y - 39), name + "    /    m", 20, WHITE, True)
        for frac in (0, 0.5, 1):
            py = y + h * (1 - frac)
            d.line((x, py, x + w, py), GRID, 1)
            label(d, (x - 8, py), f"{lo + (hi - lo) * frac:g}", 15, MUTED, anchor="rm")
        for sec in range(6):
            px = x + w * sec / 5
            label(d, (px, y + h + 20), f"{sec}s", 15, MUTED, anchor="mm")
        for i in (0, 2, 1):
            d.line(
                [(x + w * j / 50, y + h * (hi - a) / (hi - lo)) for j, a in enumerate(v[i])],
                COLORS[i],
                3,
                joint="curve",
            )
    label(d, (764, 699), "当前窗口 5 秒 ADE", 20, WHITE, True)
    for i, val in enumerate(errors):
        label(d, (1120 + i * 125, 699), f"{val:.2f} m", 22, COLORS[i], True)


def movie(names, speed, plans, frame_ids):
    def interpolate(a):
        t = np.arange(51) / 10
        return np.stack([np.interp(t, TIMES, v) for v in a[:, :2].T], axis=-1)

    video = Writer(OUT / "comparison.mp4", 1376, 790, 4)
    try:
        for i, name in enumerate(names):
            frames = np.load(IMAGES / f"{name}.npy", mmap_mode="r")
            for j, frame in enumerate(frame_ids):
                idx = i * 48 + j
                im = Image.new("RGB", (1376, 790), BG)
                d = ImageDraw.Draw(im)
                label(
                    d,
                    (38, 46),
                    f"Springbok-V3    /    {i + 1:02d}    {name[:8]}    ·    第 {frame // 20} 秒",
                    26,
                    WHITE,
                    True,
                )
                legend(d, 900, 46)
                d.line((38, 80, 1338, 80), GRID, 2)
                im.paste(image_rgb(frames[frame // 4, 0]).resize((678, 339)), (38, 104))
                label(d, (38, 480), "车速    /    m/s", 20, WHITE, True)
                for q, val in enumerate(speed[:, idx]):
                    label(d, (400 + 130 * q, 480), f"{val:.2f}", 22, COLORS[q], True)
                speed_chart(d, speed[:, i * 48 : (i + 1) * 48], (83, 528, 612, 147), j)
                xy = np.stack([interpolate(a) for a in plans[:, idx]])
                errors = np.linalg.norm(xy[:2, 1:] - xy[2, 1:], axis=-1).mean(-1)
                plots(d, xy, errors)
                label(
                    d,
                    (38, 752),
                    "离线回放    ·    每秒取一窗，4 倍速    ·    轨迹以当前车辆为原点，定位参考只用于评估",
                    17,
                    MUTED,
                )
                video.write(im)
    finally:
        video.close()


if __name__ == "__main__":
    path = OUT / "predictions.npz"
    report = read("evaluation.json")
    assert report["predictions"] == sha(path)
    with np.load(path) as z:
        plans = np.stack([z[k] for k in ("old_plan", "v3_plan", "truth")])
        values = plans[:, :, 0, 3]
        overview(z["names"], values, report["scores"])
        movie(z["names"], values, plans, z["frame_ids"])
