"""Render synchronized trajectory evidence, with no inference in the renderer."""

import json
import subprocess
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from segment import ROOT, Segment

E = ROOT / "evidence"
GREEN = (74, 240, 179)
GOLD = (255, 188, 84)
WHITE = (241, 247, 253)
MUTED = (161, 183, 206)
BG = (13, 23, 35)
GRID = (43, 62, 80)


@lru_cache(None)
def font(size, bold=False):
    path = "/usr/share/fonts/opentype/noto/NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    return ImageFont.truetype(path, size, index=2)


def label(d, xy, txt, size=18, color=WHITE, bold=False, anchor="lm"):
    d.text(xy, txt, font=font(size, bold), fill=color, anchor=anchor)


class Writer:
    def __init__(self, path, w, h, fps):
        self.p = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-s",
                f"{w}x{h}",
                "-pix_fmt",
                "rgb24",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, im):
        self.p.stdin.write(im.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError("video encoding failed")


def project(xyz, camera, scale, crop):
    road = xyz + [0, 0, 1.22]
    uv = road @ camera.T
    valid = uv[:, 2] > 1.0
    return np.round(uv[valid, :2] / uv[valid, 2:] * scale - [0, crop]).astype(np.int32)


def scene(seg, frame, plan, ref):
    scale = 960 / seg.size[0]
    crop = (round(seg.size[1] * scale) - 540) // 2
    img = cv2.resize(
        frame.to_ndarray(format="rgb24"), (960, round(seg.size[1] * scale)), interpolation=cv2.INTER_AREA
    )[crop : crop + 540].copy()
    paths = [project(x, seg.camera[0], scale, crop) for x in (plan, ref)]
    # Narrow translucent ribbon around predicted centre for visibility.
    if len(paths[0]) > 1:
        band = np.vstack(
            [
                project(plan + [0, -0.43, 0], seg.camera[0], scale, crop),
                project(plan + [0, 0.43, 0], seg.camera[0], scale, crop)[::-1],
            ]
        )
        layer = img.copy()
        cv2.fillPoly(layer, [band], GREEN)
        img = cv2.addWeighted(img, 0.74, layer, 0.26, 0)
    for pts, color, w in zip(paths, [GREEN, GOLD], [5, 3]):
        if len(pts) < 2:
            continue
        cv2.polylines(img, [pts], False, BG, w + 2, cv2.LINE_AA)
        cv2.polylines(img, [pts], False, color, w, cv2.LINE_AA)
    return img


def panel(out, i, plan, ref, data, episode):
    d = ImageDraw.Draw(out)
    label(d, (26, 34), "openpilot 1.0", 28, WHITE, True)
    label(d, (239, 36), "双摄回放   /   " + episode, 19, MUTED)
    for x, color, txt in [(628, GREEN, "模型预测"), (794, GOLD, "定位轨迹")]:
        d.line((x, 36, x + 29, 36), fill=color, width=5)
        label(d, (x + 40, 35), txt, 17)
    label(d, (1252, 35), f"comma5k    /    {data['ts'][i]:05.2f} s", 19, WHITE, False, "rm")
    label(d, (985, 96), "前方轨迹", 22, WHITE, True)
    label(d, (1254, 96), "横向放大", 15, MUTED, False, "rm")
    plot = np.full((386, 266, 3), BG, dtype=np.uint8)
    for y in range(0, 386, 77):
        cv2.line(plot, (0, y), (265, y), GRID, 1)
    for x in [13, 73, 133, 193, 253]:
        cv2.line(plot, (x, 0), (x, 385), GRID if x != 133 else (80, 104, 126), 1)
    for path, color, width in [(plan, GREEN, 6), (ref, GOLD, 3)]:
        points = np.rint(np.column_stack((133 + path[:, 1] * 20, 385 - path[:, 0] * 3.85))).astype("int32")
        cv2.polylines(plot, [points], False, color, width, cv2.LINE_AA)
        cv2.circle(plot, tuple(points[-1]), 4, color, -1, cv2.LINE_AA)
    out.paste(Image.fromarray(plot), (985, 140))
    for j in range(6):
        label(d, (986, 141 + j * 77), str(100 - j * 20) + " m", 14, MUTED)
    for j, t in enumerate(["−6 m", "0", "+6 m"]):
        label(d, (998 + 120 * j, 550), t, 14, MUTED, False, "mm")
    label(d, (1118, 586), "车身坐标系  ·  右侧为正", 15, MUTED, False, "mm")
    for x, k, v, unit, color in [
        (26, "实测车速", data["speed"][i] * 3.6, "km/h", GOLD),
        (266, "模型估计车速", data["plan"][i, 0, 3] * 3.6, "km/h", GREEN),
        (528, "预测横向加速度", data["action"][i, 0], "m/s²", WHITE),
        (786, "预测纵向加速度", data["action"][i, 1], "m/s²", WHITE),
        (1040, "2.5 秒后位置误差", np.linalg.norm(plan[16, :2] - ref[16, :2]), "m", WHITE),
    ]:
        label(d, (x, 636), k, 16, MUTED)
        label(d, (x, 677), f"{v:.2f}  {unit}", 24, color, True)
    d.line((0, 715, int(1280 * (i - 140) / (len(data["ts"]) - 141)), 715), fill=GREEN, width=4)


def render_drive():
    writer = Writer(E / "trajectories.mp4", 1280, 720, 20)
    for name, title, pick in [("drive", "01   路口停车与起步", 200), ("drive2", "02   多车道路段", 200)]:
        folder = E / name
        info = json.loads((folder / "inference.json").read_text())
        seg = Segment(info["segment"])
        with np.load(folder / "plans.npz") as f:
            data = dict(f)
        for i, pair in seg.frames(info["frames"]):
            if i < 140:
                continue
            plan = data["plan"][i, :, :3]
            ref = data["reference"][i]
            im = Image.new("RGB", (1280, 720), BG)
            im.paste(Image.fromarray(scene(seg, pair[0], plan, ref)), (0, 70))
            panel(im, i, plan, ref, data, title)
            if i == pick:
                im.save(folder / "preview.png")
            writer.write(im)
    writer.close()


def render_world():
    data = np.load(E / "wm-compiled-30/outputs.npz")
    writer = Writer(E / "world.mp4", 1024, 624, 5)
    for i, (a, b) in enumerate(zip(data["recorded"], data["images"], strict=True)):
        im = Image.new("RGB", (1024, 624), BG)
        d = ImageDraw.Draw(im)
        label(d, (18, 27), "comma5k   /   真实画面", 20)
        label(d, (530, 27), "World Model 4B   /   生成画面", 20, GREEN, True)
        label(d, (1004, 27), f"+{(i + 1) / 5:.1f} s", 18, MUTED, False, "rm")
        pixels = np.hstack([np.vstack((v[:, :, :3], v[:, :, 3:])) for v in (a, b)])
        im.paste(Image.fromarray(pixels).resize((1024, 512)), (0, 56))
        label(d, (18, 595), "上排窄视角   /   下排广角", 16, MUTED)
        label(d, (1004, 595), "30 步   ·   CFG 2   ·   按仿真时间 5 Hz 回放", 16, MUTED, False, "rm")
        if i == 14:
            im.save(E / "world.png")
        writer.write(im)
    writer.close()


if __name__ == "__main__":
    import sys

    if "world" in sys.argv:
        render_world()
    else:
        render_drive()
