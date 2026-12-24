"""Speed and trajectory error comparison across every held-out clip."""

import json

import numpy as np
from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, label
from springbok import OUT as ORIGINAL
from springbok.teacher import OUT

BLUE = (123, 177, 252)
PANEL = (20, 36, 51)


def main():
    d = json.loads((OUT / "evaluation.json").read_text())
    b = np.load(ORIGINAL / "predictions.npz")
    new = np.load(OUT / "motion.npz")
    old = b["pred"][:, 0, 3].reshape(-1, 48)
    actual = new["truth"][:, 0, 3].reshape(-1, 48)
    est = new["pred"][:, 0, 3].reshape(-1, 48)
    photo = Image.new("RGB", (1480, 1110), BG)
    p = ImageDraw.Draw(photo)
    label(p, (40, 51), "Springbok    /    车速与轨迹验证", 33, WHITE, True)
    label(p, (1438, 52), "GB10     ·     8 段视频     ·     384 个窗口", 20, MUTED, False, "rm")
    for i, (desc, field, unit) in enumerate(
        [
            ("5 秒轨迹平均误差", "ade5_m", "m"),
            ("5 秒轨迹终点误差", "fde5_m", "m"),
            ("当前车速平均绝对误差", "speed_mae_mps", "m/s"),
        ]
    ):
        x = 40 + 472 * i
        a = d["scores"]["base"][field]
        c = d["scores"]["motion"][field]
        p.rounded_rectangle((x, 98, x + 456, 223), 14, PANEL)
        label(p, (x + 24, 132), desc, 20, WHITE, True)
        label(p, (x + 24, 181), f"{a:.2f}  →  {c:.2f} {unit}", 25, GREEN, True)
        label(p, (x + 433, 182), f"下降 {(1 - c / a) * 100:.1f}%", 18, MUTED, False, "rm")
    label(p, (42, 276), "车速随时间变化   /   m/s", 24, WHITE, True)
    for k, (color, text) in enumerate([(GOLD, "定位参考"), (GREEN, "优化后"), (BLUE, "原模型")]):
        x = 968 + 165 * k
        p.line((x, 276, x + 34, 276), color, 4)
        label(p, (x + 44, 276), text, 18, WHITE)
    for j, n in enumerate(new["names"]):
        x = 40 + (j % 4) * 354
        y = 318 + (j // 4) * 253
        p.rounded_rectangle((x, y, x + 338, y + 238), 12, PANEL)
        label(p, (x + 18, y + 29), n[:8], 18, WHITE, True)
        a = d["segments"]["base"][n]["ade5_m"]
        c = d["segments"]["motion"][n]["ade5_m"]
        label(p, (x + 320, y + 29), f"ADE   {a:.1f} → {c:.1f} m", 16, GREEN, False, "rm")
        for speed in (0, 10, 20, 30):
            row = y + 192 - speed * 4.6
            label(p, (x + 33, row), str(speed), 14, MUTED, False, "rm")
            p.line((x + 44, row, x + 316, row), GRID)
        for s, color in [(old, BLUE), (actual, GOLD), (est, GREEN)]:
            pts = [(x + 44 + 272 * i / 47, y + 192 - v * 4.6) for i, v in enumerate(s[j])]
            p.line(pts, color, 3 if color != BLUE else 2, joint="curve")
        for frac in (0, 0.5, 1):
            label(p, (x + 44 + 272 * frac, y + 216), f"{2 + 47 * frac:.0f} s", 14, MUTED, False, "mm")
    label(p, (40, 866), "5 秒轨迹平均误差   /   m", 23, WHITE, True)
    keys = [
        ("原 Springbok", "base"),
        ("仅时序微调", "temporal"),
        ("运动外推", "kinematic"),
        ("优化后", "motion"),
        ("Scarab-V2", "scarab_v2"),
    ]
    for i, (name, key) in enumerate(keys):
        v = d["scores"][key]["ade5_m"]
        x = 42 + 284 * i
        color = GREEN if key == "motion" else BLUE if i < 2 else MUTED
        label(p, (x, 922), name, 18, WHITE)
        label(p, (x + 245, 922), f"{v:.2f}", 20, color, True, "rm")
        p.rounded_rectangle((x, 950, x + 245, 964), 6, GRID)
        p.rounded_rectangle((x, 950, x + 245 * v / 16, 964), 6, color)
    label(
        p,
        (41, 1015),
        "运动外推只用画面估计速度和转向。优化后的 Springbok 在此基础上学习轨迹和动作修正。",
        18,
        MUTED,
    )
    label(p, (41, 1058), "同一组留出片段，每秒取样一次。每个窗口仅观察当前及过去 2 秒的双摄画面。", 17, MUTED)
    label(p, (1438, 1059), "离线研究    /    不用于车辆控制", 17, GOLD, False, "rm")
    photo.save(OUT / "overview.png")


if __name__ == "__main__":
    main()
