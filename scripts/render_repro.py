"""Plot held-out measurements and paired-camera views from immutable replay outputs."""

import json

import numpy as np
from comma_repro import OUT
from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, Writer, label

BLUE = (137, 193, 254)
PANEL = (21, 36, 52)
RL = OUT / "sim"


def read(p):
    return json.loads((OUT / (p + ".json")).read_text())


def movie():
    tags = ["springbok-rl", "scarab-mid", "scarab-final"]
    runs = [(read("sim/" + k), np.load(RL / (k + ".npz"))["generated"]) for k in tags]
    n = runs[0][0]["frames"]
    video = Writer(RL / "comparison.mp4", 1560, 880, 5)
    for i in range(n):
        im = Image.new("RGB", (1560, 880), BG)
        d = ImageDraw.Draw(im)
        label(d, (36, 49), "4B  世界模型     /     留出片段闭环回放", 30, WHITE, True)
        label(
            d,
            (1522, 50),
            f"同一起点与随机种子     ·     5 Hz     ·     {(i + 1) / 5:.1f} / {n / 5:.1f} s",
            21,
            MUTED,
            False,
            "rm",
        )
        for j, ((ep, imgs), title, color) in enumerate(
            zip(
                runs,
                ["Springbok  ·  TD3 后", "Scarab  ·  中期蒸馏后", "Scarab  ·  最终蒸馏后"],
                [BLUE, GOLD, GREEN],
                strict=True,
            )
        ):
            x = 36 + j * 502
            label(d, (x, 116), title, 22, color, True)
            label(d, (x + 484, 117), f"均值 {ep['mean_reward']:.3f}", 18, WHITE, False, "rm")
            for camera in (0, 1):
                rgb = imgs[i, 3 * camera : 3 * camera + 3].transpose(1, 2, 0)
                im.paste(Image.fromarray(rgb).resize((484, 242)), (x, 153 + 250 * camera))
            row = ep["steps"][i]
            label(d, (x, 683), f"车速   {row['speed']:.2f} m/s", 18, WHITE)
            label(
                d,
                (x + 484, 683),
                f"奖励   {row['reward']:.3f}" if i >= 3 else "等待参考轨迹",
                18,
                color,
                False,
                "rm",
            )
            for k in (0, 1, 2, 3):
                d.line((x, 799 - 29 * k, x + 484, 799 - 29 * k), GRID)
            pts = [
                (x + 484 * (q - 3) / (n - 4), 799 - 29 * ep["steps"][q]["reward"]) for q in range(3, i + 1)
            ]
            if pts:
                d.line(pts, color, 3)
                a, b = pts[-1]
                d.ellipse((a - 4, b - 4, a + 4, b + 4), fill=color)
        label(
            d,
            (36, 840),
            "上为窄视角，下为宽视角     ·     逐帧奖励范围 0–3     ·     每组计分 15 帧",
            18,
            MUTED,
        )
        label(d, (1522, 840), "单场景仿真，仅供离线研究", 18, GOLD, False, "rm")
        video.write(im)
    video.close()
    im.save(RL / "last-frame.jpg", quality=94)


def overview():
    ev = read("evaluation")
    bench = read("bench")
    rl = read("rollouts")
    runs = {r["tag"]: r["mean_reward"] for r in rl["val"]}
    im = Image.new("RGB", (1440, 1030), BG)
    d = ImageDraw.Draw(im)
    label(d, (40, 51), "openpilot 1.0    /    小样本复现", 33, WHITE, True)
    label(
        d,
        (1400, 52),
        "NVIDIA GB10     ·     comma5k     ·     31 段训练    /    8 段验证",
        19,
        MUTED,
        False,
        "rm",
    )
    d.rounded_rectangle((40, 102, 756, 568), 14, PANEL)
    label(d, (66, 142), "Scarab   /   5 秒轨迹平均误差变化", 23, WHITE, True)
    label(d, (728, 144), "384 个窗口", 17, MUTED, False, "rm")
    label(d, (66, 188), "最终 FP16 减原始 ONNX，负值表示误差下降", 17, MUTED)
    names = bench["names"]
    vals = [
        ev["by_segment"]["final_fp16"][k]["ade5_m"] - ev["by_segment"]["onnx"][k]["ade5_m"] for k in names
    ]
    extent = max(0.15, max(abs(v) for v in vals))
    mult = 318 / extent
    center = 516
    if max(vals) > 0.34 * extent:
        center = 402
        mult = 210 / extent
    d.line((center, 219, center, 503), MUTED)
    for i, (n, v) in enumerate(zip(names, vals, strict=True)):
        y = 234 + 36 * i
        label(d, (66, y), n[:8], 17, MUTED)
        c = GREEN if v < 0 else GOLD
        end = center + v * mult
        d.rectangle((min(center, end), y - 7, max(center, end), y + 7), c)
        label(d, (728, y), f"{v:+.3f} m", 17, c, True, "rm")
    label(
        d,
        (66, 534),
        f"{sum(x < 0 for x in vals)} 段下降     /     {sum(x > 0 for x in vals)} 段上升",
        17,
        WHITE,
    )
    label(d, (728, 534), f"均值   {np.mean(vals):+.3f} m", 18, WHITE, True, "rm")
    d.rounded_rectangle((776, 102, 1400, 568), 14, PANEL)
    label(d, (802, 142), "4B 闭环仿真   /   平均奖励", 23, WHITE, True)
    label(d, (1374, 144), "越高越好", 17, MUTED, False, "rm")
    label(d, (802, 188), "同一起点与随机种子，每组 3.6 秒，计分 15 帧", 17, MUTED)
    for i, (txt, k) in enumerate(
        [
            ("Springbok  预训练", "springbok-base"),
            ("Springbok  TD3", "springbok-rl"),
            ("Scarab  中期蒸馏", "scarab-mid"),
            ("Scarab  TD3", "scarab-rl"),
            ("Scarab  最终蒸馏", "scarab-final"),
        ]
    ):
        v = runs[k]
        y = 245 + 55 * i + (15 if i >= 2 else 0)
        c = [BLUE, BLUE, GREEN, GREEN, GREEN][i]
        label(d, (802, y), txt, 17, WHITE)
        d.rectangle((996, y - 7, 1296, y + 7), GRID)
        d.rectangle((996, y - 7, 996 + 100 * v, y + 7), c)
        label(d, (1374, y), f"{v:.3f}", 18, c, True, "rm")
    label(d, (802, 534), "单个留出场景，奖励范围 0–3", 17, MUTED)
    label(d, (40, 620), "4B 下一帧预测   /   留出片段的窄视角", 24, WHITE, True)
    label(
        d,
        (1400, 622),
        "同一组历史画面、未来参考、位姿与噪声    ·    30 步    ·    CFG 2",
        17,
        MUTED,
        False,
        "rm",
    )
    with np.load(OUT / "bench.npz") as samples:
        for j, (key, txt) in enumerate(
            [("recorded", "原始录像"), ("original", "官方 4B"), ("continued", "续训 4B")]
        ):
            x = 40 + j * 460
            im.paste(Image.fromarray(samples[key][3, :, :, :3]).resize((440, 220)), (x, 663))
            label(d, (x, 915), txt, 20, WHITE, True)
            if j:
                label(d, (x + 439, 915), f"{bench[key]['mean_s']:.3f} 秒 / 双摄帧对", 17, MUTED, False, "rm")
    label(d, (40, 980), "测速取 8 个窗口的平均值，包含采样与解码。画面展示第 4 个窗口。", 17, MUTED)
    label(d, (1400, 980), "离线研究    /    不用于车辆控制", 17, GOLD, False, "rm")
    im.save(OUT / "overview.png")


if __name__ == "__main__":
    overview()
    movie()
