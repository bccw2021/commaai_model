"""Inspect training curves, held-out reconstruction and matched simulated rollouts."""

import json

import numpy as np
from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, Writer, label
from springbok import OUT

RL = OUT / "posttrain"
BLUE = (117, 180, 252)
CARD = (20, 36, 50)


def read(name):
    return json.loads((OUT / name).read_text())


def view(rgb):
    return Image.fromarray(np.clip((rgb.transpose(1, 2, 0) + 1) * 127.5, 0, 255).astype(np.uint8))


def curve(d, vals, origin, w, h, lo, hi, color):
    x, y = origin
    for frac in (0, 0.5, 1.0):
        row = y + h * (1 - frac)
        d.line((x, row, x + w, row), GRID)
        label(d, (x - 10, row), f"{lo + frac * (hi - lo):.2f}", 15, MUTED, False, "rm")
    line = [(x + i * w / (len(vals) - 1), y + h * (hi - v) / (hi - lo)) for i, v in enumerate(vals)]
    d.line(line, color, 3, joint="curve")
    for idx in (0, len(vals) // 2 - 1, len(vals) - 1):
        label(d, (line[idx][0], y + h + 20), str(idx + 1), 15, MUTED, False, "mm")


def overview():
    hist = read("history.json")
    steps = sum([read(f"steps-{i}.json") for i in (1, 2)], [])
    reload = read("reload.json")
    imgs = np.load(OUT / "unvision.npz")
    im = Image.new("RGB", (1440, 954), BG)
    d = ImageDraw.Draw(im)
    label(d, (42, 50), "Springbok", 35, GREEN, True)
    label(d, (274, 53), "双摄预训练    /    本地复现实验", 24, WHITE, True)
    label(d, (1396, 52), "GB10     ·     374.9 M     ·     31 段训练   /   8 段验证", 19, MUTED, False, "rm")
    for col, field, title, color in [(0, "total", "多任务训练损失", GREEN), (1, "mse", "双摄重建 MSE", BLUE)]:
        x = 40 + col * 461
        d.rounded_rectangle((x, 99, x + 440, 402), 12, CARD)
        label(d, (x + 22, 133), title, 21, color, True)
        label(d, (x + 412, 134), "更新步数", 15, MUTED, False, "rm")
        vals = np.array([r[field] for r in steps])
        curve(d, vals, (x + 78, 176), 330, 170, -2 if col == 0 else 0, 14 if col == 0 else 0.54, color)
    d.rounded_rectangle((962, 99, 1400, 402), 12, CARD)
    label(d, (984, 133), "验证集 5 秒 ADE", 21, WHITE, True)
    label(d, (1376, 133), "384 个窗口", 15, MUTED, False, "rm")
    for i, (title, value) in enumerate(
        [
            ("平均轨迹", read("baseline.json")["train_mean"]["ade5_m"]),
            ("初始模型", hist[0]["ade5_m"]),
            ("第 1 轮", hist[1]["ade5_m"]),
            ("第 2 轮", hist[2]["ade5_m"]),
        ]
    ):
        y = 198 + 51 * i
        c = GREEN if i - 1 == reload["epoch"] else MUTED
        label(d, (986, y), title, 18, c)
        d.rounded_rectangle((1090, y - 5, 1090 + value * 11, y + 5), 3, c)
        label(d, (1378, y), f"{value:.2f} m", 18, c, True, "rm")
    label(d, (42, 445), "验证片段的双摄图像与重建结果", 23, WHITE, True)
    label(d, (1394, 447), "每段第 12 秒    ·    上为原图，下为重建", 18, MUTED, False, "rm")
    for col, (idx, camera) in enumerate([(0, 0), (0, 1), (3, 0), (3, 1)]):
        x = 40 + col * 345
        label(
            d,
            (x + 163, 494),
            str(imgs["names"][idx])[:8] + ("    窄视角" if camera == 0 else "    宽视角"),
            18,
            MUTED,
            False,
            "mm",
        )
        for row, k in enumerate(("target", "pred")):
            im.paste(view(imgs[k][idx, 3 * camera : 3 * camera + 3]).resize((326, 163)), (x, 519 + 171 * row))
    label(
        d,
        (43, 901),
        "从随机权重开始训练    ·    仅使用现有 comma5k 片段    ·    轨迹和动作标签来自定位记录",
        18,
        MUTED,
    )
    label(d, (1394, 901), "离线研究", 18, GOLD, False, "rm")
    im.save(OUT / "overview.png")


def movie():
    report = read("posttrain/summary.json")
    n = report["episodes"][-1]["frames"]
    assert all(
        np.load(RL / f"{tag}.npz")["generated"].shape == (n, 6, 128, 256) for tag in ("base", "residual")
    )
    video = Writer(RL / "comparison.mp4", 1320, 850, 5)
    runs = [
        (read("posttrain/" + key + ".json"), np.load(RL / f"{key}.npz")["generated"])
        for key in ("base", "residual")
    ]
    for i in range(n):
        im = Image.new("RGB", (1320, 850), BG)
        d = ImageDraw.Draw(im)
        label(d, (35, 41), "Springbok    /    4B 世界模型闭环回放", 27, WHITE, True)
        label(d, (1283, 43), f"同一起点与随机种子     ·    {(i + 1) * 0.2:.1f} s", 20, MUTED, False, "rm")
        for j, (episode, images) in enumerate(runs):
            x = 34 + 640 * j
            color = [BLUE, GREEN][j]
            label(d, (x, 100), ["预训练策略", "TD3 残差策略"][j], 23, color, True)
            label(d, (x + 610, 101), f"全段平均奖励    {episode['mean_reward']:.3f}", 18, WHITE, False, "rm")
            for camera in (0, 1):
                arr = images[i, 3 * camera : 3 * camera + 3].transpose(1, 2, 0)
                im.paste(Image.fromarray(arr).resize((610, 305)), (x, 138 + camera * 313))
            r = episode["steps"][i]
            score = "等待参考轨迹" if r["reward"] is None else f"当前奖励   {r['reward']:.3f}"
            label(d, (x, 799), f"速度  {r['speed']:.2f} m/s", 18, MUTED)
            label(d, (x + 610, 799), score, 18, color, False, "rm")
        if i == n - 1:
            im.save(RL / "last-frame.jpg", quality=94)
        video.write(im)
    video.close()


if __name__ == "__main__":
    overview()
    if (RL / "summary.json").exists():
        movie()
