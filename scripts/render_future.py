"""Render the locked evaluation, including regressions and behavior labels."""

import numpy as np
from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, Writer, label
from render_v3 import BLUE, COLORS, PANEL, image_rgb, plots
from segment import TIMES
from springbok import IMAGES
from springbok_future import OUT, read, sha

NAMES = ("起步", "停车", "减速", "转弯")
SCENES = ("start", "stop", "slow", "turn", "lead_slow")


def overview(report):
    pic = Image.new("RGB", (1512, 1110), BG)
    d = ImageDraw.Draw(pic)
    scores = report["scores"]
    gains = report["gains"]
    before, after = scores["stage1"], scores["stage2"]

    def text(x, y, txt, size=19, c=WHITE, b=False, a="lm"):
        label(d, (x, y), txt, size, c, b, a)

    text(48, 51, "Springbok-V3    /    未来驾驶行为预测", 35, WHITE, True)
    text(1464, 52, "第二阶段     ·     31 段训练     /     8 段验证     ·     384 窗", 20, MUTED, False, "rm")
    for j, (field, title) in enumerate(
        (("ade5_m", "5 秒平均轨迹误差"), ("fde5_m", "5 秒末点误差"), ("lateral5_mae_m", "5 秒末端横向误差"))
    ):
        x = 48 + 478 * j
        d.rounded_rectangle((x, 102, x + 457, 236), 12, PANEL)
        text(x + 21, 138, title, 21, WHITE, True)
        text(x + 430, 138, f"下降 {gains['stage1'][field]['relative'] * 100:.1f}%", 19, GREEN, False, "rm")
        text(x + 21, 190, f"{before[field]:.3f}", 31, GOLD, True)
        text(x + 153, 190, "→", 31, MUTED)
        text(x + 215, 190, f"{after[field]:.3f} m", 31, GREEN, True)
    text(48, 291, "不同场景的 5 秒 ADE", 25, WHITE, True)
    text(1462, 291, "米，越低越好    ·    分组可重叠", 18, MUTED, False, "rm")
    for j, (key, name) in enumerate(zip(SCENES, (*NAMES, "有前车且减速¹"), strict=True)):
        y = 346 + 50 * j
        a, b = before["groups"][key], after["groups"][key]
        text(48, y, name, 20)
        text(324, y, f"{a['n']} 窗", 18, MUTED, False, "rm")
        for k, (row, c) in enumerate(((a, GOLD), (b, GREEN))):
            yy = y - 8 + 16 * k
            d.rounded_rectangle((368, yy - 5, 368 + row["ade"] * 184, yy + 5), 4, c)
        text(1252, y, f"{a['ade']:.3f}", 21, GOLD, True, "rm")
        text(1303, y, "→", 20, MUTED, False, "mm")
        text(1462, y, f"{b['ade']:.3f}", 21, GREEN, True, "rm")
    d.line((48, 592, 1464, 592), GRID, 2)
    text(48, 637, "逐段 ADE 改善量", 24, WHITE, True)
    text(747, 637, "负值为回退    /    米", 17, MUTED, False, "rm")
    x0 = 316
    d.line((x0, 682, x0, 975), MUTED)
    for j, (n, v) in enumerate(
        zip(report["validation"], gains["stage1"]["ade5_m"]["clip_gain"], strict=True)
    ):
        y = 697 + j * 37
        text(48, y, n[:8], 18)
        c = GREEN if v > 0 else GOLD
        xe = x0 + v * 157
        d.rectangle((min(x0, xe), y - 5, max(x0, xe), y + 5), c)
        text(xe + (10 if v > 0 else -10), y, f"{v:+.3f}", 17, c, False, "lm" if v > 0 else "rm")
    d.line((782, 620, 782, 979), GRID, 2)
    text(824, 637, "第二阶段输入对照", 24, WHITE, True)
    text(1464, 637, "5 秒 ADE    /    米", 17, MUTED, False, "rm")
    for i, (key, name) in enumerate(
        (
            ("motion", "运动历史"),
            ("conv", "运动历史 + ConvNeXt"),
            ("point", "运动历史 + FastViT 帧对"),
            ("temporal", "运动历史 + 时序特征"),
            ("joint", "五折选定的联合版"),
        )
    ):
        color = GREEN if key == "joint" else WHITE
        text(824, 700 + 46 * i, name, 19, color)
        text(1464, 700 + 46 * i, f"{scores[key]['ade5_m']:.3f}", 21, color, True, "rm")
    text(824, 947, "所有版本共享第一阶段轨迹和当前运动估计。", 17, MUTED)
    d.line((48, 999, 1464, 999), GRID, 2)
    text(
        48,
        1030,
        "¹ 前车来自冻结模型的弱标签，不能据此判断减速原因。金色与绿色分别表示第一阶段和第二阶段。",
        17,
        MUTED,
    )
    text(48, 1066, "仅作离线评估。起步与停车分别涉及 3 段和 4 段视频，同段内的相邻窗口存在重叠。", 17, MUTED)
    pic.save(OUT / "overview.png")


def movie(z):
    plans = np.stack([z[k] for k in ("stage1_plan", "stage2_plan", "truth")])
    probs, labels = z["stage2_prob"], z["events"]
    video = Writer(OUT / "comparison.mp4", 1376, 790, 4)
    try:
        for i, name in enumerate(z["names"]):
            frames = np.load(IMAGES / f"{name}.npy", mmap_mode="r")
            for j, frame in enumerate(z["frame_ids"]):
                idx = i * 48 + j
                im = Image.new("RGB", (1376, 790), BG)
                d = ImageDraw.Draw(im)
                label(
                    d,
                    (38, 44),
                    f"Springbok-V3    /    {i + 1:02d}    {name[:8]}    ·    第 {frame // 20} 秒",
                    26,
                    WHITE,
                    True,
                )
                for k, title in enumerate(("第一阶段", "第二阶段", "定位参考")):
                    x = 830 + 178 * k
                    d.line((x, 46, x + 26, 46), COLORS[k], 4)
                    label(d, (x + 36, 46), title, 18, COLORS[k])
                d.line((38, 80, 1338, 80), GRID, 2)
                im.paste(image_rgb(frames[frame // 4, 0]).resize((678, 339)), (38, 104))
                label(d, (38, 480), "未来 5 秒行为", 20, WHITE, True)
                label(d, (506, 480), "预测概率", 17, MUTED)
                label(d, (635, 480), "参考标签", 17, MUTED)
                for k, title in enumerate(NAMES):
                    v = probs[idx, k]
                    y = 530 + 50 * k
                    label(d, (38, y), title, 19, WHITE)
                    d.rectangle((130, y - 5, 470, y + 5), GRID)
                    d.rectangle((130, y - 5, 130 + 340 * v, y + 5), GREEN)
                    label(d, (572, y), f"{100 * v:.1f}%", 19, GREEN, True, "rm")
                    label(
                        d,
                        (668, y),
                        "是" if labels[idx, k] else "否",
                        19,
                        BLUE if labels[idx, k] else MUTED,
                        False,
                        "mm",
                    )
                xy = np.array(
                    [[np.interp(np.arange(51) / 10, TIMES, w) for w in a[:, :2].T] for a in plans[:, idx]]
                ).transpose(0, 2, 1)
                error = np.linalg.norm(xy[:2, 1:] - xy[2, 1:], axis=-1).mean(-1)
                plots(d, xy, error)
                label(
                    d,
                    (38, 750),
                    "离线回放    ·    每秒取一窗，4 倍速    ·    参考标签由定位轨迹计算    ·    多个行为可同时发生",
                    17,
                    MUTED,
                )
                video.write(im)
    finally:
        video.close()


if __name__ == "__main__":
    report = read("evaluation.json")
    assert report["predictions"] == sha(OUT / "predictions.npz")
    overview(report)
    with np.load(OUT / "predictions.npz") as data:
        movie(data)
