"""Recreate the joint-training summary from the measured results."""

from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, label
from springbok_joint import OUT, read


def main():
    verified = read("checks.json")
    raw = read("evaluation.json")
    adj = read("calibrated.json")
    m = read("matched.json")
    assert verified["calibrated"] == adj["model"]
    pic = Image.new("RGB", (1440, 1000), BG)
    d = ImageDraw.Draw(pic)

    def txt(x, y, s, n=20, c=WHITE, b=False, a="lm"):
        label(d, (x, y), s, n, c, b, a)

    def line(y):
        d.line((50, y, 1390, y), fill=GRID, width=2)

    txt(50, 51, "Springbok   /   双摄视觉与时序联合训练", 34, WHITE, True)
    txt(1388, 54, "GB10    ·    31 段训练    /    8 段验证    ·    384 个窗口", 20, MUTED, False, "rm")
    line(97)
    txt(50, 144, "5 秒轨迹平均误差", 26, WHITE, True)
    txt(745, 144, "米，越低越好", 18, MUTED, False, "rm")
    order = [
        ("原纯视觉模型", raw["policy"]["original"], MUTED),
        ("联合训练，直接输出", raw["policy"]["joint"], GOLD),
        ("训练前，同样校准", m["previous"], MUTED),
        ("联合训练后校准", adj["policy"], GREEN),
        ("上一版，带运动估计", raw["policy"]["previous"], (103, 175, 245)),
    ]
    for i, (title, values, c) in enumerate(order):
        y = 205 + i * 55
        v = values["ade5_m"]
        txt(50, y, title)
        d.rectangle((297, y - 8, 297 + v * 23, y + 8), fill=c)
        txt(745, y, f"{v:.3f}", 22, c, True, "rm")
    d.line((788, 133, 788, 458), fill=GRID, width=2)
    txt(832, 144, "与 Scarab-V2 的预测差异", 25, WHITE, True)
    for x, t in [(832, "平均绝对误差"), (1207, "原模型"), (1382, "联合后校准")]:
        txt(x, 204, t, 18, MUTED, False, "lm" if x == 832 else "rm")
    for i, (key, title) in enumerate(
        [
            ("lanes_y_mae_m", "车道线位置  m"),
            ("edges_y_mae_m", "道路边缘位置  m"),
            ("lead_x_mae_m", "前车距离  m"),
            ("lead_prob_mae", "前车存在概率"),
        ]
    ):
        y = 261 + i * 55
        a = raw["perception"]["original"][key]
        b = adj["perception"][key]
        txt(832, y, title)
        txt(1207, y, f"{a:.3f}", 21, WHITE, False, "rm")
        txt(1382, y, f"{b:.3f}", 21, GREEN if b < a else GOLD, True, "rm")
    line(481)
    txt(50, 528, "使用相同校准方法后，各片段的轨迹误差变化", 26, WHITE, True)
    txt(1382, 528, "正值表示改善    ·    米", 19, MUTED, False, "rm")
    d.line((710, 565, 710, 877), fill=MUTED, width=1)
    for i, (name, v) in enumerate(zip(raw["val"], m["clips"]["clip_gain"], strict=True)):
        y = 585 + 39 * i
        txt(50, y, name[:8])
        x = 710 + v * 79
        c = GREEN if v > 0 else GOLD
        d.rectangle((min(x, 710), y - 8, max(x, 710), y + 8), fill=c)
        txt(x + (10 if v > 0 else -10), y, f"{v:+.2f}", 19, c, True, "lm" if v > 0 else "rm")
    line(898)
    v = m["clips"]
    lo, hi = v["percentile95"]
    txt(
        50,
        932,
        f"平均改善 {v['gain']:.2f} 米，{v['improved']} / 8 段改善。按片段重采样得到的 95% 区间为 [{lo:.2f}, {hi:.2f}] 米，仍包含零。",
        20,
        WHITE,
    )
    txt(
        50,
        970,
        "轨迹依据离线定位评估。感知对照采用模型弱标签，前车距离只统计参照模型存在概率至少为 0.5 的 176 个窗口。",
        18,
        MUTED,
    )
    pic.save(OUT / "overview.png")


if __name__ == "__main__":
    main()
