"""Draw the observed trajectory differences and the attribution controls."""

from PIL import Image, ImageDraw
from render import BG, GOLD, GREEN, GRID, MUTED, WHITE, label
from springbok_match import OUT, read


def main():
    e = read("evaluation.json")
    h = read("history-eval.json")
    iv = read("interventions.json")
    assert h["model"] == read("checks.json")["history"]
    pic = Image.new("RGB", (1440, 1030), BG)
    d = ImageDraw.Draw(pic)

    def text(x, y, s, n=20, color=WHITE, b=False, align="lm"):
        label(d, (x, y), s, n, color, b, align)

    def line(y):
        d.line((48, y, 1390, y), GRID, width=2)

    text(48, 55, "Springbok   /   多帧匹配与轨迹预测", 35, WHITE, True)
    text(1390, 56, "GB10    ·    31 段训练    /    8 段验证    ·    384 个窗口", 20, MUTED, False, "rm")
    line(100)
    text(48, 144, "5 秒轨迹平均误差", 26, WHITE, True)
    text(727, 146, "米，越低越好", 18, MUTED, False, "rm")
    for i, (title, stat, c) in enumerate(
        [
            ("上轮校准模型", e["scores"]["calibrated"], MUTED),
            ("固定几何匹配与外推", e["scores"]["fixed"], MUTED),
            ("联合训练后", e["scores"]["full"], MUTED),
            ("旧教师，带运动估计", e["scores"]["previous"], (104, 174, 247)),
            ("本轮多帧修正版", h["scores"], GREEN),
        ]
    ):
        v = stat["ade5_m"]
        y = 201 + i * 54
        text(48, y, title)
        d.rectangle((278, y - 7, 278 + v * 26, y + 7), fill=c)
        text(727, y, f"{v:.3f}", 22, c, True, "rm")
    d.line((775, 125, 775, 448), GRID, width=2)
    text(816, 144, "同一套权重，改变推理条件", 25, WHITE, True)
    for i, (key, title) in enumerate(
        [
            ("repeat", "重复最后一对画面"),
            ("rollout", "只做运动外推"),
            ("normal", "完整模型"),
            ("hidden", "保留匹配，屏蔽 ConvNeXt"),
        ]
    ):
        y = 201 + i * 54
        v = iv["scores"][key]["ade5_m"]
        text(816, y, title)
        text(
            1390,
            y,
            f"{v:.3f} 米",
            22,
            GOLD if key == "repeat" else GREEN if key == "normal" else WHITE,
            True,
            "rm",
        )
    text(816, 418, "完整历史改善轨迹，ConvNeXt 的额外收益尚不明确。", 18, MUTED)
    line(465)
    text(48, 511, "与旧运动估计教师相比，各片段改善量", 26, WHITE, True)
    text(1390, 512, "正值表示误差降低    ·    米", 19, MUTED, False, "rm")
    base = 716
    d.line((base, 553, base, 875), MUTED, width=1)
    stat = h["contrasts"]["previous"]
    for i, (name, v) in enumerate(zip(h["validation"], stat["clip_gain"], strict=True)):
        y = 573 + i * 40
        text(48, y, name[:8], 19)
        edge = base + v * 175
        c = GREEN if v > 0 else GOLD
        d.rectangle((min(edge, base), y - 7, max(edge, base), y + 7), fill=c)
        text(edge + (9 if v > 0 else -9), y, f"{v:+.2f}", 19, c, True, "lm" if v > 0 else "rm")
    line(902)
    lo, hi = stat["percentile95"]
    text(
        48,
        945,
        f"平均改善 {stat['gain']:.3f} 米，{stat['improved']} / 8 段改善。按片段重采样的 95% 区间为 [{lo:.2f}, {hi:.2f}] 米。",
        21,
        WHITE,
    )
    text(
        48,
        990,
        "评估使用相同的定位参考和双摄窗口。多帧修正是在查看首轮验证结果后增加的实验，仍需独立数据验证。",
        19,
        MUTED,
    )
    pic.save(OUT / "overview.png")


if __name__ == "__main__":
    main()
