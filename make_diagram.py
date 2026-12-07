# -*- coding: utf-8 -*-
"""
生成《第 1 关：单个神经元是怎么工作的？》高清原理解析图
输出至：neuron_diagram.png
"""

import pathlib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

OUT_PATH = pathlib.Path(__file__).resolve().parent / "neuron_diagram.png"


def pick_cn_font() -> str:
    available = {f.name for f in fm.fontManager.ttflist}
    for cand in ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "DengXian"]:
        if cand in available:
            return cand
    return "DejaVu Sans"


def draw_rounded_box(ax, x, y, w, h, fc, ec, lw=1.8, radius=0.02, zorder=2, alpha=1.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        zorder=zorder, alpha=alpha,
    )
    ax.add_patch(box)
    return box


def draw_arrow(ax, x1, y1, x2, y2, color="#D95384", lw=2.2, rad=0.0, zorder=3):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(arr)


def main():
    cn_font = pick_cn_font()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [cn_font, "DejaVu Sans"],
        "axes.unicode_minus": False,
    })

    # 樱花奶粉 + 清晰科研感高对比配色
    C_BG = "#FFF6F9"
    C_PANEL = "#FFFFFF"
    C_PANEL_SOFT = "#FFEAF2"
    C_BORDER = "#F3B6CC"
    C_PINK_DARK = "#C8376B"
    C_PINK_MID = "#E85D90"
    C_PINK_LIGHT = "#FFD6E6"
    C_TEXT = "#3D222E"
    C_SUB = "#7A5566"
    C_BLUE = "#3D6E9E"
    C_BLUE_BG = "#EDF4FA"
    C_GREEN = "#2E7D63"
    C_GREEN_BG = "#EAF6F1"

    fig = plt.figure(figsize=(15, 8.4), dpi=220, facecolor=C_BG)

    # 主画布坐标轴（覆盖全图用于画流程图与卡片）
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=C_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 1. 顶部标题区
    ax.text(
        0.04, 0.935,
        "一图看懂：单个神经元是怎么“打分做决定”的？",
        fontsize=22, fontweight="bold", color=C_TEXT, va="center",
    )
    ax.text(
        0.04, 0.888,
        "对应代码 step1_neuron.py ｜ 核心计算公式：y = sigmoid( w1·x1 + w2·x2 + bias )",
        fontsize=12.5, color=C_SUB, va="center",
    )

    # 2. 左侧大图卡片：神经元工作流程
    draw_rounded_box(ax, 0.035, 0.145, 0.565, 0.695, fc=C_PANEL, ec=C_BORDER, lw=2.0, radius=0.025, zorder=1)
    ax.text(0.058, 0.805, "① 数据是怎么流过神经元的？（前向传播 feedforward）", fontsize=14, fontweight="bold", color=C_PINK_DARK, va="center")

    # 输入节点 x1, x2
    draw_rounded_box(ax, 0.055, 0.59, 0.135, 0.14, fc=C_BLUE_BG, ec="#8EB5D6", lw=1.8, radius=0.018, zorder=2)
    ax.text(0.1225, 0.682, "输入 x1 = 2", fontsize=13.5, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=3)
    ax.text(0.1225, 0.630, "线索 1：比如阳光分", fontsize=9.8, color=C_SUB, ha="center", va="center", zorder=3)

    draw_rounded_box(ax, 0.055, 0.34, 0.135, 0.14, fc=C_BLUE_BG, ec="#8EB5D6", lw=1.8, radius=0.018, zorder=2)
    ax.text(0.1225, 0.432, "输入 x2 = 3", fontsize=13.5, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=3)
    ax.text(0.1225, 0.380, "线索 2：比如微风分", fontsize=9.8, color=C_SUB, ha="center", va="center", zorder=3)

    # 中央求和 + 偏置盒
    draw_rounded_box(ax, 0.295, 0.425, 0.135, 0.22, fc=C_PANEL_SOFT, ec=C_PINK_MID, lw=2.2, radius=0.022, zorder=2)
    ax.text(0.3625, 0.592, "加权求和 + 偏置", fontsize=11.5, fontweight="bold", color=C_PINK_DARK, ha="center", va="center", zorder=3)
    ax.text(0.3625, 0.530, "0×2 + 1×3 + 4", fontsize=12.5, fontweight="bold", color=C_TEXT, ha="center", va="center", zorder=3)
    ax.text(0.3625, 0.468, "= 7 分", fontsize=15, fontweight="bold", color=C_PINK_DARK, ha="center", va="center", zorder=3)

    # 偏置 bias 提示小卡片（下方指向求和盒）
    draw_rounded_box(ax, 0.285, 0.22, 0.155, 0.115, fc="#FFF8EB", ec="#E4B563", lw=1.6, radius=0.016, zorder=2)
    ax.text(0.3625, 0.295, "偏置 bias = +4", fontsize=12, fontweight="bold", color="#9C6310", ha="center", va="center", zorder=3)
    ax.text(0.3625, 0.248, "天生自带 4 分乐观底分", fontsize=9.8, color=C_SUB, ha="center", va="center", zorder=3)
    draw_arrow(ax, 0.3625, 0.338, 0.3625, 0.420, color="#D4952A", lw=2.0)

    # 权重连线 + 标签（居中放在连线上，不遮挡箭头头部）
    draw_arrow(ax, 0.193, 0.655, 0.292, 0.568, color="#9AA8B8", lw=2.0)
    draw_rounded_box(ax, 0.203, 0.638, 0.076, 0.058, fc="#F3F5F8", ec="#B8C2CC", lw=1.2, radius=0.01, zorder=4)
    ax.text(0.241, 0.667, "× w1 = 0\n(完全忽略)", fontsize=8.8, color="#5C6875", ha="center", va="center", zorder=5)

    draw_arrow(ax, 0.193, 0.415, 0.292, 0.502, color=C_PINK_MID, lw=2.6)
    draw_rounded_box(ax, 0.203, 0.376, 0.076, 0.058, fc=C_PINK_LIGHT, ec=C_PINK_MID, lw=1.3, radius=0.01, zorder=4)
    ax.text(0.241, 0.405, "× w2 = 1\n(重点参考)", fontsize=8.8, fontweight="bold", color=C_PINK_DARK, ha="center", va="center", zorder=5)

    # 右侧输出端：Sigmoid 转换器 + 输出概率
    draw_arrow(ax, 0.433, 0.535, 0.464, 0.535, color=C_PINK_DARK, lw=2.4)
    draw_rounded_box(ax, 0.468, 0.455, 0.115, 0.16, fc=C_GREEN_BG, ec="#63B496", lw=2.0, radius=0.018, zorder=2)
    ax.text(0.5255, 0.578, "sigmoid(7)", fontsize=12, fontweight="bold", color=C_GREEN, ha="center", va="center", zorder=3)
    ax.text(0.5255, 0.530, "百分比转换器\n压进 0~1 之间", fontsize=9.5, color=C_SUB, ha="center", va="center", zorder=3)
    ax.text(0.5255, 0.478, "= 0.999089", fontsize=12.5, fontweight="bold", color=C_GREEN, ha="center", va="center", zorder=3)

    # 输出解释气泡
    draw_rounded_box(ax, 0.459, 0.22, 0.132, 0.14, fc=C_PINK_LIGHT, ec=C_PINK_MID, lw=1.6, radius=0.016, zorder=2)
    ax.text(0.525, 0.320, "最终输出：99.9%", fontsize=11.5, fontweight="bold", color=C_PINK_DARK, ha="center", va="center", zorder=3)
    ax.text(0.525, 0.262, "裁判有 99.9% 的把握\n回答：“去野餐！”", fontsize=9.8, color=C_TEXT, ha="center", va="center", zorder=3)
    draw_arrow(ax, 0.5255, 0.452, 0.5255, 0.365, color=C_GREEN, lw=2.0)

    # 3. 右侧大图卡片：Sigmoid 真实函数曲线 + bias=-5 对比点
    draw_rounded_box(ax, 0.62, 0.145, 0.345, 0.695, fc=C_PANEL, ec=C_BORDER, lw=2.0, radius=0.025, zorder=1)
    ax.text(0.642, 0.805, "② 为什么 7 分会变成 0.999？", fontsize=14, fontweight="bold", color=C_PINK_DARK, va="center")
    ax.text(0.642, 0.766, "看 Sigmoid 曲线：把任意得分变成 (0, 1) 概率", fontsize=10.5, color=C_SUB, va="center")

    # 嵌入真实的 Matplotlib 数学曲线子图
    ax_plot = fig.add_axes([0.665, 0.23, 0.275, 0.48], facecolor="#FFFBFD")
    xs = np.linspace(-8.5, 9.5, 400)
    ys = 1.0 / (1.0 + np.exp(-xs))

    ax_plot.plot(xs, ys, color=C_PINK_MID, linewidth=3.0, zorder=3)
    ax_plot.axhline(0.5, color="#B8A3AE", linestyle="--", linewidth=1.2, zorder=1)
    ax_plot.axvline(0.0, color="#E6D5DD", linestyle=":", linewidth=1.1, zorder=1)
    ax_plot.fill_between(xs, 0.5, ys, where=(ys >= 0.5), color=C_PINK_LIGHT, alpha=0.38, zorder=1)

    # 标出当前点 (7, 0.999)
    y_cur = 1.0 / (1.0 + np.exp(-7.0))
    ax_plot.scatter([7.0], [y_cur], color=C_PINK_DARK, s=95, zorder=5, edgecolors="white", linewidth=1.8)
    ax_plot.annotate(
        f"当前：总分 = 7\n输出 = {y_cur:.4f}\n(接近 100% 肯定)",
        xy=(7.0, y_cur), xytext=(1.8, 0.68),
        fontsize=9.4, fontweight="bold", color=C_PINK_DARK,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF0F6", ec=C_PINK_MID, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_PINK_DARK, lw=1.5, connectionstyle="arc3,rad=-0.18"),
        zorder=6,
    )

    # 标出小实验对比点 bias = -5 -> x = -2, y = 0.119
    y_exp = 1.0 / (1.0 + np.exp(-(-2.0)))
    ax_plot.scatter([-2.0], [y_exp], color=C_BLUE, s=85, zorder=5, edgecolors="white", linewidth=1.8)
    ax_plot.annotate(
        f"若把 bias 改成 -5：\n总分 = -2，输出 = {y_exp:.3f}\n(跌破 0.5，改判否定!)",
        xy=(-2.0, y_exp), xytext=(-8.0, 0.28),
        fontsize=9.2, fontweight="bold", color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.35", fc=C_BLUE_BG, ec="#8EB5D6", lw=1.2),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.5, connectionstyle="arc3,rad=0.2"),
        zorder=6,
    )

    ax_plot.text(9.2, 0.52, "0.5 分界线", fontsize=8.8, color=C_SUB, ha="right", va="bottom")
    ax_plot.set_xlim(-8.5, 9.5)
    ax_plot.set_ylim(-0.05, 1.08)
    ax_plot.set_xlabel("加权总分 (w·x + b)", fontsize=10, color=C_TEXT)
    ax_plot.set_ylabel("输出概率 y", fontsize=10, color=C_TEXT)
    ax_plot.grid(True, linestyle="--", linewidth=0.6, color="#F2DCE5")
    for spine in ["top", "right"]:
        ax_plot.spines[spine].set_visible(False)
    for spine in ["bottom", "left"]:
        ax_plot.spines[spine].set_color("#C9A6B4")
    ax_plot.tick_params(colors=C_SUB, labelsize=9)

    # 4. 底部贯穿总结条
    draw_rounded_box(ax, 0.035, 0.035, 0.93, 0.078, fc=C_PINK_LIGHT, ec=C_PINK_MID, lw=1.8, radius=0.018, zorder=2)
    ax.text(
        0.5, 0.074,
        "核心理解：第 1 关的权重 w 和偏置 b 是我们手动写死的；第 2、3 关把几个神经元连成网，让它自己算误差并自动修改 w 和 b，这就是“AI 学习”！",
        fontsize=11.8, fontweight="bold", color=C_TEXT, ha="center", va="center", zorder=3,
    )

    fig.savefig(OUT_PATH, dpi=220, facecolor=C_BG)
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
