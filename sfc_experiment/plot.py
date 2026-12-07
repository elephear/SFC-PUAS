# -*- coding: utf-8 -*-
"""结果可视化：读取 data/*.csv 生成论文图表（PNG，300 dpi）。

字体与正文保持一致：中文用宋体（SimSun），西文与数字用 Times New Roman；
线型/标记黑白可区分。** 包在 $...$ 中的部分是行内数学式，matplotlib 会按
mathtext 渲染，故本文件中直接用普通文本表达变量（如 sigma、U）。
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["SimSun", "Times New Roman"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9
plt.rcParams["axes.linewidth"] = 0.8

DATA = os.path.join(os.path.dirname(__file__), "data")
FIGS = os.path.join(os.path.dirname(__file__), "figs")
os.makedirs(FIGS, exist_ok=True)

MAIN = ["Greedy", "DQN", "GCN-DQN", "DRL-only", "Pred-only", "DRL+Pred", "DRL+UA"]
STYLES = {
    "DRL-only": dict(marker="o", linestyle="-", color="#1f4e79"),
    "DRL+Pred": dict(marker="s", linestyle="--", color="#2e7d32"),
    "DRL+UA": dict(marker="^", linestyle="-", color="#c0392b"),
}


def _load_results():
    rows = {}
    with open(os.path.join(DATA, "results.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows[r["name"]] = r
    return rows


def _load_csv(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fig_load_delay():
    rows = {float(r["arrival_scale"]): r for r in _load_csv("load_sweep.csv")}
    if not rows:
        return
    scales = sorted(rows)
    methods = ["Greedy", "DRL-only", "Pred-only", "DRL+Pred", "DRL+UA"]
    styles = {
        "Greedy": dict(marker="x", linestyle=":", color="#7f7f7f"),
        "DRL-only": dict(marker="o", linestyle="-", color="#1f4e79"),
        "Pred-only": dict(marker="v", linestyle="-.", color="#8e44ad"),
        "DRL+Pred": dict(marker="s", linestyle="--", color="#2e7d32"),
        "DRL+UA": dict(marker="^", linestyle="-", color="#c0392b"),
    }
    plt.figure(figsize=(5.4, 3.6))
    for m in methods:
        y = [float(rows[s][m]) for s in scales]
        plt.plot(scales, y, label=m, linewidth=1.4, markersize=4.5, **styles[m])
    plt.xlabel("到达率缩放系数")
    plt.ylabel("平均端到端延迟 (ms)")
    plt.xticks(scales)
    plt.legend(frameon=False, fontsize=8)
    plt.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_load_delay.png"), dpi=300)
    plt.close()


def fig_convergence():
    series = {}
    for r in _load_csv("convergence.csv"):
        series.setdefault(r["method"], []).append(
            (int(r["steps"]), float(r["reward"])))
    if not series:
        return
    plt.figure(figsize=(5.4, 3.6))
    for m in ("DRL-only", "DRL+Pred", "DRL+UA"):
        pts = series.get(m)
        if not pts:
            continue
        xs = [x for x, _ in pts]
        ys = [y for _, y in pts]
        st = STYLES[m]
        plt.plot(xs, ys, label=m, linewidth=1.3, markersize=4,
                 markevery=max(1, len(xs) // 10), **st)
    plt.xlabel("训练步数")
    plt.ylabel("平均即时奖励（每1000步）")
    plt.legend(frameon=False, fontsize=8)
    plt.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_convergence.png"), dpi=300)
    plt.close()


def fig_ablation():
    rows = _load_results()
    abl = ["w/o Prediction", "w/o DRL", "w/o Uncertainty", "UA-oracle", "DRL+UA"]
    labels = ["无预测", "无DRL编排", "无不确定性感知", "非因果UA", "完整（DRL+UA）"]
    abl = [a for a in abl if a in rows]
    labels = labels[:len(abl)]
    delays = [float(rows[a]["avg_delay"]) for a in abl]
    slas = [float(rows[a]["sla_rate"]) * 100 for a in abl]
    x = np.arange(len(abl))
    w = 0.36
    plt.figure(figsize=(5.6, 3.6))
    ax1 = plt.gca()
    ax1.bar(x - w / 2, delays, w, label="平均延迟 (ms)", color="#8fb4d9",
            edgecolor="#1f4e79", linewidth=0.6)
    ax1.set_ylabel("平均端到端延迟 (ms)")
    ax1.set_ylim(min(delays) * 0.9, max(delays) * 1.06)
    ax2 = ax1.twinx()
    ax2.bar(x + w / 2, slas, w, label="SLA违例率 (%)", color="#f0b27a",
            edgecolor="#b9770e", linewidth=0.6)
    ax2.set_ylabel("SLA违例率 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_ablation.png"), dpi=300)
    plt.close()


def fig_architecture():
    """图 1：整体架构图。"""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#dce9f7", ec="#2f5b8f"):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                           linewidth=1.0, edgecolor=ec, facecolor=fc)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8, color="#1a1a1a")

    def arrow(p1, p2, text=None, dy=0.12):
        a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11,
                            linewidth=0.9, color="#444444")
        ax.add_patch(a)
        if text:
            ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + dy, text,
                    ha="center", va="bottom", fontsize=7, color="#333333")

    box(1.2, 0.5, 9.6, 1.0,
        "边缘计算网络：1 个中心云节点 + N 个边缘节点；链路传播延迟 d(i,j)；"
        "VNF 实例部署于节点", fc="#e8f0e3", ec="#4a7a3a")
    box(0.6, 2.4, 3.2, 1.3, "监控模块\n周期采集节点 CPU/内存利用率\n与活跃 SFC 端到端延迟")
    box(4.4, 2.4, 3.2, 1.3, "预测模块\n双层 LSTM 短期负载预测\n输出未来 H 个时隙到达率")
    box(0.6, 4.9, 3.2, 1.4, "DRL 编排器（PPO）\nVNF 放置与路由决策\n行为克隆初始化 + 在线微调")
    box(4.4, 4.9, 4.2, 1.4, "不确定性感知调度器（UA）\n预测误差 EMA + 主动/反应连续切换\n"
                            "扩缩容决策（目标实例数）")

    arrow((2.2, 2.4), (2.2, 1.5))
    arrow((6.0, 2.4), (6.0, 1.5))
    arrow((2.2, 3.7), (2.2, 4.9), "状态 s(t)")
    arrow((4.4, 3.1), (2.2, 3.1))
    arrow((2.8, 3.1), (4.4, 3.1), "历史观测")
    arrow((6.0, 3.7), (6.5, 4.9), "预测值 + 不确定性 U(t)")
    arrow((3.8, 5.6), (9.5, 1.5), "路由决策")
    arrow((6.5, 4.9), (7.5, 1.5), "扩缩容决策")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_architecture.png"), dpi=300)
    plt.close()


def fig_noise():
    """图 2：预测噪声下的 SLA 违例率与平均延迟（双面板）。"""
    rows = _load_csv("noise_sweep.csv")
    if not rows:
        return
    noise = [float(r["noise"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    for key, label, st in (("DRL+Pred_sla", "DRL+Pred", STYLES["DRL+Pred"]),
                           ("DRL+UA_sla", "DRL+UA", STYLES["DRL+UA"])):
        ax.plot(noise, [float(r[key]) * 100 for r in rows], label=label,
                linewidth=1.4, markersize=4.5, **st)
    ax.set_xlabel("预测噪声标准差 σ")
    ax.set_ylabel("SLA违例率 (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)

    ax = axes[1]
    for key, label, st in (("DRL+Pred_delay", "DRL+Pred", STYLES["DRL+Pred"]),
                           ("DRL+UA_delay", "DRL+UA", STYLES["DRL+UA"])):
        ax.plot(noise, [float(r[key]) for r in rows], label=label,
                linewidth=1.4, markersize=4.5, **st)
    ax.set_xlabel("预测噪声标准差 σ")
    ax.set_ylabel("平均端到端延迟 (ms)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_noise.png"), dpi=300)
    plt.close()


def print_tables():
    rows = _load_results()
    print("表：不同方法的性能对比")
    print("%-12s%12s%14s%14s%14s%12s" % ("方法", "平均延迟(ms)", "接受率(%)",
                                         "资源利用率(%)", "SLA违例率(%)", "功率(W)"))
    for m in MAIN:
        r = rows[m]
        print("%-12s%12.2f%14.2f%14.2f%14.2f%12.1f" % (
            m, float(r["avg_delay"]), float(r["accept_rate"]) * 100,
            float(r["util"]) * 100, float(r["sla_rate"]) * 100,
            float(r["avg_power"])))


def main():
    print("生成图表 ...")
    fig_architecture()
    fig_load_delay()
    fig_convergence()
    fig_ablation()
    fig_noise()
    print_tables()
    print("图表已保存至 sfc_experiment/figs/")


if __name__ == "__main__":
    main()
