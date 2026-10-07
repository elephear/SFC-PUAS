# -*- coding: utf-8 -*-
"""结果可视化：读取 data/*.csv 生成论文图表（PNG）。"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA = os.path.join(os.path.dirname(__file__), "data")
FIGS = os.path.join(os.path.dirname(__file__), "figs")
os.makedirs(FIGS, exist_ok=True)

MAIN = ["Greedy", "DRL-only", "Pred-only", "DRL+Pred"]


def _load_results():
    rows = {}
    with open(os.path.join(DATA, "results.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows[r["name"]] = r
    return rows


def _load_sweep():
    rows = {}
    with open(os.path.join(DATA, "load_sweep.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows[float(r["arrival_scale"])] = r
    return rows


def fig_load_delay():
    rows = _load_sweep()
    scales = sorted(rows)
    markers = ["o", "s", "^", "D"]
    plt.figure(figsize=(6, 4))
    for m, mk in zip(MAIN, markers):
        y = [float(rows[s][m]) for s in scales]
        plt.plot(scales, y, marker=mk, label=m, linewidth=1.5)
    plt.xlabel("到达率缩放系数 (arrival scale)")
    plt.ylabel("平均端到端延迟 (ms)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_load_delay.png"), dpi=160)
    plt.close()


def fig_convergence():
    drl, hyb = [], []
    with open(os.path.join(DATA, "convergence.csv"), newline="") as f:
        for r in csv.DictReader(f):
            (drl if r["method"] == "DRL-only" else hyb).append(
                (int(r["steps"]), float(r["reward"])))
    plt.figure(figsize=(6, 4))
    if drl:
        plt.plot([x for x, _ in drl], [y for _, y in drl], label="DRL-only")
    if hyb:
        plt.plot([x for x, _ in hyb], [y for _, y in hyb], label="DRL+Pred")
    plt.xlabel("训练步数 (steps)")
    plt.ylabel("平均即时奖励")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_convergence.png"), dpi=160)
    plt.close()


def fig_ablation():
    rows = _load_results()
    abl = ["w/o Prediction", "w/o DRL", "w/o Migration", "DRL+Pred"]
    labels = ["无预测", "无DRL", "无迁移", "完整(DRL+Pred)"]
    delays = [float(rows[a]["avg_delay"]) for a in abl]
    accepts = [float(rows[a]["accept_rate"]) * 100 for a in abl]
    x = np.arange(len(abl))
    w = 0.35
    plt.figure(figsize=(6, 4))
    ax1 = plt.gca()
    b1 = ax1.bar(x - w / 2, delays, w, label="平均延迟(ms)", color="steelblue")
    ax1.set_ylabel("平均延迟 (ms)")
    ax2 = ax1.twinx()
    b2 = ax2.bar(x + w / 2, accepts, w, label="接受率(%)", color="darkorange")
    ax2.set_ylabel("请求接受率 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_ablation.png"), dpi=160)
    plt.close()


def fig_noise_sweep():
    rows = []
    with open(os.path.join(DATA, "noise_sweep.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        return
    noise = [float(r["noise"]) for r in rows]
    plt.figure(figsize=(6, 4))
    for m, color in [("DRL+Pred_delay", "steelblue"), ("DRL+UA_delay", "darkorange")]:
        y = [float(r[m]) for r in rows]
        plt.plot(noise, y, marker="o" if "UA" in m else "s",
                 label=m.replace("_delay", ""), color=color)
    plt.xlabel("预测噪声等级 (noise σ)")
    plt.ylabel("平均端到端延迟 (ms)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_noise_sweep.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(6, 4))
    for m in ["DRL+Pred_sla", "DRL+UA_sla"]:
        y = [float(r[m]) * 100 for r in rows]
        plt.plot(noise, y, marker="o", label=m.replace("_sla", ""))
    plt.xlabel("预测噪声等级 (noise σ)")
    plt.ylabel("SLA 违例率 (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig_noise_sla.png"), dpi=160)
    plt.close()


def print_tables():
    rows = _load_results()
    print("表1 不同方法的性能对比")
    print(f"{'方法':<14}{'平均延迟(ms)':>14}{'接受率(%)':>12}{'资源利用率(%)':>16}{'SLA违例率(%)':>16}")
    for m in MAIN:
        r = rows[m]
        print(f"{m:<14}{float(r['avg_delay']):>14.2f}{float(r['accept_rate'])*100:>12.2f}"
              f"{float(r['util'])*100:>16.2f}{float(r['sla_rate'])*100:>16.2f}")
    print()
    print("表3 消融实验结果")
    abl = ["w/o Prediction", "w/o DRL", "w/o Migration", "DRL+Pred"]
    for a in abl:
        r = rows[a]
        print(f"{a:<14}{float(r['avg_delay']):>14.2f}{float(r['accept_rate'])*100:>12.2f}"
              f"{float(r['util'])*100:>16.2f}")


def main():
    print("生成图表 ...")
    fig_load_delay()
    fig_convergence()
    fig_ablation()
    fig_noise_sweep()
    print_tables()
    print("图表已保存至 sfc_experiment/figs/")


if __name__ == "__main__":
    main()
