# -*- coding: utf-8 -*-
"""UA 超参数敏感性实验（统一评估协议，回应第 4 轮意见 7）。

扫描 EMA 系数 α 与切换阈值 τ，并与纯主动式基线对比。所有评估共用 eval_seeds()，
每个 run 独立构造 NoisyPredictor（噪声种子随 run 递增），保证与 run.py 中预测器
对比实验、run_uncertainty.py、run_scale.py 的"σ=0.3 + 贪心路由 + LSTM + UA 默认
参数"配置给出完全一致的结果。

运行：python run_sensitivity.py
输出：data/sensitivity_alpha.csv、data/sensitivity_tau.csv
"""

import csv
import os

import numpy as np

from config import C, eval_seeds
from sim import Env
from agents import NoisyPredictor, build_proactive_scheduler, build_ua_scheduler
from run import train_predictor, simulate

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def _noisy(predictor, run):
    return NoisyPredictor(predictor, noise=0.3, seed=7 + run)


def eval_scheduler(predictor, sched_builder, seeds):
    """在统一评估种子上评估一组调度器，返回 (平均SLA, 平均延迟)。"""
    slas, delays = [], []
    for run, seed in enumerate(seeds):
        sched = sched_builder(_noisy(predictor, run))
        env = Env(seed=seed)
        rep = simulate(env, "pred", scheduler=sched, train=False)
        slas.append(rep["sla_rate"])
        delays.append(rep["avg_delay"])
    return float(np.mean(slas)), float(np.mean(delays))


def main():
    np.random.seed(C.SEED)
    seeds = eval_seeds()
    print("[1/3] 训练 LSTM 预测器 ...")
    predictor = train_predictor(seed=C.SEED)

    print("[2/3] 评估纯主动式基线（σ=0.3，贪心路由）...")
    base_sla, base_delay = eval_scheduler(
        predictor, lambda n: build_proactive_scheduler(n, allow_migrate=False), seeds)
    print(f"    纯主动基线: SLA={base_sla:.4f} delay={base_delay:.2f}ms")

    print("[3/3] α 扫描 ...")
    alphas = [0.02, 0.05, 0.10, 0.20]
    alpha_rows = []
    for a in alphas:
        sla, delay = eval_scheduler(
            predictor,
            lambda n, a=a: build_ua_scheduler(n, allow_migrate=False, alpha=a,
                                              tau_low=C.UA_TAU_LOW,
                                              tau_high=C.UA_TAU_HIGH),
            seeds)
        alpha_rows.append({"alpha": a, "sla_rate": sla, "avg_delay": delay,
                           "baseline_sla": base_sla, "baseline_delay": base_delay})
        print(f"    alpha={a}: SLA={sla:.4f} delay={delay:.2f}ms")

    with open(os.path.join(DATA_DIR, "sensitivity_alpha.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(alpha_rows[0].keys()))
        w.writeheader()
        w.writerows(alpha_rows)

    print("[3/3] τ 扫描（固定 α=0.05，τ_high=1.5·τ_low）...")
    tau_lows = [0.30, 0.40, 0.50, 0.60]
    tau_rows = []
    for tl in tau_lows:
        th = 1.5 * tl
        sla, delay = eval_scheduler(
            predictor,
            lambda n, tl=tl, th=th: build_ua_scheduler(n, allow_migrate=False,
                                                       alpha=C.UA_ALPHA,
                                                       tau_low=tl, tau_high=th),
            seeds)
        tau_rows.append({"tau_low": tl, "tau_high": round(th, 2),
                         "sla_rate": sla, "avg_delay": delay,
                         "baseline_sla": base_sla, "baseline_delay": base_delay})
        print(f"    tau=({tl},{th:.2f}): SLA={sla:.4f} delay={delay:.2f}ms")

    with open(os.path.join(DATA_DIR, "sensitivity_tau.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tau_rows[0].keys()))
        w.writeheader()
        w.writerows(tau_rows)

    print("完成，敏感性结果已保存至 sfc_experiment/data/")


if __name__ == "__main__":
    main()
