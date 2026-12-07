# -*- coding: utf-8 -*-
"""状态采样周期/信息滞后敏感性实验（回应第 4 轮意见 4、意见 8）。

在预测噪声 σ=0.3、贪心路由下，扫描状态信息滞后时隙数 lag ∈ {0,1,2,3,5}，
对比纯主动调度与 UA 调度。lag 表示调度器可见的最近观测滞后时隙数，用于刻画
状态采集周期/信息滞后对调度性能的影响。

运行：python run_sampling.py
输出：data/sampling.csv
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


def main():
    np.random.seed(C.SEED)
    print("[1/2] 训练 LSTM 预测器 ...")
    predictor = train_predictor(seed=C.SEED)
    lags = [0, 1, 2, 3, 5]

    print("[2/2] 评估不同信息滞后下的纯主动 vs UA（σ=0.3，贪心路由）...")
    rows = []
    for lag in lags:
        slas_pro, delays_pro, slas_ua, delays_ua = [], [], [], []
        for run, seed in enumerate(eval_seeds()):
            noisy_pro = NoisyPredictor(predictor, noise=0.3, seed=7 + run)
            noisy_ua = NoisyPredictor(predictor, noise=0.3, seed=7 + run)
            sp = build_proactive_scheduler(noisy_pro, allow_migrate=False, lag=lag)
            sua = build_ua_scheduler(noisy_ua, allow_migrate=False, lag=lag)
            env_p = Env(seed=seed)
            rep_p = simulate(env_p, "pred", scheduler=sp, train=False)
            env_u = Env(seed=seed)
            rep_u = simulate(env_u, "pred", scheduler=sua, train=False)
            slas_pro.append(rep_p["sla_rate"])
            delays_pro.append(rep_p["avg_delay"])
            slas_ua.append(rep_u["sla_rate"])
            delays_ua.append(rep_u["avg_delay"])
        row = {"lag": lag,
               "proactive_sla": float(np.mean(slas_pro)),
               "proactive_delay": float(np.mean(delays_pro)),
               "ua_sla": float(np.mean(slas_ua)),
               "ua_delay": float(np.mean(delays_ua))}
        rows.append(row)
        print(f"    lag={lag}: Pro SLA={row['proactive_sla']:.4f} "
              f"UA SLA={row['ua_sla']:.4f} Pro delay={row['proactive_delay']:.2f} "
              f"UA delay={row['ua_delay']:.2f}")

    with open(os.path.join(DATA_DIR, "sampling.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("完成，结果保存至 data/sampling.csv")


if __name__ == "__main__":
    main()
