# -*- coding: utf-8 -*-
"""拓扑规模可扩展性实验（统一评估协议，回应第 4 轮意见 7）。

24 边缘节点拓扑上，以贪心路由 + 纯主动/UA 调度对比 SLA 与延迟；12 节点数据直接
复用 run_uncertainty.py 输出的 uncertainty.csv（协议完全一致：σ=0.3、贪心路由、
LSTM(seed=C.SEED)、统一评估种子、独立噪声实例）。

运行：python run_scale.py
输出：data/scale.csv（12 与 24 节点）
"""

import csv
import os

import numpy as np

from config import C, eval_seeds

# 在导入 nets / sim 前设置拓扑规模（24 边缘 + 1 中心云）
C.N_EDGE = 24
C.N_NODES = C.N_EDGE + 1

from sim import Env  # noqa: E402
from agents import NoisyPredictor, build_proactive_scheduler, build_ua_scheduler  # noqa: E402
from run import train_predictor, simulate  # noqa: E402

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def evaluate(predictor, sched_builder, seeds):
    slas, delays = [], []
    for run, seed in enumerate(seeds):
        noisy = NoisyPredictor(predictor, noise=0.3, seed=7 + run)
        sched = sched_builder(noisy)
        env = Env(seed=seed)
        rep = simulate(env, "pred", scheduler=sched, train=False)
        slas.append(rep["sla_rate"])
        delays.append(rep["avg_delay"])
    return float(np.mean(slas)), float(np.mean(delays))


def main():
    np.random.seed(C.SEED)
    seeds = eval_seeds()
    print(f"[1/2] 在 {C.N_EDGE} 边缘节点拓扑上训练 LSTM 预测器 ...")
    predictor = train_predictor(seed=C.SEED)

    print("[2/2] 评估 24 节点（σ=0.3，贪心路由）...")
    rows = []
    for name, builder in [("Proactive", lambda n: build_proactive_scheduler(n, allow_migrate=False)),
                          ("UA-EMA", lambda n: build_ua_scheduler(n, allow_migrate=False))]:
        sla, delay = evaluate(predictor, builder, seeds)
        rows.append({"n_edge": C.N_EDGE, "method": name,
                     "sla_rate": sla, "avg_delay": delay})
        print(f"    {C.N_EDGE}-edge {name}: SLA={sla:.4f} delay={delay:.2f}ms")

    # 12 节点数据复用 uncertainty.csv（协议一致）
    unc_path = os.path.join(DATA_DIR, "uncertainty.csv")
    if os.path.exists(unc_path):
        unc = {}
        with open(unc_path, newline="") as f:
            for r in csv.DictReader(f):
                unc[r["method"]] = r
        for name in ("Proactive", "UA-EMA"):
            rows.insert(0 if name == "Proactive" else 1,
                        {"n_edge": 12, "method": name,
                         "sla_rate": float(unc[name]["sla_rate"]),
                         "avg_delay": float(unc[name]["avg_delay"])})
            print(f"    12-edge {name}: SLA={unc[name]['sla_rate']} "
                  f"delay={unc[name]['avg_delay']}ms（复用 uncertainty.csv）")
    else:
        print("    警告：未找到 uncertainty.csv，跳过 12 节点数据")

    with open(os.path.join(DATA_DIR, "scale.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n_edge", "method", "sla_rate", "avg_delay"])
        w.writeheader()
        w.writerows(rows)
    print("完成，结果保存至 data/scale.csv")


if __name__ == "__main__":
    main()
