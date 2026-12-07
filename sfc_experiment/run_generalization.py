# -*- coding: utf-8 -*-
"""训练/测试拓扑不一致泛化实验（回应第 4 轮意见 8）。

在训练拓扑（seed=C.SEED 生成的拓扑与负载轨迹）上训练 LSTM 预测器与 PPO 编排器
（DRL+UA），随后在训练拓扑与多个重新生成的不同测试拓扑（不同随机种子）上评估，
考察"训练拓扑 ≠ 测试拓扑"时的性能退化幅度。

运行：python run_generalization.py
输出：data/generalization.csv
"""

import csv
import os

import numpy as np

from config import C, eval_seeds
from sim import Env
from agents import (PPOAgent, build_reactive_scheduler, build_proactive_scheduler,
                    build_ua_scheduler)
from run import train_predictor, train_ppo, simulate

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

TEST_SEEDS = [999, 1000, 1001]


def main():
    np.random.seed(C.SEED)
    print("[1/3] 在训练拓扑上训练 LSTM 预测器 ...")
    predictor = train_predictor(seed=C.SEED)
    sched_react = build_reactive_scheduler()
    sched_pro = build_proactive_scheduler(predictor, allow_migrate=False)
    sched_ua = build_ua_scheduler(predictor, allow_migrate=False)

    print("[2/3] 在训练拓扑上训练 PPO 编排器（DRL+UA）...")
    agent_ua = PPOAgent(seed=C.SEED + 3)
    train_ppo(agent_ua, scheduler=sched_ua, seed=C.SEED + 3)

    print("[3/3] 在训练拓扑与测试拓扑上评估 DRL+UA ...")
    def _run(seeds):
        slas, delays, utils = [], [], []
        for seed in seeds:
            env = Env(seed=seed)
            rep = simulate(env, "drl_pred", agent=agent_ua, scheduler=sched_ua,
                           train=False)
            slas.append(rep["sla_rate"])
            delays.append(rep["avg_delay"])
            utils.append(rep["util"])
        return (float(np.mean(slas)), float(np.mean(delays)), float(np.mean(utils)))

    train_sla, train_delay, train_util = _run(eval_seeds())
    rows = [{"topology": "train", "sla_rate": train_sla, "avg_delay": train_delay,
             "util": train_util}]
    print(f"    train-topo: SLA={train_sla:.4f} delay={train_delay:.2f} util={train_util:.3f}")

    for seed in TEST_SEEDS:
        sla, delay, util = _run([seed])
        rows.append({"topology": f"test_{seed}", "sla_rate": sla,
                     "avg_delay": delay, "util": util})
        print(f"    test-topo({seed}): SLA={sla:.4f} delay={delay:.2f} util={util:.3f}")

    # 汇总测试拓扑均值
    test_rows = [r for r in rows if r["topology"].startswith("test")]
    if test_rows:
        avg = {"topology": "test_avg",
               "sla_rate": float(np.mean([r["sla_rate"] for r in test_rows])),
               "avg_delay": float(np.mean([r["avg_delay"] for r in test_rows])),
               "util": float(np.mean([r["util"] for r in test_rows]))}
        rows.append(avg)
        print(f"    test-topo(均值): SLA={avg['sla_rate']:.4f} "
              f"delay={avg['avg_delay']:.2f} util={avg['util']:.3f}")

    with open(os.path.join(DATA_DIR, "generalization.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["topology", "sla_rate", "avg_delay", "util"])
        w.writeheader()
        w.writerows(rows)
    print("完成，结果保存至 data/generalization.csv")


if __name__ == "__main__":
    main()
