# -*- coding: utf-8 -*-
"""预测器对比实验：LSTM / GRU / 注意力模型的预测精度与 UA 机制通用性。

统一评估协议（与 run.py 第 7 步一致）：LSTM 使用与主实验相同的训练种子
（seed=C.SEED），GRU/注意力使用独立种子；每个 run 独立构造 NoisyPredictor，
评估共用 eval_seeds()。

运行：python run_predictors.py
输出：data/predictors.csv
"""

import csv
import os

import numpy as np

from config import C, eval_seeds
from sim import Env
from agents import NoisyPredictor, build_proactive_scheduler, build_ua_scheduler
from run import train_predictor, eval_mae, simulate

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def main():
    np.random.seed(C.SEED)
    seeds = eval_seeds()
    pred_rows = []
    for kind in ["lstm", "gru", "attn"]:
        pred_k = train_predictor(seed=C.SEED if kind == "lstm" else C.SEED + 5,
                                 kind=kind)
        mae1, maeH = eval_mae(pred_k)
        sla_pro, sla_ua = [], []
        for run, seed in enumerate(seeds):
            noisy_pro = NoisyPredictor(pred_k, noise=0.3, seed=7 + run)
            noisy_ua = NoisyPredictor(pred_k, noise=0.3, seed=7 + run)
            sp_k = build_proactive_scheduler(noisy_pro, allow_migrate=False)
            sua_k = build_ua_scheduler(noisy_ua, allow_migrate=False)
            env_pro = Env(seed=seed)
            rep_pro = simulate(env_pro, "pred", scheduler=sp_k, train=False)
            env_ua = Env(seed=seed)
            rep_ua = simulate(env_ua, "pred", scheduler=sua_k, train=False)
            sla_pro.append(rep_pro["sla_rate"])
            sla_ua.append(rep_ua["sla_rate"])
        row = {"predictor": kind, "mae_1step": mae1, "mae_Hstep": maeH,
               "sla_proactive": float(np.mean(sla_pro)),
               "sla_ua": float(np.mean(sla_ua))}
        pred_rows.append(row)
        print(f"    {kind}: MAE_1={mae1:.4f} MAE_H={maeH:.4f} "
              f"SLA(主动)={row['sla_proactive']:.4f} SLA(UA)={row['sla_ua']:.4f}")

    with open(os.path.join(DATA_DIR, "predictors.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_rows)
    print("预测器对比结果已保存至 predictors.csv")


if __name__ == "__main__":
    main()
