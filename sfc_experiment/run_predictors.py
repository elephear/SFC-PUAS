# -*- coding: utf-8 -*-
"""预测器对比实验：LSTM / GRU / 注意力模型的预测精度与 UA 机制通用性。"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from config import C
from sim import Env
from agents import NoisyPredictor, build_proactive_scheduler, build_ua_scheduler
from run import train_predictor, eval_mae, simulate

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def main():
    pred_rows = []
    for kind in ["lstm", "gru", "attn"]:
        pred_k = train_predictor(seed=C.SEED + 5, kind=kind)
        mae1, maeH = eval_mae(pred_k)
        noisy_k = NoisyPredictor(pred_k, noise=0.3, seed=7)
        sp_k = build_proactive_scheduler(noisy_k, allow_migrate=True)
        sua_k = build_ua_scheduler(noisy_k, allow_migrate=True)
        sla_pro, sla_ua = [], []
        for run in range(max(1, C.N_RUNS - 1)):
            env = Env(seed=C.SEED + run + 40)
            rep_pro = simulate(env, "pred", scheduler=sp_k, train=False)
            env2 = Env(seed=C.SEED + run + 40)
            rep_ua = simulate(env2, "pred", scheduler=sua_k, train=False)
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
