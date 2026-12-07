# -*- coding: utf-8 -*-
"""含噪场景显著性检验（n=5）——回应第 6 轮审稿意见 2。

仅训练所需组件（LSTM 预测器 + DRL+Pred 编排器 + DRL+UA 编排器），
在 5 个独立评估种子上重跑预测噪声敏感性实验，并对 DRL+UA 与 DRL+Pred
逐噪声等级做配对 t 检验，提升统计检验功效。

运行：python run_noise_significance.py
输出：data/noise_significance.csv、data/noise_ttest_n5.json
"""

import csv
import json
import os

import numpy as np
from scipy import stats as _st

from config import C
from sim import Env
from agents import NoisyPredictor, build_proactive_scheduler, build_ua_scheduler, PPOAgent
from run import train_predictor, train_ppo, simulate

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
N_RUNS = 5
SEEDS = [C.SEED + i for i in range(N_RUNS)]


def main():
    np.random.seed(C.SEED)
    print("[1/3] 训练 LSTM 预测器 ...")
    predictor = train_predictor(seed=C.SEED)
    sched_pro = build_proactive_scheduler(predictor, allow_migrate=False)
    sched_ua = build_ua_scheduler(predictor, allow_migrate=False)

    print("[2/3] 训练 DRL+Pred 与 DRL+UA 编排器 ...")
    agent_hyb = PPOAgent(seed=C.SEED + 1)
    train_ppo(agent_hyb, scheduler=sched_pro, seed=C.SEED + 1)
    agent_ua = PPOAgent(seed=C.SEED + 3)
    train_ppo(agent_ua, scheduler=sched_ua, seed=C.SEED + 3)

    print(f"[3/3] 噪声敏感性评估（n={N_RUNS}）...")
    rows = []
    ttest_out = {}
    for noise in C.NOISE_LEVELS:
        delays_p, slas_p, delays_u, slas_u = [], [], [], []
        for run, seed in enumerate(SEEDS):
            noisy_p = NoisyPredictor(predictor, noise=noise, seed=7 + run)
            noisy_u = NoisyPredictor(predictor, noise=noise, seed=7 + run)
            sp = build_proactive_scheduler(noisy_p, allow_migrate=False)
            sua = build_ua_scheduler(noisy_u, allow_migrate=False)
            env_p = Env(seed=seed)
            rep_p = simulate(env_p, "drl_pred", agent=agent_hyb, scheduler=sp,
                             train=False)
            env_u = Env(seed=seed)
            rep_u = simulate(env_u, "drl_pred", agent=agent_ua, scheduler=sua,
                             train=False)
            slas_p.append(rep_p["sla_rate"])
            delays_p.append(rep_p["avg_delay"])
            slas_u.append(rep_u["sla_rate"])
            delays_u.append(rep_u["avg_delay"])

        row = {"noise": noise,
               "DRL+Pred_sla": float(np.mean(slas_p)),
               "DRL+UA_sla": float(np.mean(slas_u)),
               "DRL+Pred_delay": float(np.mean(delays_p)),
               "DRL+UA_delay": float(np.mean(delays_u))}
        rows.append(row)

        ntt = {}
        for metric, a, b in (("sla_rate", slas_u, slas_p),
                             ("avg_delay", delays_u, delays_p)):
            t, p = _st.ttest_rel(a, b)
            ntt[metric] = {"t": float(t), "p": float(p)}
        ttest_out[str(noise)] = ntt
        print(f"    noise={noise}: Pred_sla={row['DRL+Pred_sla']:.4f} "
              f"UA_sla={row['DRL+UA_sla']:.4f} | sla p={ntt['sla_rate']['p']:.4f} "
              f"delay p={ntt['avg_delay']['p']:.4f}")

    with open(os.path.join(DATA_DIR, "noise_significance.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(DATA_DIR, "noise_ttest_n5.json"), "w") as f:
        json.dump(ttest_out, f, indent=2)

    print("完成，结果保存至 data/noise_significance.csv、data/noise_ttest_n5.json")


if __name__ == "__main__":
    main()
