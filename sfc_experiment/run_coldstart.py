# -*- coding: utf-8 -*-
"""补充实验（回应 6.2 局限第 2、3 条）：

阶段 A —— VNF 冷启动时延的影响
    在仿真器中引入 STARTUP_SLOTS（新建实例在若干时隙内不提供容量，但立即
    占用 CPU/内存并计入空闲功率），扫描 0/1/2/3 个时隙（0/10/20/30 s），
    对比 DRL+Pred 与 DRL+UA 的 SLA 违例率、平均时延与平均功率。
阶段 B —— 统计功效
    把独立运行次数由 3 提高到 10，对干净场景与 σ=0.3 含噪场景做配对 t 检验，
    报告均值差、95% 置信区间、Cohen's d 与 p 值。

运行：python run_coldstart.py
输出：data/coldstart.csv、data/powertest.csv
"""

import csv
import os

import numpy as np
from scipy import stats as _st

from config import C
from sim import Env
from agents import (NoisyPredictor, PPOAgent,
                    build_proactive_scheduler, build_ua_scheduler)
from run import simulate, train_predictor, train_ppo

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
STARTUPS = [0, 1, 2, 3]          # 冷启动时隙数（0/10/20/30 s）
COLD_NOISE = 0.3                 # 冷启动实验的预测噪声等级
COLD_RUNS = 3                    # 冷启动实验独立运行次数
SIG_RUNS = 10                    # 统计功效实验独立运行次数
SIG_SCENARIOS = [0.0, 0.3, 0.4]  # 统计功效实验的噪声等级


def write_csv(name, rows):
    path = os.path.join(DATA_DIR, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("  ->", path)


def train_models():
    """训练一次预测器与两个编排器（训练阶段不启用冷启动，作为理想条件）。"""
    C.STARTUP_SLOTS = 0
    np.random.seed(C.SEED)
    print("[1/3] 训练 LSTM 预测器 ...", flush=True)
    predictor = train_predictor(seed=C.SEED)

    print("[2/3] 训练 DRL+Pred / DRL+UA 编排器 ...", flush=True)
    sched_pro = build_proactive_scheduler(predictor, allow_migrate=False)
    agent_pro = PPOAgent(seed=C.SEED + 1)
    train_ppo(agent_pro, scheduler=sched_pro, seed=C.SEED + 1)

    sched_ua = build_ua_scheduler(predictor, allow_migrate=False)
    agent_ua = PPOAgent(seed=C.SEED + 3)
    train_ppo(agent_ua, scheduler=sched_ua, seed=C.SEED + 3)
    return predictor, agent_pro, agent_ua


def stage_coldstart(predictor, agent_pro, agent_ua):
    print("[3/3-A] 冷启动时延扫描（σ=%.1f, n=%d）..." % (COLD_NOISE, COLD_RUNS),
          flush=True)
    rows = []
    for s in STARTUPS:
        C.STARTUP_SLOTS = s
        acc = {"pred": [], "ua": []}
        for run in range(COLD_RUNS):
            seed = C.SEED + run
            np_p = NoisyPredictor(predictor, noise=COLD_NOISE, seed=7 + run)
            np_u = NoisyPredictor(predictor, noise=COLD_NOISE, seed=7 + run)
            sp = build_proactive_scheduler(np_p, allow_migrate=False)
            su = build_ua_scheduler(np_u, allow_migrate=False)
            rep_p = simulate(Env(seed=seed), "drl_pred", agent=agent_pro,
                             scheduler=sp, train=False)
            rep_u = simulate(Env(seed=seed), "drl_pred", agent=agent_ua,
                             scheduler=su, train=False)
            acc["pred"].append(rep_p)
            acc["ua"].append(rep_u)
        row = {"startup_slots": s, "startup_sec": int(s * C.SLOT_SEC),
               "noise": COLD_NOISE, "n_runs": COLD_RUNS}
        for tag, key in (("pred", "DRL+Pred"), ("ua", "DRL+UA")):
            for m in ("sla_rate", "avg_delay", "avg_power", "accept_rate"):
                vals = [r[m] for r in acc[tag]]
                row["%s_%s" % (key, m)] = float(np.mean(vals))
                row["%s_%s_std" % (key, m)] = float(np.std(vals, ddof=1)) \
                    if len(vals) > 1 else 0.0
        rows.append(row)
        print("    startup=%ds: Pred sla=%.4f delay=%.2f pow=%.1f | "
              "UA sla=%.4f delay=%.2f pow=%.1f" % (
                  int(s * C.SLOT_SEC),
                  row["DRL+Pred_sla_rate"], row["DRL+Pred_avg_delay"],
                  row["DRL+Pred_avg_power"], row["DRL+UA_sla_rate"],
                  row["DRL+UA_avg_delay"], row["DRL+UA_avg_power"]),
              flush=True)
    C.STARTUP_SLOTS = 0
    write_csv("coldstart.csv", rows)


def stage_powertest(predictor, agent_pro, agent_ua):
    print("[3/3-B] 配对显著性检验（n=%d）..." % SIG_RUNS, flush=True)
    C.STARTUP_SLOTS = 0
    rows = []
    for noise in SIG_SCENARIOS:
        vals = {"pred": {"sla_rate": [], "avg_delay": [], "avg_power": []},
                "ua": {"sla_rate": [], "avg_delay": [], "avg_power": []}}
        for run in range(SIG_RUNS):
            seed = C.SEED + run
            np_p = NoisyPredictor(predictor, noise=noise, seed=7 + run)
            np_u = NoisyPredictor(predictor, noise=noise, seed=7 + run)
            sp = build_proactive_scheduler(np_p, allow_migrate=False)
            su = build_ua_scheduler(np_u, allow_migrate=False)
            rep_p = simulate(Env(seed=seed), "drl_pred", agent=agent_pro,
                             scheduler=sp, train=False)
            rep_u = simulate(Env(seed=seed), "drl_pred", agent=agent_ua,
                             scheduler=su, train=False)
            for m in vals["pred"]:
                vals["pred"][m].append(rep_p[m])
                vals["ua"][m].append(rep_u[m])

        for m in ("sla_rate", "avg_delay", "avg_power"):
            a = np.array(vals["ua"][m], dtype=float)
            b = np.array(vals["pred"][m], dtype=float)
            diff = a - b
            t, p = _st.ttest_rel(a, b)
            d = float(diff.mean() / max(1e-12, diff.std(ddof=1)))
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            tc = _st.t.ppf(0.975, len(diff) - 1)
            rows.append({
                "scenario_noise": noise, "metric": m, "n_runs": len(a),
                "mean_pred": float(b.mean()), "std_pred": float(b.std(ddof=1)),
                "mean_ua": float(a.mean()), "std_ua": float(a.std(ddof=1)),
                "mean_diff_ua_minus_pred": float(diff.mean()),
                "ci95_low": float(diff.mean() - tc * se),
                "ci95_high": float(diff.mean() + tc * se),
                "t": float(t), "p": float(p), "cohen_d": d,
            })
            print("    noise=%.1f %-9s Pred=%.4f UA=%.4f diff=%+.4f "
                  "p=%.4g d=%+.2f" % (noise, m, b.mean(), a.mean(),
                                      diff.mean(), p, d), flush=True)
    write_csv("powertest.csv", rows)


def main():
    """用法：python run_coldstart.py [a|b]（缺省两个阶段都跑）。"""
    import sys
    stage = (sys.argv[1].lower() if len(sys.argv) > 1 else "ab")
    predictor, agent_pro, agent_ua = train_models()
    if "a" in stage:
        stage_coldstart(predictor, agent_pro, agent_ua)
    if "b" in stage:
        stage_powertest(predictor, agent_pro, agent_ua)
    print("完成。")


if __name__ == "__main__":
    main()
