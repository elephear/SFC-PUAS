# -*- coding: utf-8 -*-
"""实验主入口：训练 + 评估 + 结果落盘。

运行：python run.py
输出：data/results.csv（主对比与消融）、data/load_sweep.csv（负载敏感性）、
     data/convergence.csv（训练曲线）、data/summary.json。
"""

import csv
import json
import os

import numpy as np

from config import C
from sim import Env
from agents import (greedy_placement, PPOAgent, Predictor, NoisyPredictor,
                    build_reactive_scheduler, build_proactive_scheduler,
                    build_ua_scheduler)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

TRAIN_STEPS = 40000 if C.QUICK else C.TRAIN_STEPS
DRL_METHODS = ("drl", "drl_pred", "drl_pred_nomig")


def reward_of(req):
    """基于实际端到端时延的奖励（DRL 训练目标，时隙结束后计算）。"""
    if req.placement is None:
        return 0.0
    ratio = min(2.0, req.delay / max(1e-6, req.budget))
    return C.W_ACC * C.R_ACCEPT - C.W_DEL * ratio


# --------------------------------------------------------------------------
# 单轮仿真
# --------------------------------------------------------------------------
def simulate(env, method, agent=None, scheduler=None, train=False):
    env.reset()
    pending = []
    while env.slot < C.T_TOTAL:
        env.begin_slot(scheduler)
        while True:
            req = env.next_request()
            if req is None:
                break
            if method in DRL_METHODS:
                action, logp, value, state, mask = agent.select(
                    env, req, deterministic=not train)
                L = len(req.chain)
                if any(float(np.sum(mask[l])) == 0 for l in range(L)):
                    env.reject(req)
                else:
                    env.act(req, action[:L])
                if train:
                    pending.append((state, action, mask, L, logp, value, req))
            else:
                placement = greedy_placement(env, req)
                if placement is None:
                    env.reject(req)
                else:
                    env.act(req, placement)
        env.end_slot()
        if train:
            for (state, action, mask, L, logp, value, req) in pending:
                agent.store(state, action, mask, L, logp,
                            reward_of(req), value)
                if agent.steps % C.UPDATE_EVERY == 0:
                    agent.update()
            pending = []
    if train and agent.buf["s"]:
        agent.update()
    return env.report()


# --------------------------------------------------------------------------
# PPO 训练
# --------------------------------------------------------------------------
def collect_greedy_data(env, scheduler, n_steps):
    """运行贪心策略收集 (state, action, mask, lens) 演示数据。"""
    states, actions, masks, lens = [], [], [], []
    env.reset()
    while len(states) < n_steps:
        while env.slot < C.T_TOTAL and len(states) < n_steps:
            env.begin_slot(scheduler)
            while True:
                req = env.next_request()
                if req is None:
                    break
                placement = greedy_placement(env, req)
                if placement is None:
                    env.reject(req)
                    continue
                L = len(req.chain)
                mask = np.zeros((len(C.SFC_TYPES[-1]), C.N_NODES), dtype=np.float32)
                for l in range(L):
                    mask[l] = env.candidate_mask(req, l)
                for l in range(L, len(C.SFC_TYPES[-1])):
                    mask[l] = 1.0
                action = placement + [0] * (len(C.SFC_TYPES[-1]) - L)
                states.append(env.state_vec(req))
                actions.append(action)
                masks.append(mask)
                lens.append(L)
                env.act(req, placement)
            env.end_slot()
    return states, actions, masks, lens


def train_ppo(agent, scheduler=None, seed=0, log_every=1000, conv_log=None):
    env = Env(seed=seed)
    done = 0
    window = []

    # 1) 行为克隆：以贪心演示初始化策略
    states, actions, masks, lens = collect_greedy_data(env, scheduler, n_steps=10000)
    agent.behavior_clone(states, actions, masks, lens)

    # 2) PPO 在线微调
    while done < TRAIN_STEPS:
        env.reset()
        pending = []
        while env.slot < C.T_TOTAL and done < TRAIN_STEPS:
            env.begin_slot(scheduler)
            while True:
                req = env.next_request()
                if req is None:
                    break
                action, logp, value, state, mask = agent.select(env, req)
                L = len(req.chain)
                if any(float(np.sum(mask[l])) == 0 for l in range(L)):
                    env.reject(req)
                else:
                    env.act(req, action[:L])
                pending.append((state, action, mask, L, logp, value, req))
            env.end_slot()
            for (state, action, mask, L, logp, value, req) in pending:
                r = reward_of(req)
                agent.store(state, action, mask, L, logp, r, value)
                done += 1
                window.append(r)
                if done % log_every == 0 and conv_log is not None:
                    conv_log.append((done, float(np.mean(window[-log_every:]))))
                if agent.steps % C.UPDATE_EVERY == 0:
                    agent.update()
            pending = []
    if agent.buf["s"]:
        agent.update()
    return agent


# --------------------------------------------------------------------------
# LSTM 预测器：收集轨迹并训练
# --------------------------------------------------------------------------
def collect_traces(seed=0, n_slots=1440):
    env = Env(seed=seed)
    sched = build_reactive_scheduler()
    env.reset()
    while env.slot < n_slots:
        env.begin_slot(sched)
        while True:
            req = env.next_request()
            if req is None:
                break
            placement = greedy_placement(env, req)
            if placement is None:
                env.reject(req)
            else:
                env.act(req, placement)
        env.end_slot()
    return env.history


def train_predictor(seed=0, kind="lstm"):
    hist = collect_traces(seed)
    X, Y = [], []
    for t in range(C.T_HIST, len(hist) - C.H_PRED):
        x = [np.array([h[0]] + list(h[1]), dtype=np.float32)
             for h in hist[t - C.T_HIST:t]]
        y = [np.array([h[0]] + list(h[1]), dtype=np.float32)
             for h in hist[t:t + C.H_PRED]]
        X.append(np.stack(x))
        Y.append(np.stack(y))
    if len(X) < 32:
        raise RuntimeError("预测器训练样本不足，请增大收集时隙数")
    pred = Predictor(seed=seed, kind=kind)
    pred.train(X, Y)
    return pred


def eval_mae(predictor, seed=999, n_slots=720):
    """在独立轨迹上评估预测器到达率的单步/多步 MAE（归一化单位）。"""
    env = Env(seed=seed)
    sched = build_reactive_scheduler()
    env.reset()
    while env.slot < n_slots:
        env.begin_slot(sched)
        while env.next_request() is not None:
            pass
        env.end_slot()
    err1, errH = [], []
    for t in range(C.T_HIST, len(env.history) - C.H_PRED):
        x = np.stack([np.array([h[0]] + list(h[1]), dtype=np.float32)
                      for h in env.history[t - C.T_HIST:t]])
        y = np.stack([np.array([h[0]] + list(h[1]), dtype=np.float32)
                      for h in env.history[t:t + C.H_PRED]])
        pred = predictor.predict(x)
        err1.append(abs(pred[0, 0] - y[0, 0]))
        errH.append(np.mean(np.abs(pred[:, 0] - y[:, 0])))
    return float(np.mean(err1)), float(np.mean(errH))


# --------------------------------------------------------------------------
# 主实验
# --------------------------------------------------------------------------
def main():
    np.random.seed(C.SEED)

    # 1) 训练预测器
    print("[1/5] 训练 LSTM 负载预测器 ...")
    predictor = train_predictor(seed=C.SEED)
    sched_react = build_reactive_scheduler()
    sched_pro = build_proactive_scheduler(predictor, allow_migrate=True)
    sched_nomig = build_proactive_scheduler(predictor, allow_migrate=False)
    sched_ua = build_ua_scheduler(predictor, allow_migrate=True)

    # 2) 训练 PPO 编排器
    print("[2/5] 训练 PPO 编排器（DRL-only / DRL+Pred / DRL+UA）...")
    conv_drl, conv_hyb = [], []
    agent_drl = PPOAgent(seed=C.SEED)
    train_ppo(agent_drl, scheduler=sched_react, seed=C.SEED, conv_log=conv_drl)
    agent_hyb = PPOAgent(seed=C.SEED + 1)
    train_ppo(agent_hyb, scheduler=sched_pro, seed=C.SEED + 1, conv_log=conv_hyb)
    agent_nomig = PPOAgent(seed=C.SEED + 2)
    train_ppo(agent_nomig, scheduler=sched_nomig, seed=C.SEED + 2)
    agent_ua = PPOAgent(seed=C.SEED + 3)
    train_ppo(agent_ua, scheduler=sched_ua, seed=C.SEED + 3)

    with open(os.path.join(DATA_DIR, "convergence.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["steps", "method", "reward"])
        for s, r in conv_drl:
            w.writerow([s, "DRL-only", r])
        for s, r in conv_hyb:
            w.writerow([s, "DRL+Pred", r])

    # 3) 评估各方法
    print("[3/5] 评估各方法 ...")
    methods = {
        "Greedy":        dict(method="greedy", scheduler=sched_react),
        "DRL-only":      dict(method="drl", agent=agent_drl, scheduler=sched_react),
        "Pred-only":     dict(method="pred", scheduler=sched_pro),
        "DRL+Pred":      dict(method="drl_pred", agent=agent_hyb, scheduler=sched_pro),
        "DRL+UA":        dict(method="drl_pred", agent=agent_ua, scheduler=sched_ua),
        "w/o Prediction": dict(method="drl", agent=agent_drl, scheduler=sched_react),
        "w/o DRL":       dict(method="pred", scheduler=sched_pro),
        "w/o Uncertainty": dict(method="drl_pred", agent=agent_hyb, scheduler=sched_pro),
        "w/o Migration": dict(method="drl_pred_nomig", agent=agent_nomig,
                              scheduler=sched_nomig),
    }
    names = list(methods)

    rows = []
    for name in names:
        cfg = methods[name]
        reports = []
        for run in range(C.N_RUNS):
            env = Env(seed=C.SEED + run * 100 + names.index(name))
            rep = simulate(env, cfg.get("method"), agent=cfg.get("agent"),
                           scheduler=cfg.get("scheduler"), train=False)
            reports.append(rep)
        avg = {k: float(np.mean([r[k] for r in reports]))
               for k in ("accept_rate", "avg_delay", "util", "sla_rate",
                         "scale_ops", "migrate_ops")}
        std = {k: float(np.std([r[k] for r in reports]))
               for k in ("accept_rate", "avg_delay", "util", "sla_rate")}
        rows.append(dict(name=name, **avg, **{k + "_std": v for k, v in std.items()}))
        print(f"    {name}: accept={avg['accept_rate']:.3f} "
              f"delay={avg['avg_delay']:.2f}ms util={avg['util']:.3f} "
              f"sla={avg['sla_rate']:.4f} scale={avg['scale_ops']:.0f} "
              f"mig={avg['migrate_ops']:.0f}")

    with open(os.path.join(DATA_DIR, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 4) 负载敏感性实验
    print("[4/5] 负载敏感性实验 ...")
    rates = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    sweep_rows = []
    for scale in rates:
        row = {"arrival_scale": scale}
        for name in ["Greedy", "DRL-only", "Pred-only", "DRL+Pred"]:
            cfg = methods[name]
            delays = []
            for run in range(max(1, C.N_RUNS - 1)):
                env = Env(seed=C.SEED + run + int(scale * 10))
                env.arrival_scale = scale
                rep = simulate(env, cfg.get("method"), agent=cfg.get("agent"),
                               scheduler=cfg.get("scheduler"), train=False)
                delays.append(rep["avg_delay"])
            row[name] = float(np.mean(delays))
        sweep_rows.append(row)
        print(f"    scale={scale}: " + ", ".join(
            f"{k}={v:.1f}" for k, v in row.items() if k != "arrival_scale"))

    with open(os.path.join(DATA_DIR, "load_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    # 5) 预测误差敏感性实验（验证 UA 的鲁棒性）
    print("[5/6] 预测误差敏感性实验 ...")
    noise_rows = []
    for noise in C.NOISE_LEVELS:
        row = {"noise": noise}
        noisy_pred = NoisyPredictor(predictor, noise=noise, seed=7)
        sp_noisy = build_proactive_scheduler(noisy_pred, allow_migrate=True)
        sua_noisy = build_ua_scheduler(noisy_pred, allow_migrate=True)
        for name, agent, sched in [("DRL+Pred", agent_hyb, sp_noisy),
                                    ("DRL+UA", agent_ua, sua_noisy)]:
            delays, slas, utils, accepts = [], [], [], []
            for run in range(max(1, C.N_RUNS - 1)):
                env = Env(seed=C.SEED + run + int(noise * 10))
                rep = simulate(env, "drl_pred", agent=agent, scheduler=sched,
                               train=False)
                delays.append(rep["avg_delay"])
                slas.append(rep["sla_rate"])
                utils.append(rep["util"])
                accepts.append(rep["accept_rate"])
            row[name + "_delay"] = float(np.mean(delays))
            row[name + "_sla"] = float(np.mean(slas))
            row[name + "_util"] = float(np.mean(utils))
            row[name + "_accept"] = float(np.mean(accepts))
        noise_rows.append(row)
        print(f"    noise={noise}: " + ", ".join(
            f"{k}={v:.3f}" for k, v in row.items() if k != "noise"))

    with open(os.path.join(DATA_DIR, "noise_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(noise_rows[0].keys()))
        w.writeheader()
        w.writerows(noise_rows)

    # 6) 预测器对比实验（LSTM / GRU / 注意力）：精度 + UA 机制通用性
    print("[6/6] 预测器对比实验（LSTM / GRU / 注意力）...")
    pred_rows = []
    for kind in ["lstm", "gru", "attn"]:
        pred_k = train_predictor(seed=C.SEED + 5, kind=kind)
        mae1, maeH = eval_mae(pred_k)
        noisy_k = NoisyPredictor(pred_k, noise=0.3, seed=7)
        sp_k = build_proactive_scheduler(noisy_k, allow_migrate=True)
        sua_k = build_ua_scheduler(noisy_k, allow_migrate=True)
        # 固定贪心路由，仅更换预测器与调度器，验证 UA 机制的通用性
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
              f"SLA(主动)={row['sla_proactive']:.3f} SLA(UA)={row['sla_ua']:.3f}")

    with open(os.path.join(DATA_DIR, "predictors.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
        w.writeheader()
        w.writerows(pred_rows)

    with open(os.path.join(DATA_DIR, "summary.json"), "w") as f:
        json.dump({"results": rows, "load_sweep": sweep_rows,
                   "noise_sweep": noise_rows, "predictors": pred_rows},
                  f, indent=2)

    print("完成，结果已保存至 sfc_experiment/data/")


if __name__ == "__main__":
    main()
