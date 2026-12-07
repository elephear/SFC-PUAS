# -*- coding: utf-8 -*-
"""实验主入口：训练 + 评估 + 结果落盘。

第 4 轮修改要点（统一评估协议，回应"数据一致性与可复现性"意见）：
1. 所有方法共用同一组评估种子 `eval_seeds()`，消融实验直接复用主实验中对应
   配置的评估结果（同 agent、同调度器、同种子），从代码层面消除消融表与主表
   的矛盾；
2. 新增 DQN 与 GCN-DQN 两类价值型基线，与 PPO 使用相同的训练预算与评估协议；
3. 噪声/预测器/敏感性实验中，每个独立运行构造独立的 NoisyPredictor（噪声种子
   随 run 递增），保证跨 run 噪声独立、跨方法噪声序列对齐。

运行：python run.py
输出：data/results.csv（主对比与消融）、data/load_sweep.csv、data/noise_sweep.csv、
      data/predictors.csv、data/convergence.csv、data/summary.json。
"""

import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn

from config import C, eval_seeds
from sim import Env
from agents import (greedy_placement, PPOAgent, Predictor, NoisyPredictor,
                    build_reactive_scheduler, build_proactive_scheduler,
                    build_ua_scheduler)
from nets import GCNDQN, L_MAX, N_ACTIONS, STATE_DIM

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

TRAIN_STEPS = 40000 if C.QUICK else C.TRAIN_STEPS
DRL_METHODS = ("drl", "drl_pred", "drl_pred_nomig")
EVAL_SEEDS = eval_seeds()
NODE_FEAT_DIM = 5                 # [cpu_u, mem_u, free_cpu, free_mem, is_cloud]
GLOBAL_DIM = C.K_SFC + 3          # [sfc_onehot(4), lam_norm, sin, cos]


def reward_of(req, power=None):
    """即时奖励（式(7)）：接受奖励 − 归一化时延惩罚 − 功率惩罚项。

    时隙结束后结算；power 为该时隙系统平均功率（W）。由于实例数由调度层
    决定，功率项在给定调度器时与编排动作无关（对策略梯度无影响），但它使
    训练目标与式(4)的两层分解目标严格一致。
    """
    if req.placement is None:
        return 0.0
    ratio = min(2.0, req.delay / max(1e-6, req.budget))
    r = C.W_ACC * C.R_ACCEPT - C.W_DEL * ratio
    if power is not None and C.W_POW > 0:
        r -= C.W_POW * power / C.P_REF
    return r


def _mask2d(env, req):
    mask = np.zeros((L_MAX, C.N_NODES), dtype=np.float32)
    L = len(req.chain)
    for l in range(L):
        mask[l] = env.candidate_mask(req, l)
    for l in range(L, L_MAX):
        mask[l] = 1.0
    return mask


# --------------------------------------------------------------------------
# 价值型 DRL 基线网络与动作选择（DQN / GCN-DQN）
# --------------------------------------------------------------------------
class DQNNet(nn.Module):
    """DQN：全连接 MLP，输入状态向量，输出 L_MAX*N 的 Q 值。"""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(STATE_DIM, C.HIDDEN), nn.Tanh(),
            nn.Linear(C.HIDDEN, C.HIDDEN), nn.Tanh())
        self.head = nn.Linear(C.HIDDEN, N_ACTIONS)

    def forward(self, s):
        return self.head(self.body(s))


def select_dqn_action(net, state, mask2d, L, eps=0.0):
    s = torch.from_numpy(state).unsqueeze(0)
    with torch.no_grad():
        q = net(s).view(1, L_MAX, C.N_NODES)
    m = torch.from_numpy(mask2d).bool().unsqueeze(0)
    q = q.masked_fill(~m, -1e9)
    if np.random.rand() < eps:
        a = []
        for l in range(L):
            valid = np.where(mask2d[l] > 0)[0]
            a.append(int(np.random.choice(valid)) if len(valid) else 0)
        a += [0] * (L_MAX - L)
    else:
        a = q.argmax(-1)[0].tolist()
    return a


def select_gcn_action(net, node_feat, adj, g, mask2d, L, eps=0.0):
    x = torch.from_numpy(node_feat)
    a_mat = torch.from_numpy(adj)
    gv = torch.from_numpy(g)
    with torch.no_grad():
        q = net(x, a_mat, gv)                       # (L_MAX, N)
    m = torch.from_numpy(mask2d).bool()
    q = q.masked_fill(~m, -1e9)
    if np.random.rand() < eps:
        a = []
        for l in range(L):
            valid = np.where(mask2d[l] > 0)[0]
            a.append(int(np.random.choice(valid)) if len(valid) else 0)
        a += [0] * (L_MAX - L)
    else:
        a = q.argmax(-1).tolist()
    return a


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
            if method == "dqn":
                L = len(req.chain)
                mask2d = _mask2d(env, req)
                a = select_dqn_action(agent, env.state_vec(req), mask2d, L, 0.0)
                if any(float(np.sum(mask2d[l])) == 0 for l in range(L)):
                    env.reject(req)
                else:
                    env.act(req, a[:L])
            elif method == "gcn_dqn":
                L = len(req.chain)
                mask2d = _mask2d(env, req)
                a = select_gcn_action(agent, env.node_features(), env.adjacency(),
                                      env.global_vec(req), mask2d, L, 0.0)
                if any(float(np.sum(mask2d[l])) == 0 for l in range(L)):
                    env.reject(req)
                else:
                    env.act(req, a[:L])
            elif method in DRL_METHODS:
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
            slot_power = env.energy_history[-1] if env.energy_history else None
            for (state, action, mask, L, logp, value, req) in pending:
                agent.store(state, action, mask, L, logp,
                            reward_of(req, slot_power), value)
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
            slot_power = env.energy_history[-1] if env.energy_history else None
            for (state, action, mask, L, logp, value, req) in pending:
                r = reward_of(req, slot_power)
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
# DQN 训练
# --------------------------------------------------------------------------
def train_dqn(seed=0, steps=TRAIN_STEPS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net = DQNNet()
    target = DQNNet()
    target.load_state_dict(net.state_dict())
    optim = torch.optim.Adam(net.parameters(), lr=C.LR)
    sched = build_reactive_scheduler()
    env = Env(seed=seed)
    buf = []
    eps = 1.0
    eps_min = 0.05
    done = 0

    while done < steps:
        env.reset()
        pending = []
        while env.slot < C.T_TOTAL and done < steps:
            env.begin_slot(sched)
            while True:
                req = env.next_request()
                if req is None:
                    break
                state = env.state_vec(req)
                L = len(req.chain)
                mask2d = _mask2d(env, req)
                a = select_dqn_action(net, state, mask2d, L, eps)
                if any(float(np.sum(mask2d[l])) == 0 for l in range(L)):
                    env.reject(req)
                else:
                    env.act(req, a[:L])
                pending.append((state, a[:L], mask2d, L, req))
                done += 1
                if done >= steps:
                    break
            env.end_slot()
            slot_power = env.energy_history[-1] if env.energy_history else None
            for i, (s_i, a_i, m_i, L_i, req_i) in enumerate(pending):
                r = reward_of(req_i, slot_power)
                term = 1 if i == len(pending) - 1 else 0
                s_next = None if term else pending[i + 1][0]
                buf.append((s_i, a_i, m_i, L_i, r, s_next, term))
            pending = []
            eps = max(eps_min, 1.0 - done * (1.0 - eps_min) / steps)

        # 经验回放更新
        if len(buf) >= 512:
            idx = np.random.choice(len(buf), 256, replace=False)
            s_b, a_b, r_b, sn_b, term_b, m_b, L_b = [], [], [], [], [], [], []
            for j in idx:
                s_i, a_i, m_i, L_i, r, s_next, term = buf[j]
                s_b.append(s_i)
                a_b.append(a_i)
                m_b.append(m_i)
                L_b.append(L_i)
                r_b.append(r)
                term_b.append(term)
                sn_b.append(np.zeros_like(s_i) if s_next is None else s_next)

            s_t = torch.from_numpy(np.array(s_b, dtype=np.float32))
            m_t = torch.from_numpy(np.array(m_b, dtype=np.float32)).bool()
            r_t = torch.tensor(r_b, dtype=torch.float32)
            term_t = torch.tensor(term_b, dtype=torch.float32)

            q = net(s_t).view(-1, L_MAX, C.N_NODES)
            q = q.masked_fill(~m_t, -1e9)
            q_cur = []
            for j in range(len(idx)):
                L = L_b[j]
                q_cur.append(q[j, :L, torch.tensor(a_b[j][:L])].sum())
            q_cur = torch.stack(q_cur)

            with torch.no_grad():
                qn = target(torch.from_numpy(
                    np.array(sn_b, dtype=np.float32))).view(-1, L_MAX, C.N_NODES)
                qn = qn.masked_fill(~m_t, -1e9)
                q_next = qn.max(-1).values.sum(-1)

            target_q = r_t + C.GAMMA * q_next * (1.0 - term_t)
            loss = nn.functional.mse_loss(q_cur, target_q)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            optim.step()

            if done % 2000 < 256:
                target.load_state_dict(net.state_dict())

    return net


# --------------------------------------------------------------------------
# GCN-DQN 训练
# --------------------------------------------------------------------------
def train_gcn_dqn(seed=0, steps=TRAIN_STEPS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    net = GCNDQN(node_dim=NODE_FEAT_DIM, global_dim=GLOBAL_DIM)
    target = GCNDQN(node_dim=NODE_FEAT_DIM, global_dim=GLOBAL_DIM)
    target.load_state_dict(net.state_dict())
    optim = torch.optim.Adam(net.parameters(), lr=C.LR)
    sched = build_reactive_scheduler()
    env = Env(seed=seed)
    buf = []
    eps = 1.0
    eps_min = 0.05
    done = 0

    while done < steps:
        env.reset()
        pending = []
        while env.slot < C.T_TOTAL and done < steps:
            env.begin_slot(sched)
            while True:
                req = env.next_request()
                if req is None:
                    break
                nf = env.node_features()
                adj = env.adjacency()
                g = env.global_vec(req)
                L = len(req.chain)
                mask2d = _mask2d(env, req)
                a = select_gcn_action(net, nf, adj, g, mask2d, L, eps)
                if any(float(np.sum(mask2d[l])) == 0 for l in range(L)):
                    env.reject(req)
                else:
                    env.act(req, a[:L])
                pending.append((nf, adj, g, a[:L], mask2d, L, req))
                done += 1
                if done >= steps:
                    break
            env.end_slot()
            for i, (nf_i, adj_i, g_i, a_i, m_i, L_i, req_i) in enumerate(pending):
                r = reward_of(req_i)
                term = 1 if i == len(pending) - 1 else 0
                nf_next = np.zeros_like(nf_i) if term else pending[i + 1][0]
                adj_next = np.eye(C.N_NODES, dtype=np.float32) if term else pending[i + 1][1]
                g_next = np.zeros_like(g_i) if term else pending[i + 1][2]
                buf.append((nf_i, adj_i, g_i, a_i, m_i, L_i, r,
                            nf_next, adj_next, g_next, term))
            pending = []
            eps = max(eps_min, 1.0 - done * (1.0 - eps_min) / steps)

        # 经验回放更新
        if len(buf) >= 512:
            idx = np.random.choice(len(buf), 256, replace=False)
            nf_b, adj_b, g_b, a_b, r_b, term_b, m_b, L_b = [], [], [], [], [], [], [], []
            nfn_b, adjn_b, gn_b = [], [], []
            for j in idx:
                (nf_i, adj_i, g_i, a_i, m_i, L_i, r,
                 nf_next, adj_next, g_next, term) = buf[j]
                nf_b.append(nf_i)
                adj_b.append(adj_i)
                g_b.append(g_i)
                a_b.append(a_i)
                m_b.append(m_i)
                L_b.append(L_i)
                r_b.append(r)
                term_b.append(term)
                nfn_b.append(nf_next)
                adjn_b.append(adj_next)
                gn_b.append(g_next)

            nf_t = torch.from_numpy(np.array(nf_b, dtype=np.float32))
            adj_t = torch.from_numpy(np.array(adj_b, dtype=np.float32))
            g_t = torch.from_numpy(np.array(g_b, dtype=np.float32))
            m_t = torch.from_numpy(np.array(m_b, dtype=np.float32)).bool()
            r_t = torch.tensor(r_b, dtype=torch.float32)
            term_t = torch.tensor(term_b, dtype=torch.float32)

            q = net(nf_t, adj_t, g_t)                    # (B, L_MAX, N)
            q = q.masked_fill(~m_t, -1e9)
            q_cur = []
            for j in range(len(idx)):
                L = L_b[j]
                q_cur.append(q[j, :L, torch.tensor(a_b[j][:L])].sum())
            q_cur = torch.stack(q_cur)

            with torch.no_grad():
                qn = target(torch.from_numpy(np.array(nfn_b, dtype=np.float32)),
                            torch.from_numpy(np.array(adjn_b, dtype=np.float32)),
                            torch.from_numpy(np.array(gn_b, dtype=np.float32)))
                qn = qn.masked_fill(~m_t, -1e9)
                q_next = qn.max(-1).values.sum(-1)

            target_q = r_t + C.GAMMA * q_next * (1.0 - term_t)
            loss = nn.functional.mse_loss(q_cur, target_q)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            optim.step()

            if done % 2000 < 256:
                target.load_state_dict(net.state_dict())

    return net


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
    print("[1/8] 训练 LSTM 负载预测器 ...")
    predictor = train_predictor(seed=C.SEED)
    sched_react = build_reactive_scheduler()
    sched_pro = build_proactive_scheduler(predictor)
    sched_ua = build_ua_scheduler(predictor)

    # 2) 训练 PPO 编排器
    print("[2/8] 训练 PPO 编排器（DRL-only / DRL+Pred / DRL+UA）...")
    conv_drl, conv_hyb, conv_ua = [], [], []
    agent_drl = PPOAgent(seed=C.SEED)
    train_ppo(agent_drl, scheduler=sched_react, seed=C.SEED, conv_log=conv_drl)
    agent_hyb = PPOAgent(seed=C.SEED + 1)
    train_ppo(agent_hyb, scheduler=sched_pro, seed=C.SEED + 1, conv_log=conv_hyb)
    agent_ua = PPOAgent(seed=C.SEED + 3)
    train_ppo(agent_ua, scheduler=sched_ua, seed=C.SEED + 3, conv_log=conv_ua)

    with open(os.path.join(DATA_DIR, "convergence.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["steps", "method", "reward"])
        for s, r in conv_drl:
            w.writerow([s, "DRL-only", r])
        for s, r in conv_hyb:
            w.writerow([s, "DRL+Pred", r])
        for s, r in conv_ua:
            w.writerow([s, "DRL+UA", r])

    # 3) 训练价值型基线（DQN / GCN-DQN）
    print("[3/6] 训练 DQN 与 GCN-DQN 基线 ...")
    dqn_net = train_dqn(seed=C.SEED, steps=TRAIN_STEPS)
    gcn_net = train_gcn_dqn(seed=C.SEED, steps=TRAIN_STEPS)

    # 4) 评估各方法（统一评估种子）
    print("[4/8] 评估各方法（统一评估协议）...")
    methods = {
        "Greedy":        dict(method="greedy", scheduler=sched_react),
        "DQN":           dict(method="dqn", agent=dqn_net, scheduler=sched_react),
        "GCN-DQN":       dict(method="gcn_dqn", agent=gcn_net, scheduler=sched_react),
        "DRL-only":      dict(method="drl", agent=agent_drl, scheduler=sched_react),
        "Pred-only":     dict(method="pred", scheduler=sched_pro),
        "DRL+Pred":      dict(method="drl_pred", agent=agent_hyb, scheduler=sched_pro),
        "DRL+UA":        dict(method="drl_pred", agent=agent_ua, scheduler=sched_ua),
        "UA-oracle":     dict(method="drl_pred", agent=agent_ua,
                              scheduler=build_ua_scheduler(predictor, oracle=True)),
        "w/o Prediction": dict(alias="DRL-only"),
        "w/o DRL":       dict(alias="Pred-only"),
        "w/o Uncertainty": dict(alias="DRL+Pred"),
    }

    rows = []
    raw_reports = {}
    for name in methods:
        cfg = methods[name]
        if "alias" in cfg:
            reports = raw_reports[cfg["alias"]]
        else:
            reports = []
            for seed in EVAL_SEEDS:
                env = Env(seed=seed)
                rep = simulate(env, cfg.get("method"), agent=cfg.get("agent"),
                               scheduler=cfg.get("scheduler"), train=False)
                reports.append(rep)
        raw_reports[name] = reports
        avg = {k: float(np.mean([r[k] for r in reports]))
               for k in ("accept_rate", "avg_delay", "util", "sla_rate",
                         "avg_power", "scale_ops", "migrate_ops")}
        std = {k: float(np.std([r[k] for r in reports]))
               for k in ("accept_rate", "avg_delay", "util", "sla_rate",
                         "avg_power")}
        rows.append(dict(name=name, **avg, **{k + "_std": v for k, v in std.items()}))
        print(f"    {name}: accept={avg['accept_rate']:.3f} "
              f"delay={avg['avg_delay']:.2f}ms util={avg['util']:.3f} "
              f"sla={avg['sla_rate']:.4f} power={avg['avg_power']:.1f}W")

    with open(os.path.join(DATA_DIR, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 统计显著性检验（配对 t 检验：DRL+UA vs DRL+Pred）
    ttest = {}
    try:
        from scipy import stats as _st
        for metric in ("avg_delay", "sla_rate", "avg_power"):
            a = [r[metric] for r in raw_reports.get("DRL+UA", [])]
            b = [r[metric] for r in raw_reports.get("DRL+Pred", [])]
            if len(a) >= 2 and len(a) == len(b):
                t, p = _st.ttest_rel(a, b)
                ttest[metric] = {"t": float(t), "p": float(p)}
        print("    t检验(DRL+UA vs DRL+Pred):",
              {k: round(v["p"], 4) for k, v in ttest.items()})
    except Exception as e:
        print("    t检验跳过:", e)

    # 5) 负载敏感性实验
    print("[5/8] 负载敏感性实验 ...")
    rates = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    sweep_rows = []
    for scale in rates:
        row = {"arrival_scale": scale}
        for name in ["Greedy", "DQN", "GCN-DQN", "DRL-only", "Pred-only", "DRL+Pred",
                     "DRL+UA"]:
            cfg = methods[name]
            delays = []
            for seed in EVAL_SEEDS[:max(1, C.N_RUNS - 1)]:
                env = Env(seed=seed + int(scale * 100))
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

    # 6) 预测误差敏感性实验（验证 UA 的鲁棒性）
    print("[6/8] 预测误差敏感性实验 ...")
    noise_rows = []
    noise_ttest = {}
    ua_stats = []
    for noise in C.NOISE_LEVELS:
        row = {"noise": noise}
        delays_p, slas_p, utils_p, accepts_p, power_p = [], [], [], [], []
        delays_u, slas_u, utils_u, accepts_u, power_u = [], [], [], [], []
        ua_log = []
        for run, seed in enumerate(EVAL_SEEDS):
            noisy_p = NoisyPredictor(predictor, noise=noise, seed=7 + run)
            noisy_u = NoisyPredictor(predictor, noise=noise, seed=7 + run)
            sp_noisy = build_proactive_scheduler(noisy_p)
            sua_noisy = build_ua_scheduler(noisy_u, log=ua_log)
            env_p = Env(seed=seed)
            rep_p = simulate(env_p, "drl_pred", agent=agent_hyb, scheduler=sp_noisy,
                             train=False)
            env_u = Env(seed=seed)
            rep_u = simulate(env_u, "drl_pred", agent=agent_ua, scheduler=sua_noisy,
                             train=False)
            delays_p.append(rep_p["avg_delay"])
            slas_p.append(rep_p["sla_rate"])
            utils_p.append(rep_p["util"])
            accepts_p.append(rep_p["accept_rate"])
            power_p.append(rep_p["avg_power"])
            delays_u.append(rep_u["avg_delay"])
            slas_u.append(rep_u["sla_rate"])
            utils_u.append(rep_u["util"])
            accepts_u.append(rep_u["accept_rate"])
            power_u.append(rep_u["avg_power"])
        row["DRL+Pred_delay"] = float(np.mean(delays_p))
        row["DRL+Pred_sla"] = float(np.mean(slas_p))
        row["DRL+Pred_util"] = float(np.mean(utils_p))
        row["DRL+Pred_accept"] = float(np.mean(accepts_p))
        row["DRL+Pred_power"] = float(np.mean(power_p))
        row["DRL+UA_delay"] = float(np.mean(delays_u))
        row["DRL+UA_sla"] = float(np.mean(slas_u))
        row["DRL+UA_util"] = float(np.mean(utils_u))
        row["DRL+UA_accept"] = float(np.mean(accepts_u))
        row["DRL+UA_power"] = float(np.mean(power_u))
        noise_rows.append(row)
        # 不确定性统计与调度模式占比（时隙 60 之后，剔除预热）
        U = np.array([x[1] for x in ua_log if x[0] > C.T_WARMUP])
        W = np.array([x[2] for x in ua_log if x[0] > C.T_WARMUP])
        if len(U):
            ua_stats.append({
                "noise": noise,
                "u_mean": float(U.mean()),
                "u_p50": float(np.median(U)),
                "u_p90": float(np.percentile(U, 90)),
                "frac_proactive": float(np.mean(W >= 0.999)),
                "frac_interp": float(np.mean((W > 0.001) & (W < 0.999))),
                "frac_reactive": float(np.mean(W <= 0.001)),
            })
        # 含噪场景配对 t 检验（DRL+UA vs DRL+Pred），补齐统计证据链（第 5 轮意见 1）
        ntt = {}
        try:
            from scipy import stats as _st
            for metric, a, b in (("sla_rate", slas_u, slas_p),
                                 ("avg_delay", delays_u, delays_p)):
                if len(a) >= 2 and len(a) == len(b):
                    t, p = _st.ttest_rel(a, b)
                    ntt[metric] = {"t": float(t), "p": float(p)}
        except Exception:
            pass
        noise_ttest[str(noise)] = ntt
        print(f"    noise={noise}: Pred_sla={row['DRL+Pred_sla']:.4f} "
              f"UA_sla={row['DRL+UA_sla']:.4f} Pred_util={row['DRL+Pred_util']:.3f} "
              f"UA_util={row['DRL+UA_util']:.3f} ttest="
              f"{{k: round(v['p'], 4) for k, v in ntt.items()}}")

    with open(os.path.join(DATA_DIR, "noise_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(noise_rows[0].keys()))
        w.writeheader()
        w.writerows(noise_rows)

    if ua_stats:
        with open(os.path.join(DATA_DIR, "ua_stats.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ua_stats[0].keys()))
            w.writeheader()
            w.writerows(ua_stats)
        for s in ua_stats:
            print("    noise=%.1f: U mean=%.3f p90=%.3f 纯主动=%.2f 插值=%.2f 纯反应=%.2f"
                  % (s["noise"], s["u_mean"], s["u_p90"], s["frac_proactive"],
                     s["frac_interp"], s["frac_reactive"]))

    # 7) 预测器对比实验（LSTM / GRU / 注意力）：精度 + UA 机制通用性
    print("[7/8] 预测器对比实验（LSTM / GRU / 注意力）...")
    pred_rows = []
    for kind in ["lstm", "gru", "attn"]:
        pred_k = train_predictor(seed=C.SEED if kind == "lstm" else C.SEED + 5,
                                 kind=kind)
        mae1, maeH = eval_mae(pred_k)
        sla_pro, sla_ua = [], []
        for run, seed in enumerate(EVAL_SEEDS):
            noisy_pro = NoisyPredictor(pred_k, noise=0.3, seed=7 + run)
            noisy_ua = NoisyPredictor(pred_k, noise=0.3, seed=7 + run)
            sp_k = build_proactive_scheduler(noisy_pro)
            sua_k = build_ua_scheduler(noisy_ua)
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

    # 8) 扩容余量（功率—时延权衡）实验
    print("[8/8] 扩容余量 η 的功率—时延权衡实验 ...")
    trade_rows = []
    base_headroom = C.HEADROOM
    try:
        for headroom in (0.2, 0.4, 0.6):
            C.HEADROOM = headroom
            for noise in (0.0, 0.3):
                delays, slas, powers, accepts = [], [], [], []
                for run, seed in enumerate(EVAL_SEEDS):
                    noisy = NoisyPredictor(predictor, noise=noise, seed=7 + run) \
                        if noise > 0 else predictor
                    sch = build_ua_scheduler(noisy)
                    env = Env(seed=seed)
                    rep = simulate(env, "drl_pred", agent=agent_ua, scheduler=sch,
                                   train=False)
                    delays.append(rep["avg_delay"])
                    slas.append(rep["sla_rate"])
                    powers.append(rep["avg_power"])
                    accepts.append(rep["accept_rate"])
                trade_rows.append({
                    "headroom": headroom, "noise": noise,
                    "sla_rate": float(np.mean(slas)),
                    "avg_delay": float(np.mean(delays)),
                    "avg_power": float(np.mean(powers)),
                    "accept_rate": float(np.mean(accepts)),
                })
                print("    eta=%.1f sigma=%.1f: SLA=%.4f delay=%.2fms power=%.1fW"
                      % (headroom, noise, np.mean(slas), np.mean(delays),
                         np.mean(powers)))
    finally:
        C.HEADROOM = base_headroom

    with open(os.path.join(DATA_DIR, "tradeoff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trade_rows[0].keys()))
        w.writeheader()
        w.writerows(trade_rows)

    with open(os.path.join(DATA_DIR, "summary.json"), "w") as f:
        json.dump({"results": rows, "load_sweep": sweep_rows,
                   "noise_sweep": noise_rows, "predictors": pred_rows,
                   "ua_stats": ua_stats, "tradeoff": trade_rows,
                   "ttest": ttest, "noise_ttest": noise_ttest}, f, indent=2)

    print("完成，结果已保存至 sfc_experiment/data/")


if __name__ == "__main__":
    main()
