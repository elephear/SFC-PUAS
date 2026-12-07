# -*- coding: utf-8 -*-
"""DQN 基线：价值型深度强化学习编排器（回应第 2 轮意见 2）。

DQN 与 PPO 使用相同的状态/动作/掩码空间与相同的延迟结算奖励，采用 ε-贪心
探索、经验回放与目标网络，Q 值以 TD 方式自举更新（对每个 VNF 位置的 Q 值
求和作为联合动作价值）。训练预算与 PPO 一致（40000 请求步）。

运行：python run_baselines.py
输出：data/dqn.csv
"""

import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn

from config import C, eval_seeds
from sim import Env
from agents import build_reactive_scheduler, greedy_placement
from nets import STATE_DIM, N_ACTIONS, L_MAX
from run import reward_of

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


class DQNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(STATE_DIM, C.HIDDEN), nn.Tanh(),
            nn.Linear(C.HIDDEN, C.HIDDEN), nn.Tanh())
        self.head = nn.Linear(C.HIDDEN, N_ACTIONS)

    def forward(self, s):
        return self.head(self.body(s))


def _mask2d(env, req):
    mask = np.zeros((L_MAX, C.N_NODES), dtype=np.float32)
    L = len(req.chain)
    for l in range(L):
        mask[l] = env.candidate_mask(req, l)
    for l in range(L, L_MAX):
        mask[l] = 1.0
    return mask


def q_values(net, state):
    s = torch.from_numpy(state).unsqueeze(0)
    with torch.no_grad():
        return net(s).view(1, L_MAX, C.N_NODES)


def select_action(net, state, mask2d, L, eps):
    q = q_values(net, state)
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


def train_dqn(seed=0, steps=40000):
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
                a = select_action(net, state, mask2d, L, eps)
                if any(float(np.sum(mask2d[l])) == 0 for l in range(L)):
                    env.reject(req)
                else:
                    env.act(req, a[:L])
                pending.append((state, a[:L], mask2d, L, req))
                done += 1
                if done >= steps:
                    break
            env.end_slot()
            for i, (s_i, a_i, m_i, L_i, req_i) in enumerate(pending):
                r = reward_of(req_i)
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


def eval_dqn(net, seed, n_runs=3):
    """统一评估协议：使用 eval_seeds() 与主实验一致的评估种子。"""
    sched = build_reactive_scheduler()
    reports = []
    for seed_i in eval_seeds(n_runs):
        env = Env(seed=seed_i)
        env.reset()
        while env.slot < C.T_TOTAL:
            env.begin_slot(sched)
            while True:
                req = env.next_request()
                if req is None:
                    break
                state = env.state_vec(req)
                L = len(req.chain)
                mask2d = _mask2d(env, req)
                a = select_action(net, state, mask2d, L, 0.0)
                if any(float(np.sum(mask2d[l])) == 0 for l in range(L)):
                    env.reject(req)
                else:
                    env.act(req, a[:L])
            env.end_slot()
        reports.append(env.report())
    return {k: float(np.mean([r[k] for r in reports]))
            for k in ("accept_rate", "avg_delay", "util", "sla_rate",
                      "avg_power", "scale_ops", "migrate_ops")}


def main():
    np.random.seed(C.SEED)
    print("[1/2] 训练 DQN ...")
    net = train_dqn(seed=C.SEED, steps=40000)
    print("[2/2] 评估 DQN（反应式调度）...")
    res = eval_dqn(net, seed=C.SEED)
    res["name"] = "DQN"
    print("    DQN: accept=%.3f delay=%.2fms util=%.3f sla=%.4f power=%.1fW"
          % (res["accept_rate"], res["avg_delay"], res["util"],
             res["sla_rate"], res["avg_power"]))
    with open(os.path.join(DATA_DIR, "dqn.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res.keys()))
        w.writeheader()
        w.writerow(res)
    print("完成，结果保存至 data/dqn.csv")


if __name__ == "__main__":
    main()
