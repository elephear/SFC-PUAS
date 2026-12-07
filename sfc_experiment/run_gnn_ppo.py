# -*- coding: utf-8 -*-
"""GNN-PPO（图结构感知 PPO）与全连接 PPO 的拓扑泛化对比实验。

借鉴三篇论文的算法思想：
- 基于图神经网络的服务功能链智能编排研究：GNN 提取拓扑结构特征辅助 DRL 决策；
- 智融标识网络边缘服务资源适配：图结构建模 + 变长动作空间统一映射；
- 基于强化学习的服务功能链部署综述：明确指出强化学习 SFC 部署模型"缺乏拓扑
  泛化能力"是首要算法设计挑战。

本实验将 GCN 图结构先验引入 PPO 策略网络（GNNActorCritic），在训练拓扑上训练
GNN-PPO 与全连接 PPO（相同随机种子、相同 UA 调度器、相同训练预算），并在训练
拓扑与 3 个重生成的测试拓扑上评估，考察图结构感知是否提升跨拓扑泛化能力。

运行：python run_gnn_ppo.py
输出：data/gnn_ppo.csv
"""

import csv
import os

import numpy as np

from config import C, eval_seeds
from sim import Env
from agents import (PPOAgent, GNNPPOAgent, greedy_placement,
                    build_reactive_scheduler, build_proactive_scheduler,
                    build_ua_scheduler)
from nets import L_MAX
from run import train_predictor, simulate, reward_of, TRAIN_STEPS

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

TEST_SEEDS = [999, 1000, 1001]
NODE_FEAT_DIM = 5
GLOBAL_DIM = C.K_SFC + 3


def collect_greedy_data_gnn(env, scheduler, n_steps):
    """收集贪心演示数据，状态为 (节点特征, 邻接矩阵, 全局上下文) 三元组。"""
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
                mask = np.zeros((L_MAX, C.N_NODES), dtype=np.float32)
                for l in range(L):
                    mask[l] = env.candidate_mask(req, l)
                for l in range(L, L_MAX):
                    mask[l] = 1.0
                action = placement + [0] * (L_MAX - L)
                states.append((env.node_features(), env.adjacency(),
                               env.global_vec(req)))
                actions.append(action)
                masks.append(mask)
                lens.append(L)
                env.act(req, placement)
            env.end_slot()
    return states, actions, masks, lens


def train_ppo_gnn(agent, scheduler, seed, n_bc=10000):
    """GNN-PPO 训练：行为克隆初始化 + PPO 在线微调（与 train_ppo 同协议）。"""
    env = Env(seed=seed)
    done = 0

    states, actions, masks, lens = collect_greedy_data_gnn(env, scheduler, n_bc)
    agent.behavior_clone(states, actions, masks, lens)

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
                if agent.steps % C.UPDATE_EVERY == 0:
                    agent.update()
            pending = []
    if agent.buf["nf"]:
        agent.update()
    return agent


def evaluate(agent, scheduler, seeds, tag):
    slas, delays, utils, accepts = [], [], [], []
    for seed in seeds:
        env = Env(seed=seed)
        rep = simulate(env, "drl_pred", agent=agent, scheduler=scheduler,
                       train=False)
        slas.append(rep["sla_rate"])
        delays.append(rep["avg_delay"])
        utils.append(rep["util"])
        accepts.append(rep["accept_rate"])
    return {
        "topology": tag,
        "sla_rate": float(np.mean(slas)),
        "avg_delay": float(np.mean(delays)),
        "util": float(np.mean(utils)),
        "accept_rate": float(np.mean(accepts)),
    }


def main():
    np.random.seed(C.SEED)

    print(f"[1/4] 训练 LSTM 预测器与 UA 调度器（TRAIN_STEPS={TRAIN_STEPS}）...")
    predictor = train_predictor(seed=C.SEED)
    sched_ua = build_ua_scheduler(predictor, allow_migrate=False)

    seed_agent = C.SEED + 3  # 与主实验 DRL+UA 相同种子

    print("[2/4] 训练全连接 PPO 编排器 ...")
    agent_mlp = PPOAgent(seed=seed_agent)
    from run import collect_greedy_data, train_ppo
    train_ppo(agent_mlp, scheduler=sched_ua, seed=seed_agent)

    print("[3/4] 训练 GNN-PPO（图结构感知）编排器 ...")
    agent_gnn = GNNPPOAgent(NODE_FEAT_DIM, GLOBAL_DIM, seed=seed_agent)
    train_ppo_gnn(agent_gnn, scheduler=sched_ua, seed=seed_agent)

    print("[4/4] 训练拓扑与测试拓扑评估对比 ...")
    rows = []
    train_seeds = eval_seeds()
    for name, agent in [("PPO(MLP)", agent_mlp), ("PPO(GNN)", agent_gnn)]:
        row = evaluate(agent, sched_ua, train_seeds, "train")
        row["method"] = name
        rows.append(row)
        print(f"    {name} train: SLA={row['sla_rate']:.4f} "
              f"delay={row['avg_delay']:.2f} util={row['util']:.3f} "
              f"accept={row['accept_rate']:.4f}")
        for ts in TEST_SEEDS:
            r = evaluate(agent, sched_ua, [ts], f"test_{ts}")
            r["method"] = name
            rows.append(r)
            print(f"    {name} test({ts}): SLA={r['sla_rate']:.4f} "
                  f"delay={r['avg_delay']:.2f} util={r['util']:.3f} "
                  f"accept={r['accept_rate']:.4f}")
        # 测试拓扑均值
        tr = [x for x in rows if x["method"] == name and
              x["topology"].startswith("test")]
        avg = {
            "method": name,
            "topology": "test_avg",
            "sla_rate": float(np.mean([x["sla_rate"] for x in tr])),
            "avg_delay": float(np.mean([x["avg_delay"] for x in tr])),
            "util": float(np.mean([x["util"] for x in tr])),
            "accept_rate": float(np.mean([x["accept_rate"] for x in tr])),
        }
        rows.append(avg)
        print(f"    {name} test(均值): SLA={avg['sla_rate']:.4f} "
              f"delay={avg['avg_delay']:.2f} util={avg['util']:.3f} "
              f"accept={avg['accept_rate']:.4f}")

    with open(os.path.join(DATA_DIR, "gnn_ppo.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "topology", "sla_rate",
                                          "avg_delay", "util", "accept_rate"])
        w.writeheader()
        w.writerows(rows)
    print("完成，结果保存至 data/gnn_ppo.csv")


if __name__ == "__main__":
    main()
