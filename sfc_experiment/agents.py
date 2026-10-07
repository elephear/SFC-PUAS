# -*- coding: utf-8 -*-
"""智能体与调度实现：
- greedy_placement：贪心路由（最短队列/最大空闲容量）；
- PPOAgent：基于 PPO 的智能编排（DRL 路由）；
- Predictor：基于 LSTM 的负载预测器；
- build_reactive_scheduler：反应式调度（上一时隙到达率）；
- build_proactive_scheduler：主动式调度（预测到达率 + 迁移）。
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from config import C
from nets import (ActorCritic, LSTMPredictor, GRUPredictor,
                  AttentionPredictor, L_MAX)

FEATURE_DIM = 1 + C.N_NODES   # [到达率, 节点利用率...]


# --------------------------------------------------------------------------
# 贪心路由：在候选（有空闲容量的实例）中选择剩余容量最大者
# --------------------------------------------------------------------------
def greedy_placement(env, req):
    """贪心基线：为每个 VNF 选择剩余 CPU 最多的可行节点（经典启发式）。"""
    placement = []
    for l in range(len(req.chain)):
        mask = env.candidate_mask(req, l)
        best, best_cpu = -1, -1.0
        for i in range(C.N_NODES):
            if mask[i] and env.nodes[i].free_cpu() > best_cpu:
                best_cpu = env.nodes[i].free_cpu()
                best = i
        if best < 0:
            return None
        placement.append(best)
    return placement


# --------------------------------------------------------------------------
# PPO 智能编排
# --------------------------------------------------------------------------
class PPOAgent:
    def __init__(self, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        self.net = ActorCritic()
        self.optim = torch.optim.Adam(self.net.parameters(), lr=C.LR)
        self.buf = {"s": [], "a": [], "mask": [], "lens": [],
                    "logp": [], "r": [], "v": []}
        self.steps = 0

    def _mask2d(self, env, req):
        mask = np.zeros((L_MAX, C.N_NODES), dtype=np.float32)
        L = len(req.chain)
        for l in range(L):
            mask[l] = env.candidate_mask(req, l)
        for l in range(L, L_MAX):
            mask[l] = 1.0
        return mask

    def select(self, env, req, deterministic=False):
        state = env.state_vec(req)
        mask2d = self._mask2d(env, req)
        L = len(req.chain)
        s = torch.from_numpy(state).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.net(s)
        logits = logits.view(1, L_MAX, C.N_NODES)
        m = torch.from_numpy(mask2d).bool().unsqueeze(0)
        logits = logits.masked_fill(~m, -1e9)
        dist = Categorical(logits=logits)
        if deterministic:
            action = dist.logits.argmax(-1)
        else:
            action = dist.sample()
        logp = dist.log_prob(action)
        action = action[0].tolist()
        logp = logp[0].tolist()
        sum_logp = float(sum(logp[:L]))
        return action, sum_logp, value.item(), state, mask2d

    def behavior_clone(self, states, actions, masks, lens, epochs=30):
        """行为克隆：以贪心演示初始化策略，保证不劣于贪心基线。"""
        if not states:
            return
        s = torch.from_numpy(np.array(states, dtype=np.float32))
        a = torch.tensor(actions, dtype=torch.long)
        m = torch.from_numpy(np.array(masks, dtype=np.float32)).bool()
        ln = torch.tensor(lens, dtype=torch.long)
        pos = (torch.arange(L_MAX).unsqueeze(0) < ln.unsqueeze(1)).float()
        for _ in range(epochs):
            logits, _ = self.net(s)
            logits = logits.view(-1, L_MAX, C.N_NODES)
            logits = logits.masked_fill(~m, -1e9)
            logp = torch.log_softmax(logits, -1)
            ce = -(logp.gather(-1, a.unsqueeze(-1)).squeeze(-1) * pos).sum(-1).mean()
            self.optim.zero_grad()
            ce.backward()
            self.optim.step()

    def store(self, state, action, mask, lens, logp, reward, value):
        self.buf["s"].append(state)
        self.buf["a"].append(action)
        self.buf["mask"].append(mask)
        self.buf["lens"].append(lens)
        self.buf["logp"].append(logp)
        self.buf["r"].append(reward)
        self.buf["v"].append(value)
        self.steps += 1

    def update(self):
        s = torch.from_numpy(np.array(self.buf["s"], dtype=np.float32))
        a = torch.tensor(self.buf["a"], dtype=torch.long)
        mask = torch.from_numpy(np.array(self.buf["mask"], dtype=np.float32)).bool()
        lens = torch.tensor(self.buf["lens"], dtype=torch.long)
        old_logp = torch.tensor(self.buf["logp"], dtype=torch.float32)
        r = torch.tensor(self.buf["r"], dtype=torch.float32)
        v_old = torch.tensor(self.buf["v"], dtype=torch.float32)

        adv = r - v_old
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pos_mask = (torch.arange(L_MAX).unsqueeze(0) < lens.unsqueeze(1)).float()

        for _ in range(C.PPO_EPOCHS):
            logits, v = self.net(s)
            logits = logits.view(-1, L_MAX, C.N_NODES)
            logits = logits.masked_fill(~mask, -1e9)
            dist = Categorical(logits=logits)
            logp = (dist.log_prob(a) * pos_mask).sum(-1)
            ratio = torch.exp(logp - old_logp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - C.EPS_CLIP, 1 + C.EPS_CLIP) * adv
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = ((v - r) ** 2).mean()
            entropy = (dist.entropy() * pos_mask).sum(-1).mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            self.optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.optim.step()

        self.buf = {"s": [], "a": [], "mask": [], "lens": [],
                    "logp": [], "r": [], "v": []}


# --------------------------------------------------------------------------
# LSTM 负载预测
# --------------------------------------------------------------------------
class Predictor:
    """负载预测器封装，kind ∈ {lstm, gru, attn}。"""

    def __init__(self, seed=None, kind="lstm"):
        if seed is not None:
            torch.manual_seed(seed)
        if kind == "gru":
            self.net = GRUPredictor(FEATURE_DIM, FEATURE_DIM)
        elif kind == "attn":
            self.net = AttentionPredictor(FEATURE_DIM, FEATURE_DIM)
        else:
            self.net = LSTMPredictor(FEATURE_DIM, FEATURE_DIM)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.loss_fn = nn.MSELoss()

    def train(self, X, Y, epochs=C.LSTM_EPOCHS):
        Xt = torch.from_numpy(np.array(X, dtype=np.float32))
        Yt = torch.from_numpy(np.array(Y, dtype=np.float32))
        n = len(Xt)
        for ep in range(epochs):
            self.net.train()
            idx = torch.randperm(n)
            for b in range(0, n, 32):
                bidx = idx[b:b + 32]
                pred = self.net(Xt[bidx])
                loss = self.loss_fn(pred, Yt[bidx])
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
        return

    def predict(self, x):
        self.net.eval()
        with torch.no_grad():
            xt = torch.from_numpy(np.array(x, dtype=np.float32)).unsqueeze(0)
            out = self.net(xt)
        return out[0].numpy()


class NoisyPredictor:
    """包装预测器，向预测输出注入高斯噪声以模拟不同等级的预测误差。"""

    def __init__(self, base, noise=0.0, seed=0):
        self.base = base
        self.noise = noise
        self.rng = np.random.RandomState(seed)

    def predict(self, x):
        out = self.base.predict(x)
        if self.noise > 0:
            out = out + self.rng.normal(0.0, self.noise, out.shape)
        return out


# --------------------------------------------------------------------------
# 调度器
# --------------------------------------------------------------------------
DENORM = C.BASE_ARRIVAL * C.PEAK_RATIO


def build_reactive_scheduler():
    def schedule(env):
        env.scale_to_target(env.last_lam)
    return schedule


def build_proactive_scheduler(predictor, allow_migrate=True):
    def schedule(env):
        if len(env.history) < C.T_HIST:
            env.scale_to_target(env.last_lam)
            return
        seq = []
        for (lam, utils) in env.history[-C.T_HIST:]:
            seq.append([lam] + list(utils))
        x = np.array(seq, dtype=np.float32)
        pred = predictor.predict(x)                 # (H_PRED, FEATURE_DIM)
        # 对未来 H 时隙到达率取最大值（主动预扩容以覆盖峰值）
        lam_hat = float(pred[:, 0].max()) * DENORM    # 归一化 -> req/slot
        env.scale_to_target(lam_hat)
        pred_utils = pred[:, 1:].mean(axis=0)
        env.migrate_from_overloaded(pred_utils, allow_migrate)
    return schedule


def build_ua_scheduler(predictor, allow_migrate=True):
    """预测不确定性感知（UA）调度器：
    以预测误差的指数滑动平均度量不确定性，在主动与反应式模式间连续切换。
    - 低不确定性：纯主动扩容（含迁移），充分享受预测收益；
    - 高不确定性：纯反应式保守调整，避免误调度；
    - 中间区间：按不确定性线性插值两种模式的目标实例数。
    """
    st = {"U": 0.0}

    def schedule(env):
        lam = env.lam
        if len(env.history) < C.T_HIST:
            env.scale_to_target(env.last_lam)
            return
        seq = []
        for (lam_n, utils) in env.history[-C.T_HIST:]:
            seq.append([lam_n] + list(utils))
        x = np.array(seq, dtype=np.float32)
        pred = predictor.predict(x)                 # (H_PRED, FEATURE_DIM)
        lam_hat = float(pred[0, 0]) * DENORM          # 单步预测（用于误差估计）
        # 更新预测误差 EMA（归一化绝对误差）
        err = abs(lam_hat - lam) / max(1.0, lam)
        st["U"] = (1.0 - C.UA_ALPHA) * st["U"] + C.UA_ALPHA * err
        # 模式切换
        lam_max = float(pred[:, 0].max()) * DENORM
        if st["U"] <= C.UA_TAU_LOW:
            env.scale_to_target(lam_max)
            pred_utils = pred[:, 1:].mean(axis=0)
            env.migrate_from_overloaded(pred_utils, allow_migrate)
        elif st["U"] >= C.UA_TAU_HIGH:
            env.scale_to_target(env.last_lam)
        else:
            w = (C.UA_TAU_HIGH - st["U"]) / (C.UA_TAU_HIGH - C.UA_TAU_LOW)
            lam_target = w * lam_max + (1.0 - w) * env.last_lam
            env.scale_to_target(lam_target)
    return schedule
