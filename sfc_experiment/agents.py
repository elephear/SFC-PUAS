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
from nets import (ActorCritic, GNNActorCritic, LSTMPredictor, GRUPredictor,
                  AttentionPredictor, MCDropoutLSTMPredictor, L_MAX)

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
# GNN-PPO：图结构感知的策略梯度编排器
# --------------------------------------------------------------------------
class GNNPPOAgent:
    """图结构感知的 PPO 智能体。

    与 PPOAgent 的唯一区别在于状态表示：以 (节点特征, 邻接矩阵, 全局上下文)
    三元组替代扁平状态向量，使策略网络能感知网络拓扑结构，从而提升拓扑泛化
    能力（对应第 4 轮"拓扑泛化"意见与 GNN-DRL 同类方法思想）。

    select 返回的 state 为 (nf, adj, g) 三元组，其余接口与 PPOAgent 一致。
    """

    def __init__(self, node_dim, global_dim, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        self.net = GNNActorCritic(node_dim, global_dim)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=C.LR)
        self.buf = {"nf": [], "adj": [], "g": [], "a": [], "mask": [],
                    "lens": [], "logp": [], "r": [], "v": []}
        self.steps = 0

    def _mask2d(self, env, req):
        mask = np.zeros((L_MAX, C.N_NODES), dtype=np.float32)
        L = len(req.chain)
        for l in range(L):
            mask[l] = env.candidate_mask(req, l)
        for l in range(L, L_MAX):
            mask[l] = 1.0
        return mask

    def _state(self, env, req):
        return env.node_features(), env.adjacency(), env.global_vec(req)

    def select(self, env, req, deterministic=False):
        nf, adj, g = self._state(env, req)
        mask2d = self._mask2d(env, req)
        L = len(req.chain)
        x = torch.from_numpy(nf)
        a_mat = torch.from_numpy(adj)
        gv = torch.from_numpy(g)
        with torch.no_grad():
            logits, value = self.net(x, a_mat, gv)   # (L_MAX, N)
        m = torch.from_numpy(mask2d).bool()
        logits = logits.masked_fill(~m, -1e9)
        dist = Categorical(logits=logits)
        if deterministic:
            action = dist.logits.argmax(-1)
        else:
            action = dist.sample()
        logp = dist.log_prob(action)
        action = action.tolist()
        logp = logp.tolist()
        sum_logp = float(sum(logp[:L]))
        return action, sum_logp, float(value.item()), (nf, adj, g), mask2d

    def behavior_clone(self, states, actions, masks, lens, epochs=30):
        if not states:
            return
        nf = torch.from_numpy(np.array([s[0] for s in states], dtype=np.float32))
        adj = torch.from_numpy(np.array([s[1] for s in states], dtype=np.float32))
        g = torch.from_numpy(np.array([s[2] for s in states], dtype=np.float32))
        a = torch.tensor(actions, dtype=torch.long)
        m = torch.from_numpy(np.array(masks, dtype=np.float32)).bool()
        ln = torch.tensor(lens, dtype=torch.long)
        pos = (torch.arange(L_MAX).unsqueeze(0) < ln.unsqueeze(1)).float()
        for _ in range(epochs):
            logits, _ = self.net(nf, adj, g)          # (B, L_MAX, N)
            logits = logits.masked_fill(~m, -1e9)
            logp = torch.log_softmax(logits, -1)
            ce = -(logp.gather(-1, a.unsqueeze(-1)).squeeze(-1) * pos).sum(-1).mean()
            self.optim.zero_grad()
            ce.backward()
            self.optim.step()

    def store(self, state, action, mask, lens, logp, reward, value):
        nf, adj, g = state
        self.buf["nf"].append(nf)
        self.buf["adj"].append(adj)
        self.buf["g"].append(g)
        self.buf["a"].append(action)
        self.buf["mask"].append(mask)
        self.buf["lens"].append(lens)
        self.buf["logp"].append(logp)
        self.buf["r"].append(reward)
        self.buf["v"].append(value)
        self.steps += 1

    def update(self):
        nf = torch.from_numpy(np.array(self.buf["nf"], dtype=np.float32))
        adj = torch.from_numpy(np.array(self.buf["adj"], dtype=np.float32))
        g = torch.from_numpy(np.array(self.buf["g"], dtype=np.float32))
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
            logits, v = self.net(nf, adj, g)          # (B, L_MAX, N)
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

        self.buf = {"nf": [], "adj": [], "g": [], "a": [], "mask": [],
                    "lens": [], "logp": [], "r": [], "v": []}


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


class EnsemblePredictor:
    """深度集成预测器：M 个不同种子训练的同构预测器，预测取均值，
    不确定性取各成员对到达率预测的归一化标准差。"""

    def __init__(self, members):
        self.members = members

    def predict(self, x):
        outs = [m.predict(x) for m in self.members]
        return np.mean(outs, axis=0)

    def uncertainty(self, x):
        outs = [m.predict(x) for m in self.members]
        lam_hats = [float(o[0, 0]) for o in outs]
        mean = float(np.mean(lam_hats))
        return float(np.std(lam_hats) / max(1e-6, abs(mean)))


class MCDropoutPredictor:
    """MC-Dropout 预测器：以 Dropout 的 K 次随机前向传播估计预测不确定性。"""

    def __init__(self, net, K=20):
        self.net = net
        self.K = K

    def _mc(self, x):
        xs = np.array(x, dtype=np.float32)
        xt = torch.from_numpy(xs).unsqueeze(0)
        outs = []
        with torch.no_grad():
            was_training = self.net.training
            self.net.train()          # 启用 Dropout
            for _ in range(self.K):
                outs.append(self.net(xt)[0].numpy())
            if not was_training:
                self.net.eval()
        return outs

    def predict(self, x):
        return np.mean(self._mc(x), axis=0)

    def uncertainty(self, x):
        outs = self._mc(x)
        lam_hats = [float(o[0, 0]) for o in outs]
        mean = float(np.mean(lam_hats))
        return float(np.std(lam_hats) / max(1e-6, abs(mean)))


# --------------------------------------------------------------------------
# 调度器
# --------------------------------------------------------------------------
DENORM = C.BASE_ARRIVAL * C.PEAK_RATIO


def build_reactive_scheduler():
    def schedule(env):
        env.scale_to_target(env.last_lam)
    return schedule


def _recent_window(env, lag):
    """取调度器可见的最近 C.T_HIST 个时隙观测（lag 为信息滞后时隙数）。"""
    if lag and lag > 0:
        return env.history[-C.T_HIST - lag: -lag]
    return env.history[-C.T_HIST:]


def build_proactive_scheduler(predictor, allow_migrate=False, lag=0):
    def schedule(env):
        if len(env.history) < C.T_HIST + lag:
            env.scale_to_target(env.last_lam)
            return
        seq = []
        for (lam, utils) in _recent_window(env, lag):
            seq.append([lam] + list(utils))
        x = np.array(seq, dtype=np.float32)
        pred = predictor.predict(x)                 # (H_PRED, FEATURE_DIM)
        # 对未来 H 时隙到达率取最大值（主动预扩容以覆盖峰值）
        lam_hat = float(pred[:, 0].max()) * DENORM    # 归一化 -> req/slot
        env.scale_to_target(lam_hat)
        pred_utils = pred[:, 1:].mean(axis=0)
        env.migrate_from_overloaded(pred_utils, allow_migrate)
    return schedule


def build_ua_scheduler(predictor, allow_migrate=False,
                       alpha=None, tau_low=None, tau_high=None, lag=0,
                       log=None, oracle=False):
    """预测不确定性感知（UA）调度器（严格因果版本）。

    以**单步预测误差**的指数滑动平均（EMA）度量不确定性，在主动与反应式
    模式间连续切换：
    - 低不确定性：纯主动扩容（含迁移），充分享受预测收益；
    - 高不确定性：纯反应式保守调整，避免误调度；
    - 中间区间：按不确定性线性插值两种模式的目标实例数。

    因果性说明：时隙 t 开始时，调度器只能看到截至 t-1 的实际观测（到达率与
    节点利用率）。因此 EMA 更新的误差项取"上一时隙做出的单步预测"与"上一
    时隙的实际到达率"之差，即 e_{t-1}=|λ̂_{t-1}-λ_{t-1}|/λ_{t-1}；反应式
    分支的供给基准同样取最近可见的实际到达率，不使用当前时隙的真实负载。

    alpha / tau_low / tau_high 可覆盖全局配置，用于超参数敏感性实验；
    lag 为状态信息滞后时隙数（用于采样周期/信息滞后敏感性实验）；
    log 若为 list，则逐时隙记录 (U, mode)，用于不确定性诊断。
    """
    alpha = C.UA_ALPHA if alpha is None else alpha
    tau_low = C.UA_TAU_LOW if tau_low is None else tau_low
    tau_high = C.UA_TAU_HIGH if tau_high is None else tau_high
    st = {"U": 0.0, "hats": []}

    def schedule(env):
        # 每个新仿真轨迹（env.reset 后 slot 回到 1）重置 EMA 状态，避免跨 run 污染
        if env.slot == 1:
            st["U"] = 0.0
            st["hats"] = []
        if len(env.history) < C.T_HIST + lag:
            env.scale_to_target(env.last_lam)
            return
        # ---- 1) 预测：输入窗口仅含已观测历史 ----
        win = _recent_window(env, lag)
        x = np.array([[lam_n] + list(utils) for (lam_n, utils) in win],
                     dtype=np.float32)
        pred = predictor.predict(x)                  # (H_PRED, FEATURE_DIM)
        lam_max = float(pred[:, 0].max()) * DENORM     # 未来 H 时隙预测峰值
        lam_hat_1 = float(pred[0, 0]) * DENORM         # 单步预测（本时隙）
        hat_ref = lam_hat_1
        # ---- 2) 不确定性更新：仅使用已完成观测（因果） ----
        if oracle:
            # 非因果对照（仅用于消融）：以当前时隙真实到达率评估误差
            lam_react = env.lam
            err = abs(lam_hat_1 - lam_react) / max(1.0, lam_react)
            st["U"] = (1.0 - alpha) * st["U"] + alpha * err
        else:
            lam_react = env.history[-1 - lag][0] * DENORM  # 最近可见实际到达率
            if len(st["hats"]) > lag:
                hat_ref = st["hats"][-1 - lag]
                err = abs(hat_ref - lam_react) / max(1.0, lam_react)
                st["U"] = (1.0 - alpha) * st["U"] + alpha * err
            st["hats"].append(lam_hat_1)
        # ---- 3) 模式切换 ----
        if st["U"] <= tau_low:
            mode = 1
            env.scale_to_target(lam_max)
            pred_utils = pred[:, 1:].mean(axis=0)
            env.migrate_from_overloaded(pred_utils, allow_migrate)
        elif st["U"] >= tau_high:
            mode = 0
            env.scale_to_target(lam_react)
        else:
            mode = (tau_high - st["U"]) / max(1e-6, tau_high - tau_low)
            lam_target = mode * lam_max + (1.0 - mode) * lam_react
            env.scale_to_target(lam_target)
        if log is not None:
            log.append((env.slot, st["U"], mode, hat_ref, lam_react))
    return schedule


def build_ua_stateless_scheduler(predictor, uncertainty_fn, allow_migrate=False,
                                 tau_low=None, tau_high=None, log=None):
    """基于无状态不确定性信号（深度集成 / MC-Dropout）的 UA 调度器。

    与 build_ua_scheduler 的差异：不确定性由 uncertainty_fn(x) 每时隙直接
    给出（如集成成员间标准差、MC 采样方差），而非误差 EMA 的时序平滑。
    模式切换逻辑与 EMA 版本一致，保证对比公平。
    """
    tau_low = C.UA_TAU_LOW if tau_low is None else tau_low
    tau_high = C.UA_TAU_HIGH if tau_high is None else tau_high

    def schedule(env):
        if len(env.history) < C.T_HIST:
            env.scale_to_target(env.last_lam)
            return
        seq = []
        for (lam_n, utils) in env.history[-C.T_HIST:]:
            seq.append([lam_n] + list(utils))
        x = np.array(seq, dtype=np.float32)
        pred = predictor.predict(x)
        U = float(uncertainty_fn(x))
        lam_max = float(pred[:, 0].max()) * DENORM
        if log is not None:
            log.append((env.slot, U, 0.0))
        if U <= tau_low:
            env.scale_to_target(lam_max)
            pred_utils = pred[:, 1:].mean(axis=0)
            env.migrate_from_overloaded(pred_utils, allow_migrate)
        elif U >= tau_high:
            env.scale_to_target(env.last_lam)
        else:
            w = (tau_high - U) / max(1e-6, tau_high - tau_low)
            lam_target = w * lam_max + (1.0 - w) * env.last_lam
            env.scale_to_target(lam_target)
    return schedule
