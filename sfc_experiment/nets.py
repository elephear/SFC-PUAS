# -*- coding: utf-8 -*-
"""神经网络模块：PPO Actor-Critic 与 LSTM 负载预测器（PyTorch 实现）。"""

import math

import torch
import torch.nn as nn

from config import C

L_MAX = max(len(s) for s in C.SFC_TYPES)
STATE_DIM = 2 * C.N_NODES + C.K_SFC + 3
N_ACTIONS = L_MAX * C.N_NODES


def _ortho_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class ActorCritic(nn.Module):
    """策略网络：输出 L_MAX*N 的 logits 与标量状态价值。"""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(STATE_DIM, C.HIDDEN), nn.Tanh(),
            nn.Linear(C.HIDDEN, C.HIDDEN), nn.Tanh(),
        )
        self.actor = nn.Linear(C.HIDDEN, N_ACTIONS)
        self.critic = nn.Linear(C.HIDDEN, 1)
        self.apply(_ortho_init)

    def forward(self, s):
        h = self.body(s)
        logits = self.actor(h)
        value = self.critic(h).squeeze(-1)
        return logits, value


class LSTMPredictor(nn.Module):
    """双层 LSTM：输入过去 T_HIST 时隙特征，预测未来 H_PRED 时隙。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.lstm = nn.LSTM(in_dim, C.LSTM_HIDDEN, num_layers=2, batch_first=True)
        self.head = nn.Linear(C.LSTM_HIDDEN, out_dim)

    def forward(self, x):
        out, _ = self.lstm(x)          # (B, T, H)
        out = out[:, -C.H_PRED:, :]    # 取最后 H_PRED 步
        out = self.head(out)           # (B, H_PRED, out_dim)
        return out


class MCDropoutLSTMPredictor(nn.Module):
    """带 Dropout 层的 LSTM 预测器（用于 MC-Dropout 不确定性估计）。

    在训练模式下，head 前的 Dropout 提供随机前向传播，多次采样即可估计
    预测不确定性（方差）。"""
    def __init__(self, in_dim, out_dim, p=0.2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, C.LSTM_HIDDEN, num_layers=2, batch_first=True)
        self.drop = nn.Dropout(p)
        self.head = nn.Linear(C.LSTM_HIDDEN, out_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -C.H_PRED:, :]
        out = self.drop(out)
        out = self.head(out)
        return out


class GRUPredictor(nn.Module):
    """双层 GRU 预测器（与 LSTM 同构，作为对比基线）。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.gru = nn.GRU(in_dim, C.LSTM_HIDDEN, num_layers=2, batch_first=True)
        self.head = nn.Linear(C.LSTM_HIDDEN, out_dim)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -C.H_PRED:, :]
        out = self.head(out)
        return out


class AttentionPredictor(nn.Module):
    """轻量多头自注意力预测器（Transformer 简化版）。"""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.d_model = 64
        self.proj = nn.Linear(in_dim, self.d_model)
        self.attn = nn.MultiheadAttention(self.d_model, num_heads=4,
                                          batch_first=True)
        self.head = nn.Linear(self.d_model, out_dim)

    def forward(self, x):
        h = self.proj(x)                      # (B, T, d_model)
        h, _ = self.attn(h, h, h)             # (B, T, d_model)
        h = h[:, -C.H_PRED:, :]               # 取最后 H_PRED 步
        out = self.head(h)                    # (B, H_PRED, out_dim)
        return out


# --------------------------------------------------------------------------
# GCN-DQN 基线（图神经网络 + 深度 Q 网络，回应第 4 轮意见 6）
# --------------------------------------------------------------------------
class GCNLayer(nn.Module):
    """图卷积层（谱域一阶近似，纯 PyTorch 实现，不依赖 PyG）。

    Z = σ(Â X W)，Â 为外部传入的归一化邻接矩阵。
    同时支持单样本 (N, dim)/(N, N) 与 batch (B, N, dim)/(B, N, N) 输入。
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, adj):
        support = self.linear(x)                  # (N,out) 或 (B,N,out)
        out = torch.matmul(adj, support) + self.bias
        return out


class GCNDQN(nn.Module):
    """GCN-DQN：GCN 提取拓扑邻域的节点嵌入，DQN 头输出联合动作 Q 值。

    输入：
    - x  ：节点特征 (N, NODE_FEAT_DIM)
    - adj：归一化邻接矩阵 (N, N)
    - g  ：全局上下文 (GLOBAL_DIM,)
    输出：Q 值矩阵 (L_MAX, N_NODES)，Q[l, i] 表示第 l 个 VNF 放置到节点 i 的价值。
    """

    def __init__(self, node_dim, global_dim, hidden=None, n_nodes=None):
        super().__init__()
        hidden = C.GCN_HIDDEN if hidden is None else hidden
        self.gcn1 = GCNLayer(node_dim, hidden)
        self.gcn2 = GCNLayer(hidden, hidden)
        self.act = nn.ReLU()
        self.head = nn.Sequential(
            nn.Linear(hidden + global_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, L_MAX),
        )

    def forward(self, x, adj, g):
        # x: (N,node_dim)/(B,N,node_dim)；adj: (N,N)/(B,N,N)；g: (global_dim)/(B,global_dim)
        z = self.act(self.gcn1(x, adj))
        z = self.act(self.gcn2(z, adj))                 # (N,H) 或 (B,N,H)
        if z.dim() == 3:
            B, N, _ = z.shape
            g_rep = g.unsqueeze(1).expand(-1, N, -1)    # (B,N,global_dim)
            q = self.head(torch.cat([z, g_rep], dim=-1))  # (B,N,L_MAX)
            return q.transpose(1, 2)                    # (B,L_MAX,N)
        n = z.size(0)
        g_rep = g.unsqueeze(0).expand(n, -1)            # (N,global_dim)
        h = torch.cat([z, g_rep], dim=-1)               # (N,hidden+global_dim)
        q = self.head(h)                                # (N,L_MAX)
        return q.transpose(0, 1)                        # (L_MAX,N)


# --------------------------------------------------------------------------
# GNN-PPO（图结构感知的策略梯度编排器，借鉴 GCN-DQN 的图结构先验思想）
# --------------------------------------------------------------------------
class GNNActorCritic(nn.Module):
    """图结构感知的 PPO Actor-Critic。

    相比全连接 ActorCritic，用 GCN 对节点特征 + 邻接矩阵编码得到拓扑感知的
    节点嵌入，再与全局上下文（SFC 类型、到达率、时间相位）拼接，输出每个
    VNF 位置的节点选择 logits 与状态价值。该结构将图结构先验引入策略梯度
    框架，旨在提升训练/测试拓扑不一致时的泛化能力。

    输入：
    - x  ：节点特征 (N, node_dim) / (B, N, node_dim)
    - adj：归一化邻接矩阵 (N, N) / (B, N, N)
    - g  ：全局上下文 (global_dim,) / (B, global_dim)
    输出：logits (L_MAX, N) / (B, L_MAX, N)，value (1,) / (B,)
    """

    def __init__(self, node_dim, global_dim, hidden=None):
        super().__init__()
        hidden = C.GCN_HIDDEN if hidden is None else hidden
        self.gcn1 = GCNLayer(node_dim, hidden)
        self.gcn2 = GCNLayer(hidden, hidden)
        self.act = nn.ReLU()
        self.g_proj = nn.Sequential(nn.Linear(global_dim, hidden), nn.Tanh())
        self.actor = nn.Linear(2 * hidden, L_MAX)
        self.critic = nn.Linear(hidden, 1)
        self.apply(_ortho_init)

    def forward(self, x, adj, g):
        z = self.act(self.gcn1(x, adj))
        z = self.act(self.gcn2(z, adj))                 # (N,H) 或 (B,N,H)
        if z.dim() == 3:
            B, N, _ = z.shape
            gp = self.g_proj(g)                         # (B,H)
            zg = torch.cat([z, gp.unsqueeze(1).expand(-1, N, -1)], dim=-1)
            logits = self.actor(zg).transpose(1, 2)     # (B,L_MAX,N)
            value = self.critic(z.mean(dim=1)).squeeze(-1)  # (B,)
            return logits, value
        n = z.size(0)
        gp = self.g_proj(g)                             # (H,)
        zg = torch.cat([z, gp.unsqueeze(0).expand(n, -1)], dim=-1)
        logits = self.actor(zg).transpose(0, 1)         # (L_MAX,N)
        value = self.critic(z.mean(dim=0)).squeeze(-1)  # 标量
        return logits, value
