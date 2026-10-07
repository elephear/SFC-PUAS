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
