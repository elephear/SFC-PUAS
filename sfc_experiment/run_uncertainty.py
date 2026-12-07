# -*- coding: utf-8 -*-
"""不确定性估计方法对比：EMA vs 深度集成（Deep Ensemble） vs MC-Dropout。

统一评估协议（回应第 4 轮意见 7）：所有方法共用 eval_seeds()，每个 run 独立构造
噪声预测器（噪声种子随 run 递增），保证与 run.py 预测器对比、run_sensitivity.py、
run_scale.py 中"σ=0.3 + 贪心路由 + LSTM + UA 默认参数"配置的结果完全一致。

运行：python run_uncertainty.py
输出：data/uncertainty.csv
"""

import csv
import os

import numpy as np
import torch

from config import C, eval_seeds
from sim import Env
from nets import MCDropoutLSTMPredictor
from agents import (Predictor, NoisyPredictor, EnsemblePredictor,
                    MCDropoutPredictor, build_proactive_scheduler,
                    build_ua_scheduler, build_ua_stateless_scheduler)
from run import collect_traces, simulate

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FEATURE_DIM = 1 + C.N_NODES


def build_xy(hist):
    X, Y = [], []
    for t in range(C.T_HIST, len(hist) - C.H_PRED):
        x = [np.array([h[0]] + list(h[1]), dtype=np.float32)
             for h in hist[t - C.T_HIST:t]]
        y = [np.array([h[0]] + list(h[1]), dtype=np.float32)
             for h in hist[t:t + C.H_PRED]]
        X.append(np.stack(x))
        Y.append(np.stack(y))
    return X, Y


def train_mc(hist, seed, epochs=C.LSTM_EPOCHS, p=0.2):
    torch.manual_seed(seed)
    X, Y = build_xy(hist)
    net = MCDropoutLSTMPredictor(FEATURE_DIM, FEATURE_DIM, p=p)
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    Xt = torch.from_numpy(np.array(X, dtype=np.float32))
    Yt = torch.from_numpy(np.array(Y, dtype=np.float32))
    n = len(Xt)
    for ep in range(epochs):
        net.train()
        idx = torch.randperm(n)
        for b in range(0, n, 32):
            bidx = idx[b:b + 32]
            pred = net(Xt[bidx])
            loss = loss_fn(pred, Yt[bidx])
            optim.zero_grad()
            loss.backward()
            optim.step()
    net.eval()
    return net


class NoisyEnsemble:
    """集成 + 噪声：每个成员独立注入噪声，均值为预测，成员间标准差为不确定性。"""

    def __init__(self, members, noise, seed):
        self.noisy = [NoisyPredictor(m, noise, seed + i)
                      for i, m in enumerate(members)]

    def predict(self, x):
        outs = [m.predict(x) for m in self.noisy]
        return np.mean(outs, axis=0)

    def uncertainty(self, x):
        outs = [m.predict(x) for m in self.noisy]
        lam = [float(o[0, 0]) for o in outs]
        mean = float(np.mean(lam))
        return float(np.std(lam) / max(1e-6, abs(mean)))


class NoisyMC:
    """MC-Dropout + 噪声：K 次随机前向传播，每次采样注入噪声。"""

    def __init__(self, net, K, noise, seed):
        self.net = net
        self.K = K
        self.noise = noise
        self.rng = np.random.RandomState(seed)

    def _samples(self, x):
        xs = np.array(x, dtype=np.float32)
        xt = torch.from_numpy(xs).unsqueeze(0)
        outs = []
        with torch.no_grad():
            was = self.net.training
            self.net.train()
            for _ in range(self.K):
                o = self.net(xt)[0].numpy()
                o = o + self.rng.normal(0.0, self.noise, o.shape)
                outs.append(o)
            if not was:
                self.net.eval()
        return outs

    def predict(self, x):
        return np.mean(self._samples(x), axis=0)

    def uncertainty(self, x):
        outs = self._samples(x)
        lam = [float(o[0, 0]) for o in outs]
        mean = float(np.mean(lam))
        return float(np.std(lam) / max(1e-6, abs(mean)))


def main():
    np.random.seed(C.SEED)
    seeds = eval_seeds()
    print("[1/3] 收集轨迹 ...")
    hist = collect_traces(seed=C.SEED)
    X, Y = build_xy(hist)

    print("[2/3] 训练预测器（单 LSTM / 集成 / MC-Dropout）...")
    pred_single = Predictor(seed=C.SEED, kind="lstm")
    pred_single.train(X, Y)

    members = []
    for s in (C.SEED + 1, C.SEED + 2, C.SEED + 3):
        p = Predictor(seed=s, kind="lstm")
        p.train(X, Y)
        members.append(p)

    mc_net = train_mc(hist, seed=C.SEED + 4)

    print("[3/3] 评估（噪声 σ=0.3，贪心路由，统一评估种子）...")

    # 阈值标定：不同不确定性信号量纲不同，为公平比较，统一按
    # "干净验证轨迹上 U 的 95% 分位" 作为 τ_low、τ_high=1.5·τ_low 标定。
    def calibrate_tau(signal_builder):
        log = []
        sched = signal_builder(log=log)
        env = Env(seed=seeds[0])
        simulate(env, "pred", scheduler=sched, train=False)
        u = np.array([x[1] for x in log if x[0] > C.T_WARMUP])
        tl = float(np.percentile(u, 95)) if len(u) else C.UA_TAU_LOW
        return tl, 1.5 * tl

    print("    标定 Ensemble / MC-Dropout 的切换阈值 ...")
    tau_ens = calibrate_tau(
        lambda log=None: build_ua_stateless_scheduler(
            members[0], EnsemblePredictor(members).uncertainty, log=log))
    mc_plain = MCDropoutPredictor(mc_net, K=20)
    tau_mc = calibrate_tau(
        lambda log=None: build_ua_stateless_scheduler(
            mc_plain, mc_plain.uncertainty, log=log))
    print("    tau_ens=(%.4f, %.4f)  tau_mc=(%.4f, %.4f)"
          % (tau_ens + tau_mc))

    def make_schedulers(run):
        """每个 run 构造独立的噪声预测器（相同噪声种子，保证跨方法噪声对齐）。"""
        sp = build_proactive_scheduler(
            NoisyPredictor(pred_single, noise=0.3, seed=7 + run), allow_migrate=False)
        sua = build_ua_scheduler(
            NoisyPredictor(pred_single, noise=0.3, seed=7 + run), allow_migrate=False)
        ens = NoisyEnsemble(members, noise=0.3, seed=7 + run)
        suae = build_ua_stateless_scheduler(
            ens, ens.uncertainty, allow_migrate=False,
            tau_low=tau_ens[0], tau_high=tau_ens[1])
        mc = NoisyMC(mc_net, K=20, noise=0.3, seed=7 + run)
        suamc = build_ua_stateless_scheduler(
            mc, mc.uncertainty, allow_migrate=False,
            tau_low=tau_mc[0], tau_high=tau_mc[1])
        return [("Proactive", sp, 1), ("UA-EMA", sua, 1),
                ("UA-Ensemble", suae, 3), ("UA-MCDropout", suamc, 20)]

    names = ["Proactive", "UA-EMA", "UA-Ensemble", "UA-MCDropout"]
    costs = {"Proactive": 1, "UA-EMA": 1, "UA-Ensemble": 3, "UA-MCDropout": 20}
    agg = {name: {"slas": [], "delays": [], "powers": []} for name in names}
    for run, seed in enumerate(seeds):
        for name, sched, _ in make_schedulers(run):
            env = Env(seed=seed)
            rep = simulate(env, "pred", scheduler=sched, train=False)
            agg[name]["slas"].append(rep["sla_rate"])
            agg[name]["delays"].append(rep["avg_delay"])
            agg[name]["powers"].append(rep["avg_power"])

    rows = []
    for name in names:
        rows.append({"method": name,
                     "sla_rate": float(np.mean(agg[name]["slas"])),
                     "avg_delay": float(np.mean(agg[name]["delays"])),
                     "avg_power": float(np.mean(agg[name]["powers"])),
                     "forward_passes": costs[name]})
        print(f"    {name}: SLA={rows[-1]['sla_rate']:.4f} "
              f"delay={rows[-1]['avg_delay']:.2f}ms "
              f"power={rows[-1]['avg_power']:.1f}W cost={costs[name]}")

    with open(os.path.join(DATA_DIR, "uncertainty.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "sla_rate", "avg_delay",
                                          "avg_power", "forward_passes"])
        w.writeheader()
        w.writerows(rows)
    print("完成，结果保存至 data/uncertainty.csv")


if __name__ == "__main__":
    main()
