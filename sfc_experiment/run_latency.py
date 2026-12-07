# -*- coding: utf-8 -*-
"""决策时间实测实验（回应第 4 轮意见 9）。

测量并输出三类在线决策耗时：
- PPO 单请求编排推理延迟（ms/请求）；
- LSTM 单时隙负载预测延迟（ms/时隙）；
- UA 调度单时隙总开销（预测 + 模式切换 + 扩缩容，ms/时隙）。
并在不同拓扑规模（12/24/48 边缘节点）下考察扩展性。

由于网络输入维度与拓扑规模耦合，不同规模需在独立进程中重新导入模块，
故本脚本采用子进程方式依次测量各规模。

运行：python run_latency.py
输出：data/latency.csv
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def measure(n_edge):
    from config import C
    C.N_EDGE = n_edge
    C.N_NODES = n_edge + 1
    from sim import Env
    from agents import (PPOAgent, Predictor, NoisyPredictor,
                        build_reactive_scheduler, build_ua_scheduler)

    # ---- 1) PPO 单请求编排推理延迟 ----
    agent = PPOAgent(seed=C.SEED)
    env = Env(seed=C.SEED)
    sched_react = build_reactive_scheduler()
    env.reset()
    env.begin_slot(sched_react)
    for _ in range(100):
        req = env.next_request()
        if req is None:
            env.end_slot()
            env.begin_slot(sched_react)
            continue
        agent.select(env, req, deterministic=True)
    n = 0
    t0 = time.perf_counter()
    while n < 2000:
        req = env.next_request()
        if req is None:
            env.end_slot()
            env.begin_slot(sched_react)
            continue
        agent.select(env, req, deterministic=True)
        n += 1
    ppo_ms = (time.perf_counter() - t0) / n * 1000.0

    # ---- 2) LSTM 单时隙负载预测延迟 ----
    predictor = Predictor(seed=C.SEED, kind="lstm")
    x = np.random.randn(C.T_HIST, 1 + C.N_NODES).astype(np.float32)
    for _ in range(20):
        predictor.predict(x)
    t0 = time.perf_counter()
    for _ in range(200):
        predictor.predict(x)
    lstm_ms = (time.perf_counter() - t0) / 200.0 * 1000.0

    # ---- 3) UA 调度单时隙总开销 ----
    noisy = NoisyPredictor(predictor, noise=0.3, seed=7)
    sua = build_ua_scheduler(noisy, allow_migrate=False)
    env2 = Env(seed=C.SEED)
    env2.reset()
    while env2.slot < C.T_HIST + 10:
        env2.begin_slot(sua)
        while env2.next_request() is not None:
            pass
        env2.end_slot()
    t0 = time.perf_counter()
    for _ in range(100):
        env2.begin_slot(sua)
        while env2.next_request() is not None:
            pass
        env2.end_slot()
    ua_ms = (time.perf_counter() - t0) / 100.0 * 1000.0

    return {"n_edge": n_edge, "ppo_ms": ppo_ms, "lstm_ms": lstm_ms,
            "ua_slot_ms": ua_ms}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-edge", type=int, default=None)
    args = parser.parse_args()

    if args.n_edge is not None:
        row = measure(args.n_edge)
        print("RESULT_JSON:" + json.dumps(row))
        return

    rows = []
    for n_edge in (12, 24, 48):
        print(f"测量 {n_edge} 边缘节点规模 ...")
        out = subprocess.check_output(
            [sys.executable, os.path.abspath(__file__), "--n-edge", str(n_edge)],
            cwd=BASE_DIR)
        text = out.decode()
        line = [l for l in text.splitlines() if l.startswith("RESULT_JSON:")][0]
        row = json.loads(line.split("RESULT_JSON:", 1)[1])
        rows.append(row)
        print(f"    {n_edge}-edge: PPO={row['ppo_ms']:.3f}ms/req "
              f"LSTM={row['lstm_ms']:.3f}ms/slot UA={row['ua_slot_ms']:.3f}ms/slot")

    with open(os.path.join(DATA_DIR, "latency.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n_edge", "ppo_ms", "lstm_ms", "ua_slot_ms"])
        w.writeheader()
        w.writerows(rows)
    print("完成，结果保存至 data/latency.csv")


if __name__ == "__main__":
    main()
