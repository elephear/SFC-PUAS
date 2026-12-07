# -*- coding: utf-8 -*-
"""仿真器规模—开销测量：证明"规模实验由离散事件仿真承担，不依赖宿主性能"。

对 N_EDGE ∈ {12, 24, 48, 96} 构造拓扑，跑 T 个时隙（贪心编排 + 反应式调度），
记录墙钟时间、每时隙耗时、Python 峰值内存与本机 CPU 型号，结果写入
data/scale_cost.csv。

运行：python run_scale_cost.py
"""
import csv
import os
import platform
import time
import tracemalloc

import numpy as np

from config import C
from sim import Env
from agents import greedy_placement, build_reactive_scheduler

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

N_LIST = [12, 24, 48, 96]
T_SLOTS = 240


def run_one(n_edge, seed=42):
    C.N_EDGE = n_edge
    C.N_NODES = n_edge + 1
    env = Env(seed=seed)
    sched = build_reactive_scheduler()
    env.reset()
    tracemalloc.start()
    t0 = time.perf_counter()
    while env.slot < T_SLOTS:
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
    dt = time.perf_counter() - t0
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rep = env.report()
    return {
        "n_edge": n_edge,
        "n_nodes": n_edge + 1,
        "slots": T_SLOTS,
        "wall_sec": round(dt, 3),
        "ms_per_slot": round(1000.0 * dt / T_SLOTS, 2),
        "peak_mem_mb": round(peak / 1024.0 / 1024.0, 2),
        "accept_rate": round(rep["accept_rate"], 4),
        "avg_delay_ms": round(rep["avg_delay"], 2),
    }


def main():
    np.random.seed(C.SEED)
    print("CPU:", platform.processor() or platform.machine())
    print("Python:", platform.python_version())
    rows = []
    for n in N_LIST:
        r = run_one(n)
        rows.append(r)
        print("N_EDGE=%3d  wall=%7.3fs  %6.2f ms/slot  peak=%7.2f MB  "
              "delay=%6.2f ms" % (r["n_edge"], r["wall_sec"], r["ms_per_slot"],
                                  r["peak_mem_mb"], r["avg_delay_ms"]))
    out = os.path.join(DATA_DIR, "scale_cost.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("已保存:", out)


if __name__ == "__main__":
    main()
