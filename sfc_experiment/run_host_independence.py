# -*- coding: utf-8 -*-
"""宿主负载无关性验证：同一随机种子下，结果与机器繁忙程度无关。

对照 Mininet 这类"真实内核转发"的实验：节点一多/宿主繁忙时，排队时延会被
宿主 CPU 争用放大；而本文离散事件仿真器的指标由模型参数决定，宿主只影响
墙钟时间。本脚本在"空闲"与"4 个 CPU 抢占进程"两种条件下各跑一遍同一配置，
比较指标是否逐位一致，结果写入 data/host_independence.csv。

运行：python run_host_independence.py
"""
import csv
import os
import platform
import subprocess
import sys
import time

import numpy as np

from config import C, eval_seeds
from sim import Env
from agents import greedy_placement, build_reactive_scheduler
from run import simulate

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
N_BURNER = 4


def _burner():
    code = ("import time\n"
            "t=time.time()\n"
            "while time.time()-t < 60:\n"
            "    x=0\n"
            "    for i in range(200000): x+=i\n")
    return subprocess.Popen([sys.executable, "-c", code],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def _run(seed):
    env = Env(seed=seed)
    sched = build_reactive_scheduler()
    t0 = time.perf_counter()
    rep = simulate(env, "pred", scheduler=sched, train=False)
    dt = time.perf_counter() - t0
    return rep, dt


def main():
    np.random.seed(C.SEED)
    seed = eval_seeds()[0]
    print("CPU:", platform.processor() or platform.machine())

    rep_a, dt_a = _run(seed)
    print("空闲(基线)  wall=%.2fs  accept=%.4f delay=%.4f sla=%.4f util=%.4f"
          % (dt_a, rep_a["accept_rate"], rep_a["avg_delay"],
             rep_a["sla_rate"], rep_a["util"]))

    procs = [_burner() for _ in range(N_BURNER)]
    time.sleep(3)
    try:
        rep_b, dt_b = _run(seed)
    finally:
        for p in procs:
            p.terminate()
    print("%d 个 CPU 抢占进程  wall=%.2fs  accept=%.4f delay=%.4f sla=%.4f util=%.4f"
          % (N_BURNER, dt_b, rep_b["accept_rate"], rep_b["avg_delay"],
             rep_b["sla_rate"], rep_b["util"]))

    keys = ("accept_rate", "avg_delay", "sla_rate", "util", "avg_power")
    same = all(abs(rep_a[k] - rep_b[k]) < 1e-12 for k in keys)
    print("指标是否逐位一致:", same)
    print("墙钟放大倍数: %.2fx（仅影响运行时间，不影响指标）" % (dt_b / dt_a))

    out = os.path.join(DATA_DIR, "host_independence.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "wall_sec"] + list(keys))
        w.writerow(["idle", round(dt_a, 3)] + [rep_a[k] for k in keys])
        w.writerow(["cpu_busy_%d" % N_BURNER, round(dt_b, 3)] +
                   [rep_b[k] for k in keys])
    print("已保存:", out)


if __name__ == "__main__":
    main()
