# -*- coding: utf-8 -*-
"""ns-3 可行性验证驱动（12 节点 / 1 个种子 / 720 时隙 / 贪心+反应式）。

流程：
1) 用现有 Python 仿真器跑同一轨迹，记录每时隙实例数、节点利用率、每请求放置；
2) 把同一组决策写成 ns-3 场景文件；
3) ns-3 分别在两种服务时延口径下重放：
   mode 0：论文标定公式 p0*(1+0.5u)/(1-rho)（与 Python 同口径）
   mode 1：物理自洽的 M/M/n（每实例服务率 mu，指数服务时间）
4) 输出对比 CSV 与表格。
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def greedy(env, req, C):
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


def act_est(env, req, placement, C):
    """复刻 sim.Env.act，并返回该时刻的时延估计（act 口径）。"""
    est = 0.0
    prev = req.ingress
    for l, f in enumerate(req.chain):
        i = placement[l]
        env.slot_load[(i, f)] += 1.0
        est += env.link_delay[prev, i]
        p0 = C.VNF_TYPES[f][4]
        n = env.ready_count(i, f)
        mu_slot = C.VNF_TYPES[f][3] * C.SLOT_SEC
        rho = min(0.9, env.slot_load[(i, f)] / max(1e-9, n * mu_slot))
        est += p0 * (1.0 + 0.5 * env.nodes[i].deploy_util()) / (1.0 - rho)
        prev = i
    est += env.link_delay[prev, req.ingress]
    req.placement = placement
    env.slot_assigned.append(req)
    env.accepted += 1
    return est


def stats(delays, budgets):
    if not delays:
        return float('nan'), float('nan')
    d = np.asarray(delays, dtype=float)
    b = np.asarray(budgets, dtype=float)
    return float(d.mean()), float((d > b).mean())


def build_scenario(C, env, out_path):
    inst_slots, util_slots, q_slots, rate_slots = [], [], [], []
    est_delays, budgets, final_delays = [], [], []
    rid = 0
    for _ in range(C.T_TOTAL):
        env.begin_slot(lambda e: e.scale_to_target(e.last_lam))
        inst = []
        for nd in env.nodes:
            row = [0] * C.K_VNF
            for f, n in nd.instances.items():
                row[f] = n
            inst.append(row)
        nreq = len(env.queue)
        reqs = []
        for k in range(nreq):
            req = env.next_request()
            pl = greedy(env, req, C)
            if pl is None:
                env.reject(req)
                continue
            est_delays.append(act_est(env, req, pl, C))
            budgets.append(req.budget)
            arr = (env.slot - 1) * C.SLOT_SEC + (k + 0.5) * C.SLOT_SEC / max(1, nreq)
            reqs.append((rid, arr, list(req.chain), req.ingress, req.budget, pl))
            rid += 1
        env.end_slot()
        for req in env.slot_assigned:
            final_delays.append(req.delay)
        # 时隙末动态利用率（与 sim.Env._finalize_delays 一致），供 mode0 复现
        rate = {}
        for (i, f), cnt in env.slot_load.items():
            rate[(i, f)] = cnt / C.SLOT_SEC
        rmat = [[0.0] * C.K_VNF for _ in range(C.N_NODES)]
        for (i, f), r in rate.items():
            rmat[i][f] = r
        util = []
        for i, nd in enumerate(env.nodes):
            proc = 0.0
            for f in range(C.K_VNF):
                proc += rate.get((i, f), 0.0) * C.VNF_TYPES[f][4] / 1000.0
            util.append(min(1.0, (nd.used_cpu() + proc) / max(1e-9, nd.cpu)))
        inst_slots.append(inst)
        util_slots.append(util)
        rate_slots.append(rmat)
        q_slots.append(reqs)

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('NSLOTS %d\n' % C.T_TOTAL)
        f.write('NNODES %d\n' % C.N_NODES)
        f.write('SLOTLEN %.3f\n' % C.SLOT_SEC)
        for t, (_, p0, mu) in enumerate([(v[0], v[4], v[3]) for v in C.VNF_TYPES]):
            f.write('P %d %.6f %.6f\n' % (t, p0, mu))
        for i in range(C.N_NODES):
            for j in range(i + 1, C.N_NODES):
                f.write('L %d %d %.6f\n' % (i, j, env.link_delay[i, j]))
        for s in range(C.T_TOTAL):
            slot = s + 1
            for i in range(C.N_NODES):
                f.write('U %d %d %.6f\n' % (slot, i, util_slots[s][i]))
            for i in range(C.N_NODES):
                for t in range(C.K_VNF):
                    f.write('I %d %d %d %d\n' % (slot, i, t, inst_slots[s][i][t]))
            for i in range(C.N_NODES):
                for t in range(C.K_VNF):
                    f.write('R %d %d %d %.9f\n' % (slot, i, t, rate_slots[s][i][t]))
            for (qid, arr, chain, ingress, budget, pl) in q_slots[s]:
                nodes = list(pl) + [0] * (6 - len(pl))
                types = list(chain) + [0] * (6 - len(chain))
                f.write('Q %d %d %.6f %d %d %.3f %s %s\n' % (
                    slot, qid, arr, len(chain), ingress, budget,
                    ' '.join(str(x) for x in nodes),
                    ' '.join(str(x) for x in types)))
    return est_delays, final_delays, budgets


def run_ns3(bin_path, scen, mode):
    t0 = time.time()
    p = subprocess.run([bin_path, '--scenario=' + scen, '--mode=%d' % mode],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=7200)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode('utf-8', 'replace')[-3000:])
    delays, summary = {}, None
    for line in p.stdout.decode('utf-8', 'replace').splitlines():
        if line.startswith('D '):
            _, rid, d = line.split()
            delays[int(rid)] = float(d) * 1000.0
        elif line.startswith('SUMMARY'):
            summary = line.split()
    return delays, summary, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sim-dir', default=os.path.join(HERE, 'sfc_experiment'))
    ap.add_argument('--ns3-dir', default='/home/sdn/sfc_ns3/ns-allinone-3.40/ns-3.40')
    ap.add_argument('--scenario', default=os.path.join(HERE, 'scenario.txt'))
    ap.add_argument('--out', default=os.path.join(HERE, 'poc_compare.csv'))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--slots', type=int, default=720)
    ap.add_argument('--py-only', action='store_true')
    ap.add_argument('--debug', action='store_true')
    args = ap.parse_args()

    sys.path.insert(0, args.sim_dir)
    from config import C
    from sim import Env

    C.N_EDGE = 12
    C.N_NODES = 13
    C.SEED = args.seed
    C.T_TOTAL = args.slots
    C.STARTUP_SLOTS = 0

    env = Env(seed=args.seed)
    est, final, budgets = build_scenario(C, env, args.scenario)
    total = env.total_req
    accepted = env.accepted
    util = float(np.mean(env.util_history[C.T_WARMUP:]))
    power = float(np.mean(env.energy_history[C.T_WARMUP:]))

    if args.py_only:
        print('scenario:', args.scenario, os.path.getsize(args.scenario), 'bytes')
        print('accepted/total = %d/%d' % (accepted, total))
        print('py_est  : avg=%.2f ms  sla=%.2f%%' % (stats(est, budgets)[0], 100 * stats(est, budgets)[1]))
        print('py_final: avg=%.2f ms  sla=%.2f%%' % (stats(final, budgets)[0], 100 * stats(final, budgets)[1]))
        print('power=%.2f W  util=%.4f' % (power, util))
        return

    bins = sorted(glob.glob(os.path.join(args.ns3_dir, 'build/scratch/ns3*-sfc-poc*')))
    bins = [b for b in bins if os.access(b, os.X_OK)]
    if not bins:
        raise SystemExit('ns-3 可执行文件未找到，请先编译 scratch/sfc-poc.cc')
    bin_path = bins[0]

    res = {}
    res['py_est'] = stats(est, budgets)
    res['py_final'] = stats(final, budgets)
    d0, s0, w0 = run_ns3(bin_path, args.scenario, 0)
    d1, s1, w1 = run_ns3(bin_path, args.scenario, 1)

    def from_ns3(delays):
        ds = [delays[r] for r in range(len(budgets)) if r in delays]
        bs = [budgets[r] for r in range(len(budgets)) if r in delays]
        return stats(ds, bs)

    res['ns3_mode0'] = from_ns3(d0)
    res['ns3_mode1'] = from_ns3(d1)
    if args.debug:
        print('py_final n=%d, ns3 mode0 n=%d, mode1 n=%d' % (len(final), len(d0), len(d1)))
        print('ns3 summaries:', s0, s1)
        for rid in range(min(8, len(final))):
            print('rid=%d py=%.2f ns3_0=%.2f budget=%.1f chain=%s' % (
                rid, final[rid], d0.get(rid, float('nan')), budgets[rid],
                ''))
        import collections
        diffs = [d0[r] - final[r] for r in range(len(final)) if r in d0]
        if diffs:
            a = np.asarray(diffs)
            print('diff ns3_0 - py_final: mean=%.2f ms p5=%.2f p50=%.2f p95=%.2f' % (
                a.mean(), np.percentile(a, 5), np.percentile(a, 50), np.percentile(a, 95)))

    rows = [
        ('Python 公式(act 口径)', res['py_est'][0], res['py_est'][1], power, util, accepted, total, 0.0),
        ('Python 公式(时隙末 dyn_util)', res['py_final'][0], res['py_final'][1], power, util, accepted, total, 0.0),
        ('ns-3 mode0 标定公式', res['ns3_mode0'][0], res['ns3_mode0'][1], power, util, accepted, total, w0),
        ('ns-3 mode1 物理 M/M/n', res['ns3_mode1'][0], res['ns3_mode1'][1], power, util, accepted, total, w1),
    ]
    with open(args.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['engine', 'avg_delay_ms', 'sla_rate', 'avg_power_W', 'util',
                    'accepted', 'total', 'wall_sec'])
        for r in rows:
            w.writerow([r[0], round(r[1], 3), round(r[2], 4), round(r[3], 2),
                        round(r[4], 4), r[5], r[6], round(r[7], 2)])

    print('%-28s %12s %9s %10s %8s %8s' % ('engine', 'avg_delay_ms', 'SLA%', 'power/W', 'util', 'wall/s'))
    for r in rows:
        print('%-28s %12.2f %8.2f%% %10.1f %8.3f %8.1f' % (
            r[0], r[1], 100 * r[2], r[3], r[4], r[7]))
    print('accepted/total = %d/%d, bin = %s' % (accepted, total, bin_path))
    print('saved:', args.out)


if __name__ == '__main__':
    main()
