# -*- coding: utf-8 -*-
"""SFC 边缘计算场景离散时隙仿真器（v2）。

模型说明：
- 节点：1 个中心云 + N_EDGE 个边缘节点；节点具有 CPU（核）与内存（GB）容量。
- VNF：K_VNF 类虚拟网络功能，每类具有 CPU/内存需求、实例服务速率 μ（req/s）与基础处理时间 p0。
- SFC：K_SFC 类服务功能链，为 VNF 类型的有序序列。
- 请求：非齐次泊松到达（双峰 + 突发），每个请求关联一条 SFC 与端到端延迟预算。
- 分层机制：
  * 调度层（时隙开始）：确定各 VNF 实例数量并执行扩缩容/迁移。
    反应式用上一时隙到达率；主动式用 LSTM 预测的下一时隙到达率。
  * 编排层（时隙内）：将每个请求的 VNF 路由到具有空闲处理容量的实例。
  * 实例在时隙内固定，超载表现为排队时延上升（M/M/1）。
"""

import math
import random
from collections import defaultdict, deque

import numpy as np

from config import C


class Node:
    def __init__(self, idx, cpu, mem, is_cloud):
        self.idx = idx
        self.cpu = cpu
        self.mem = mem
        self.is_cloud = is_cloud
        self.instances = defaultdict(int)   # vnf_type -> 实例数
        self.warming = defaultdict(list)    # vnf_type -> 冷启动中各实例的剩余等待时隙数

    def used_cpu(self):
        return sum(n * C.VNF_TYPES[f][1] for f, n in self.instances.items())

    def used_mem(self):
        return sum(n * C.VNF_TYPES[f][2] for f, n in self.instances.items())

    def free_cpu(self):
        return self.cpu - self.used_cpu()

    def free_mem(self):
        return self.mem - self.used_mem()

    def deploy_util(self):
        return min(1.0, self.used_cpu() / max(1e-9, self.cpu))

    def mem_util(self):
        return min(1.0, self.used_mem() / max(1e-9, self.mem))


class Request:
    __slots__ = ("rid", "sfc_idx", "chain", "budget", "ingress", "placement", "delay")

    def __init__(self, rid, sfc_idx, chain, budget, ingress):
        self.rid = rid
        self.sfc_idx = sfc_idx
        self.chain = chain
        self.budget = budget
        self.ingress = ingress
        self.placement = None
        self.delay = 0.0


class Env:
    L_MAX = max(len(s) for s in C.SFC_TYPES)

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.nprng = np.random.RandomState(seed)
        self._build_topology()
        self._vnf_freq()
        self.slot = 0
        self.arrival_scale = 1.0
        self.reset()

    def _build_topology(self):
        nodes = [Node(0, C.CLOUD_CPU, C.CLOUD_MEM, True)]
        for i in range(C.N_EDGE):
            cpu = self.rng.uniform(*C.EDGE_CPU_RANGE)
            mem = self.rng.uniform(*C.EDGE_MEM_RANGE)
            nodes.append(Node(i + 1, cpu, mem, False))
        self.nodes = nodes
        N = C.N_NODES
        self.link_delay = np.zeros((N, N))
        for i in range(N):
            for j in range(i + 1, N):
                d = self.rng.uniform(*C.LINK_DELAY_CLOUD) if (i == 0 or j == 0) \
                    else self.rng.uniform(*C.LINK_DELAY_EDGE)
                self.link_delay[i, j] = d
                self.link_delay[j, i] = d

    def _vnf_freq(self):
        """VNF 类型 f 在每个请求中的平均出现次数（用于实例需求折算）。"""
        self.vnf_freq = [0.0] * C.K_VNF
        for chain in C.SFC_TYPES:
            for f in chain:
                self.vnf_freq[f] += 1.0
        self.vnf_freq = [x / C.K_SFC for x in self.vnf_freq]

    def reset(self):
        for nd in self.nodes:
            nd.instances.clear()
            nd.warming.clear()
        self.slot = 0
        self.last_lam = C.BASE_ARRIVAL
        self._reset_metrics()
        self.queue = deque()

    def _reset_metrics(self):
        self.total_req = 0
        self.accepted = 0
        self.sla_viol = 0
        self.delays = []
        self.util_history = []
        self.energy_history = []
        self.scale_ops = 0
        self.migrate_ops = 0
        self.history = []           # (lam_norm, node_utils)
        self.slot_load = defaultdict(float)
        self.slot_assigned = []

    # ----- 负载 -----
    def arrival_rate(self, t_slot, offset=C.T_OFFSET):
        sec = (t_slot + offset) * C.SLOT_SEC
        hour = (sec / 3600.0) % 24.0
        lam = C.BASE_ARRIVAL * self.arrival_scale
        if 8.0 <= hour < 10.0 or 18.0 <= hour < 20.0:
            lam = C.BASE_ARRIVAL * C.PEAK_RATIO * self.arrival_scale
        if self.rng.random() < C.BURST_PROB:
            lam *= C.BURST_RATIO
        return lam

    def _gen_arrivals(self, lam):
        n = self.nprng.poisson(lam) if lam > 0 else 0
        reqs = []
        for _ in range(n):
            sfc_idx = self.rng.randrange(C.K_SFC)
            chain = C.SFC_TYPES[sfc_idx]
            budget = C.DELAY_BASE + len(chain) * C.DELAY_PER_VNF
            ingress = self.rng.randint(1, C.N_EDGE)
            reqs.append(Request(self.total_req, sfc_idx, chain, budget, ingress))
            self.total_req += 1
        return reqs

    # ----- 时隙级接口 -----
    def begin_slot(self, scheduler=None):
        self.slot += 1
        self.lam = self.arrival_rate(self.slot)
        if scheduler is not None:
            scheduler(self)
        self.queue = deque(self._gen_arrivals(self.lam))
        self.slot_load.clear()
        self.slot_assigned = []

    def next_request(self):
        if not self.queue:
            return None
        return self.queue.popleft()

    # ----- 实例可用性（考虑冷启动） -----
    def ready_count(self, i, f):
        """节点 i 上类型 f 已就绪（可服务）的实例数。"""
        nd = self.nodes[i]
        return max(0, nd.instances[f] - len(nd.warming[f]))

    # ----- 候选（仅已有实例且有空闲容量） -----
    def candidate_mask(self, req, l):
        f = req.chain[l]
        mu_slot = C.VNF_TYPES[f][3] * C.SLOT_SEC
        mask = [0] * C.N_NODES
        for nd in self.nodes:
            n = self.ready_count(nd.idx, f)
            if n > 0 and self.slot_load[(nd.idx, f)] < n * mu_slot:
                mask[nd.idx] = 1
        return mask

    def spare_capacity(self, i, f):
        n = self.ready_count(i, f)
        return n * C.VNF_TYPES[f][3] * C.SLOT_SEC - self.slot_load[(i, f)]

    # ----- 路由执行（不创建实例） -----
    def act(self, req, placement):
        L = len(req.chain)
        est_delay = 0.0
        prev_node = req.ingress
        for l, f in enumerate(req.chain):
            i = placement[l]
            self.slot_load[(i, f)] += 1.0
            est_delay += self.link_delay[prev_node, i]
            p0 = C.VNF_TYPES[f][4]
            n = self.ready_count(i, f)
            mu_slot = C.VNF_TYPES[f][3] * C.SLOT_SEC
            rho = min(0.9, self.slot_load[(i, f)] / max(1e-9, n * mu_slot))
            est_delay += p0 * (1.0 + 0.5 * self.nodes[i].deploy_util()) / (1.0 - rho)
            prev_node = i
        est_delay += self.link_delay[prev_node, req.ingress]
        req.placement = placement
        self.slot_assigned.append(req)
        self.accepted += 1
        ratio = est_delay / max(1e-6, req.budget)
        return C.W_ACC * C.R_ACCEPT - C.W_DEL * ratio

    def reject(self, req):
        req.placement = None
        return 0.0

    # ----- 扩缩容（目标实例数 = ceil(估计到达率 * 频率 / μ)） -----
    def scale_to_target(self, lam_est, headroom=None):
        """lam_est: 估计到达率（req/slot）。按需求速率折算实例数。

        headroom 为该次扩缩容的余量（缺省取全局 C.HEADROOM），用于功率—时延
        权衡实验中扫描扩容余量 η。
        """
        headroom = C.HEADROOM if headroom is None else headroom
        demand = max(0.0, lam_est) / C.SLOT_SEC     # req/s
        for f in range(C.K_VNF):
            mu = C.VNF_TYPES[f][3]
            if self.vnf_freq[f] > 0:
                target = int(math.ceil(demand * self.vnf_freq[f] / mu * (1.0 + headroom)))
            else:
                target = 0
            cur = sum(nd.instances[f] for nd in self.nodes)
            diff = target - cur
            if diff > 0:
                for _ in range(diff):
                    # 优先边缘节点，云节点作为溢出兜底（避免高传播延迟）
                    order = sorted(range(C.N_NODES),
                                   key=lambda j: (self.nodes[j].is_cloud,
                                                  -self.nodes[j].free_cpu()))
                    placed = False
                    for j in order:
                        if self.nodes[j].free_cpu() >= C.VNF_TYPES[f][1] and \
                           self.nodes[j].free_mem() >= C.VNF_TYPES[f][2]:
                            self.nodes[j].instances[f] += 1
                            if C.STARTUP_SLOTS > 0:
                                self.nodes[j].warming[f].append(C.STARTUP_SLOTS)
                            self.scale_ops += 1
                            placed = True
                            break
                    if not placed:
                        break
            elif diff < 0:
                for _ in range(-diff):
                    order = sorted(range(C.N_NODES),
                                   key=lambda j: self.nodes[j].instances[f], reverse=True)
                    removed = False
                    for j in order:
                        if self.nodes[j].instances[f] > 0:
                            self.nodes[j].instances[f] -= 1
                            if self.nodes[j].warming[f]:
                                self.nodes[j].warming[f].pop()
                            self.scale_ops += 1
                            removed = True
                            break
                    if not removed:
                        break

    def migrate_from_overloaded(self, pred_utils, allow_migrate=True):
        """将预测过载节点上的实例迁移到预测明显空闲且有余量的节点。
        仅在出现明确负载失衡时触发，并设置冷却期避免抖动。"""
        if not allow_migrate:
            return
        if not hasattr(self, "_last_migrate"):
            self._last_migrate = -C.SCALE_COOLDOWN
        if self.slot - self._last_migrate < C.SCALE_COOLDOWN:
            return
        for i in range(1, C.N_NODES):
            if pred_utils[i] <= C.THETA_OVER:
                continue
            nd = self.nodes[i]
            if not nd.instances:
                continue
            f = max(nd.instances.items(), key=lambda kv: kv[1])[0]
            j = self._migrate_target(i, f)
            if j is not None and pred_utils[j] < C.THETA_UNDER:
                self.nodes[j].instances[f] += 1
                nd.instances[f] = max(0, nd.instances[f] - 1)
                self.migrate_ops += 1
                self._last_migrate = self.slot
                break

    def _migrate_target(self, src, f):
        c_f = C.VNF_TYPES[f][1]
        m_f = C.VNF_TYPES[f][2]
        best, best_free = None, -1.0
        for j in range(1, C.N_NODES):
            if j == src:
                continue
            if self.nodes[j].free_cpu() >= c_f and self.nodes[j].free_mem() >= m_f and \
               self.nodes[j].free_cpu() > best_free:
                best_free = self.nodes[j].free_cpu()
                best = j
        return best

    # ----- 时隙结束 -----
    def end_slot(self):
        self._finalize_delays()
        self._record_util()
        self._record_energy()
        node_utils = [nd.deploy_util() for nd in self.nodes]
        self.history.append((self.lam / (C.BASE_ARRIVAL * C.PEAK_RATIO + 1e-9), node_utils))
        self.last_lam = self.lam
        self._tick_warmup()

    def _tick_warmup(self):
        """时隙推进：冷启动实例的剩余等待时隙数递减，减到 0 即转为可用。"""
        if C.STARTUP_SLOTS <= 0:
            return
        for nd in self.nodes:
            for f in list(nd.warming):
                left = [x - 1 for x in nd.warming[f] if x > 1]
                if left:
                    nd.warming[f] = left
                else:
                    del nd.warming[f]

    def _finalize_delays(self):
        rate = {}
        for (i, f), cnt in self.slot_load.items():
            rate[(i, f)] = cnt / C.SLOT_SEC
        dyn_util = {}
        for i, nd in enumerate(self.nodes):
            proc_load = 0.0
            for f in range(C.K_VNF):
                r = rate.get((i, f), 0.0)
                proc_load += r * (C.VNF_TYPES[f][4] / 1000.0)
            dyn_util[i] = min(1.0, (nd.used_cpu() + proc_load) / max(1e-9, nd.cpu))
        proc_delay = {}
        for (i, f), r in rate.items():
            n = self.ready_count(i, f)
            cap = n * C.VNF_TYPES[f][3]
            srv = C.VNF_TYPES[f][4] * (1.0 + 0.5 * dyn_util[i])
            u_load = min(0.85, r / max(1e-9, cap))
            proc_delay[(i, f)] = srv / (1.0 - u_load)

        for req in self.slot_assigned:
            if req.placement is None:
                continue
            d = 0.0
            prev = req.ingress
            for l, f in enumerate(req.chain):
                i = req.placement[l]
                d += self.link_delay[prev, i]
                d += proc_delay.get((i, f), 0.0)
                prev = i
            d += self.link_delay[prev, req.ingress]
            req.delay = d
            self.delays.append(d)
            if d > req.budget:
                self.sla_viol += 1

    def _record_util(self):
        utils = [nd.deploy_util() for nd in self.nodes]
        self.util_history.append(float(np.mean(utils)))

    def _record_energy(self):
        """计算当前时隙系统总功率（W）：实例空闲功率 + 按请求率计的处理功率。"""
        power = 0.0
        for i, nd in enumerate(self.nodes):
            for f, n in nd.instances.items():
                power += n * C.VNF_IDLE_POWER[f]
                r = self.slot_load.get((i, f), 0.0) / C.SLOT_SEC
                power += r * C.VNF_PROC_POWER[f]
        self.energy_history.append(power)

    # ----- 特征 -----
    def state_vec(self, req):
        cpu_u = [nd.deploy_util() for nd in self.nodes]
        mem_u = [nd.mem_util() for nd in self.nodes]
        sfc_oh = [0.0] * C.K_SFC
        sfc_oh[req.sfc_idx] = 1.0
        hour = (((self.slot + C.T_OFFSET) * C.SLOT_SEC) / 3600.0) % 24.0
        lam_norm = self.lam / (C.BASE_ARRIVAL * C.PEAK_RATIO + 1e-9)
        return np.array(cpu_u + mem_u + sfc_oh +
                        [lam_norm, math.sin(hour / 24.0 * 2 * math.pi),
                         math.cos(hour / 24.0 * 2 * math.pi)], dtype=np.float32)

    def node_features(self):
        """节点级特征矩阵（供 GCN-DQN 图卷积使用）：(N_NODES, 5)。

        特征依次为：CPU 利用率、内存利用率、归一化空闲 CPU、归一化空闲内存、
        是否为云节点（0/1）。
        """
        feats = []
        for nd in self.nodes:
            feats.append([
                nd.deploy_util(),
                nd.mem_util(),
                nd.free_cpu() / max(1e-9, nd.cpu),
                nd.free_mem() / max(1e-9, nd.mem),
                1.0 if nd.is_cloud else 0.0,
            ])
        return np.array(feats, dtype=np.float32)

    def adjacency(self):
        """基于链路延迟构造的归一化邻接矩阵（GCN 输入）：A_ij = exp(-d(i,j)/scale)。

        对非对角元素用高斯核将物理距离映射为图权值，并按行归一化。
        """
        N = C.N_NODES
        A = np.zeros((N, N), dtype=np.float32)
        for i in range(N):
            for j in range(N):
                if i != j:
                    A[i, j] = math.exp(-self.link_delay[i, j] / C.GCN_ADJ_SCALE)
        deg = A.sum(axis=1, keepdims=True) + 1e-8
        return (A / deg).astype(np.float32)

    def global_vec(self, req):
        """全局上下文特征（供 GCN-DQN 拼接）：SFC 类型 one-hot + 到达率 + 时间相位。"""
        sfc_oh = [0.0] * C.K_SFC
        sfc_oh[req.sfc_idx] = 1.0
        hour = (((self.slot + C.T_OFFSET) * C.SLOT_SEC) / 3600.0) % 24.0
        lam_norm = self.lam / (C.BASE_ARRIVAL * C.PEAK_RATIO + 1e-9)
        return np.array(sfc_oh + [lam_norm,
                                  math.sin(hour / 24.0 * 2 * math.pi),
                                  math.cos(hour / 24.0 * 2 * math.pi)],
                        dtype=np.float32)

    # ----- 结果统计 -----
    def report(self):
        if self.accepted == 0:
            return {"accept_rate": 0.0, "avg_delay": float("nan"),
                    "util": float("nan"), "sla_rate": float("nan"),
                    "avg_power": float("nan")}
        accept_rate = self.accepted / max(1, self.total_req)
        avg_delay = float(np.mean(self.delays))
        hist = self.util_history[C.T_WARMUP:]
        util = float(np.mean(hist)) if hist else 0.0
        ehist = self.energy_history[C.T_WARMUP:]
        avg_power = float(np.mean(ehist)) if ehist else 0.0
        sla_rate = self.sla_viol / max(1, self.accepted)
        return {"accept_rate": accept_rate, "avg_delay": avg_delay,
                "util": util, "sla_rate": sla_rate,
                "avg_power": avg_power,
                "scale_ops": self.scale_ops, "migrate_ops": self.migrate_ops,
                "total": self.total_req, "accepted": self.accepted}
