# -*- coding: utf-8 -*-
"""SFC 智能编排与主动式调度实验 —— 全局配置。

本文件定义所有可调参数，仿真后端与 Mininet 后端共用同一套语义配置，
保证结果可复现、可对照。
"""


class C:
    # ---------- 随机与规模 ----------
    SEED = 42
    N_EDGE = 12                 # 边缘节点数
    N_NODES = N_EDGE + 1        # 节点总数（含中心云节点，索引 0）

    # ---------- 时间 ----------
    SLOT_SEC = 10.0             # 每个时隙秒数（调度周期 10s）
    T_TOTAL = 720               # 总仿真时隙数（QUICK=2 小时；FULL=8640=24 小时）
    T_OFFSET = 2520             # 起始相位偏移（时隙），QUICK 下从 7:00 起覆盖早高峰
    T_WARMUP = 60               # 预热时隙数
    T_SCHEDULE = 1              # 每几个时隙执行一次主动调度

    # ---------- 节点资源 ----------
    CLOUD_CPU = 16.0            # 中心云 CPU（核）
    CLOUD_MEM = 64.0            # 中心云内存（GB）
    EDGE_CPU_RANGE = (2.0, 6.0)
    EDGE_MEM_RANGE = (4.0, 24.0)

    # ---------- 链路延迟（ms） ----------
    LINK_DELAY_EDGE = (2.0, 10.0)    # 边缘-边缘
    LINK_DELAY_CLOUD = (30.0, 60.0)  # 边缘-中心云

    # ---------- VNF 类型 ----------
    # 字段：(名称, CPU需求/核, 内存需求/GB, 实例服务速率 req/s, 基础处理时间 ms)
    VNF_TYPES = [
        ("Firewall",  1.5, 2.0, 2.0,  4.0),
        ("NAT",       1.0, 1.5, 2.5,  3.0),
        ("LB",        1.2, 2.0, 2.2,  3.0),
        ("VideoAccel", 2.0, 4.0, 1.5,  8.0),
    ]
    K_VNF = len(VNF_TYPES)

    # ---------- SFC 类型（VNF 类型下标序列） ----------
    SFC_TYPES = [
        (0, 1, 2),              # 长度 3
        (0, 1, 3, 2),           # 长度 4
        (0, 1, 2, 3, 1),        # 长度 5
        (0, 1, 2, 1, 3, 2),     # 长度 6
    ]
    K_SFC = len(SFC_TYPES)

    # ---------- 负载 ----------
    BASE_ARRIVAL = 24.0         # 基础到达率 req/slot（2.4 req/s）
    PEAK_RATIO = 2.5            # 高峰放大倍数
    BURST_PROB = 0.02           # 每个时隙突发概率
    BURST_RATIO = 1.4           # 突发放大倍数

    # ---------- 请求延迟预算 ----------
    DELAY_BASE = 160.0          # 基础预算 ms
    DELAY_PER_VNF = 15.0        # 每个 VNF 增加预算 ms

    # ---------- 扩容余量 ----------
    HEADROOM = 0.4              # 实例扩容余量（超额供给比例）

    # ---------- 奖励 ----------
    W_ACC = 1.0
    W_DEL = 0.5
    W_RES = 0.3
    R_ACCEPT = 1.0
    R_DELAY_SAT = 0.2           # 满足延迟约束的小幅正奖励
    REJECT_PENALTY = 0.0

    # ---------- PPO ----------
    LR = 3e-4
    GAMMA = 0.99
    LAMBDA_GAE = 0.95
    EPS_CLIP = 0.2
    UPDATE_EVERY = 2048
    PPO_EPOCHS = 4
    HIDDEN = 128
    K_CAND = 3                  # 每 VNF 候选节点数（动作维度）
    TRAIN_STEPS = 50000         # 训练环境步数（请求步）

    # ---------- LSTM ----------
    T_HIST = 20                 # 历史窗口
    H_PRED = 5                  # 预测时域
    LSTM_HIDDEN = 64
    LSTM_EPOCHS = 60

    # ---------- 主动调度阈值 ----------
    THETA_OVER = 0.80           # 预测过载阈值
    THETA_UNDER = 0.20          # 预测低载阈值
    SCALE_COOLDOWN = 3          # 扩缩容冷却时隙数

    # ---------- 预测不确定性感知（UA）调度 ----------
    UA_ALPHA = 0.15             # 预测误差 EMA 系数
    UA_TAU_LOW = 0.08           # 低不确定性阈值（低于此值：纯主动）
    UA_TAU_HIGH = 0.25          # 高不确定性阈值（高于此值：纯反应）
    NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4]   # 误差敏感性实验的噪声等级

    # ---------- 实验控制 ----------
    N_RUNS = 3                  # 独立运行次数（完整实验用 5，快速验证用 1-3）
    QUICK = True                # True: 小规模快速跑通；False: 完整实验
