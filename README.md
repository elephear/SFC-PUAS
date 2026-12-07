# 面向边缘计算场景的 SFC 智能编排与预测不确定性感知调度

面向边缘计算场景的服务功能链（SFC）智能编排与主动式调度机制的可复现实验代码。

## 立论重点

预测不确定性是主动式调度"收益与风险"的分水岭。纯主动式调度在预测失准时会产生误扩缩容与误迁移，性能劣化；本项目提出**预测不确定性感知（Uncertainty-Aware, UA）调度机制**：以预测误差的指数滑动平均实时度量预测不确定性，在"主动扩容"与"反应式保守调整"之间连续切换，兼顾收益与鲁棒。

## 方法

| 方法 | 编排（路由） | 调度 |
|---|---|---|
| Greedy | 贪心启发式 | 反应式 |
| DQN | 价值型 DRL（MLP） | 反应式 |
| GCN-DQN | 价值型 DRL（图卷积） | 反应式 |
| DRL-only | PPO | 反应式 |
| Pred-only | 贪心 | 主动式（LSTM 预测） |
| DRL+Pred | PPO | 主动式（LSTM 预测） |
| DRL+UA（本文） | PPO | 预测不确定性感知（主动—反应连续切换） |

- **PPO 编排**：VNF 放置与路由建模为 MDP，候选节点筛选压缩动作空间，行为克隆初始化 + PPO 在线微调。
- **UA 调度**：单步预测误差 EMA 度量不确定性，低不确定性纯主动、高不确定性纯反应、中间线性插值。
- **预测器**：支持 LSTM / GRU / 轻量多头注意力三种负载预测器。

## 目录结构

```
sfc_experiment/
├── config.py          # 全局参数（拓扑、VNF、负载、PPO/LSTM、UA 阈值、噪声等级）
├── sim.py             # 离散时隙仿真器
├── nets.py            # PPO Actor-Critic；LSTM/GRU/注意力预测器；DQN/GCN-DQN
├── agents.py          # 贪心、PPO 编排、预测器封装、反应式/主动式/UA 调度器
├── run.py             # 主实验（训练 + 评估 + 各实验）
├── run_predictors.py  # 预测器对比实验
├── plot.py            # 图表生成
├── topo_sfc.py        # Mininet 真实测试床拓扑
├── bench/             # 真实 Linux 网络命名空间微基准（netns/veth/tc netem）
├── data/              # 实验数据（CSV/JSON）
└── figs/              # 论文图表

sfc_ns3_poc/
├── sfc-poc.cc         # ns-3 侧：13 节点全互联拓扑，UDP 按 SFC 路径逐跳转发
├── sfc_ns3_poc.py     # Python 侧：复用 sim.Env 生成轨迹，驱动 ns-3 重放对比
├── poc_compare.csv    # 对比结果（Python 公式 vs ns-3 两种服务时延口径）
└── RESULT.md          # 可行性验证结论与决策点
```

## 主要实验结论

- **主对比**：DRL+UA 平均延迟 155.6 ms，优于 Greedy（185.7 ms）、DRL-only（164.6 ms）、Pred-only（163.9 ms）、DRL+Pred（157.4 ms）。
- **预测误差敏感性（SLA 违例率）**：噪声 σ 由 0 增至 0.4 时，DRL+Pred 由 0.4% 劣化至 12.6%，DRL+UA 稳定在 4.5%~6.4%。
- **预测器对比**：GRU MAE 0.0697 < 注意力 0.0747 < LSTM 0.0818；UA 机制对三种预测器均显著降低 SLA 违例率（预测器无关）。
- **价值型基线**：DQN 与 GCN-DQN 在相同训练预算与评估协议下，均劣于 PPO 系列方法，验证了策略梯度方法在本任务上的优势。
- **可扩展性**：拓扑规模由 12 节点增至 24 节点时，DRL+UA 的时延与 SLA 优势保持稳定。
- **决策时延**：PPO 在线推理单步决策时延在毫秒级，满足 10 s 调度周期的实时性要求。

## 复现流程

### 1. 环境准备

```bash
# Python 3.8+，依赖（CPU 版 PyTorch 即可）
python -m pip install numpy pandas matplotlib torch
```

### 2. 快速验证（小规模跑通）

编辑 [`sfc_experiment/config.py`](sfc_experiment/config.py)，确认以下开关：

```python
QUICK = True      # 小规模快速跑通
N_RUNS = 1        # 独立运行次数
T_TOTAL = 720     # 总仿真时隙数（2 小时）
```

然后运行主实验：

```bash
cd sfc_experiment
python run.py
```

### 3. 完整实验（论文数据）

编辑 [`sfc_experiment/config.py`](sfc_experiment/config.py)：

```python
QUICK = False     # 完整实验
N_RUNS = 5        # 独立运行次数
T_TOTAL = 8640    # 总仿真时隙数（24 小时）
```

重新运行主实验：

```bash
cd sfc_experiment
python run.py
```

主实验 [`run.py`](sfc_experiment/run.py) 依次完成：训练 LSTM 预测器与 PPO 编排器 → 评估 7 种方法（主对比）→ 消融实验 → 负载敏感性 → 噪声敏感性 → 预测器对比 → 扩容余量权衡，并输出：

- `data/results.csv`：主对比与消融（均值 ± 标准差）
- `data/load_sweep.csv`：负载敏感性
- `data/noise_sweep.csv`：噪声敏感性
- `data/predictors.csv`：预测器对比
- `data/convergence.csv`：训练收敛曲线
- `data/tradeoff.csv`：扩容余量功率—时延权衡
- `data/summary.json`：全部结果汇总

### 4. 补充实验

各补充实验脚本独立运行，均输出到 `data/`：

```bash
cd sfc_experiment

python run_baselines.py            # DQN 价值型基线 -> data/dqn.csv
python run_gnn_ppo.py              # GNN-PPO 拓扑泛化 -> data/gnn_ppo.csv
python run_predictors.py           # 预测器对比（LSTM/GRU/注意力）-> data/predictors.csv
python run_uncertainty.py          # 不确定性估计方法对比（EMA/集成/MC-Dropout）-> data/uncertainty.csv
python run_sensitivity.py          # UA 超参数敏感性 -> data/sensitivity_alpha.csv、sensitivity_tau.csv
python run_sampling.py             # 状态采样周期/信息滞后敏感性 -> data/sampling.csv
python run_scale.py                # 拓扑规模可扩展性（12/24 节点）-> data/scale.csv
python run_generalization.py       # 训练/测试拓扑不一致泛化 -> data/generalization.csv
python run_latency.py              # 决策时延实测 -> data/latency.csv
python run_noise_significance.py   # 含噪场景显著性检验（n=5）-> data/noise_significance.csv
python run_coldstart.py            # VNF 冷启动时延 + 配对显著性检验 -> data/coldstart.csv、powertest.csv
```

### 5. 生成图表

```bash
cd sfc_experiment
python plot.py
```

读取 `data/*.csv` 生成论文图表（PNG，300 dpi）到 `figs/`。

### 6. 真实微基准（论文 5.3.5 节数据来源）

规模实验由离散事件仿真器承担，其服务速率与基础处理时间由**真实 Linux 网络命名空间微基准**标定（Mininet 的收发包与虚拟交换全部挤在宿主 CPU 上，节点数增加后排队时延会被宿主争用放大，不适合作为规模证据）。

```bash
# 在 Ubuntu 主机上执行（2 netns + veth + tc netem 2×5 ms，自带 HTTP 压测）
sudo bash bench/netns_bench.sh          # 结果写入 bench/bench_vnf_result.csv
python run_host_independence.py         # -> data/host_independence.csv
python run_scale_cost.py                # -> data/scale_cost.csv
```

可选：`topo_sfc.py` 保留为**链路连通性/时延的快速校验**工具（`--test` 单拓扑连通性，`--pair` 2 主机 + 2×5 ms 往返时延，`--report` 输出 CSV），不用于规模实验。

```bash
sudo python3 topo_sfc.py --test
sudo python3 topo_sfc.py --pair --report data/mininet_pair.csv
```

### 7. ns-3 可行性验证

[`sfc_ns3_poc/`](sfc_ns3_poc/) 提供 ns-3 可行性验证：用现有 Python 仿真器跑同一轨迹，再由 ns-3 重放并回收逐请求时延，对比两种服务时延口径（标定公式 vs 物理 M/M/n 排队）。详细结论与决策点见 [`sfc_ns3_poc/RESULT.md`](sfc_ns3_poc/RESULT.md)。

```bash
# 需先编译 ns-3（3.40）
cd /path/to/ns-allinone-3.40/ns-3.40
./ns3 build -j2

# 生成场景并对比两种口径
cd sfc_ns3_poc
python3 sfc_ns3_poc.py --ns3-dir /path/to/ns-allinone-3.40/ns-3.40
# 输出 poc_compare.csv
```

## 复现要点

- 每个 `Env(seed)` 使用独立的 numpy RandomState，保证同种子可复现；
- 所有方法共用同一组评估种子 `eval_seeds()`（见 [`config.py`](sfc_experiment/config.py)），消融实验直接复用主实验对应配置的评估结果，从代码层面消除消融表与主表的矛盾；
- 主动式调度 = LSTM 预测到达率 → `scale_to_target()` 预扩容 + 过载节点迁移；
- 反应式调度 = 上一时隙到达率 → `scale_to_target()`（滞后 1 时隙）；
- 噪声/预测器/敏感性实验中，每个独立运行构造独立的 `NoisyPredictor`（噪声种子随 run 递增），保证跨 run 噪声独立、跨方法噪声序列对齐。
