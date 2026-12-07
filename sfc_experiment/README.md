# SFC 智能编排与主动式调度 —— 实验代码

本目录包含"面向边缘计算场景的 SFC 智能编排与主动式调度机制"的完整实验代码，
支持两种后端：

- **仿真后端**（主实验，本机可直接运行）：`config.py / sim.py / nets.py / agents.py / run.py / plot.py`
- **真实微基准**（Ubuntu + netns/veth/tc netem）：`bench/netns_bench.sh`、`run_host_independence.py`、`run_scale_cost.py`
- **补充实验**（VNF 冷启动时延 / 统计功效）：`run_coldstart.py`
- **可选**：`topo_sfc.py` 仅用于链路连通性与时延的快速校验，不承担规模实验

## 目录结构

```
sfc_experiment/
├── config.py          # 全局参数（拓扑、资源、VNF、负载、PPO/LSTM 超参）
├── sim.py             # 离散时隙仿真器（节点/VNF/SFC/请求/扩缩容/时延）
├── nets.py            # PPO Actor-Critic 与 LSTM 预测器（PyTorch）
├── agents.py          # 贪心路由、PPO 编排、LSTM 预测、反应式/主动式调度
├── run.py             # 训练 + 评估 + 结果落盘
├── run_coldstart.py   # 冷启动时延扫描（表 18）+ n=10 配对显著性检验（表 19）
├── plot.py            # 读取 data/*.csv 生成图表
├── topo_sfc.py        # Mininet 拓扑（可选：仅连通性/时延校验）
├── data/              # 实验结果（运行后生成）
└── figs/              # 论文图表（运行 plot.py 后生成）
```

## 仿真后端：本机运行

```bash
# 依赖：numpy、pandas、matplotlib、torch（CPU 版即可）
python -m pip install numpy pandas matplotlib torch

# 完整实验（训练 LSTM + PPO，评估 4 种方法 + 消融 + 负载敏感性）
python sfc_experiment/run.py

# 生成图表与表格
python sfc_experiment/plot.py
```

输出：
- `data/results.csv`：主对比与消融（均值 ± 标准差）
- `data/load_sweep.csv`：负载敏感性
- `data/convergence.csv`：训练收敛曲线
- `data/coldstart.csv`、`data/powertest.csv`：冷启动时延（表 18）与 10 次配对检验（表 19）
- `figs/*.png`：论文图表

## 快速验证（小规模）

编辑 `config.py`：`QUICK = True`、`N_RUNS = 1`、`T_TOTAL = 720`；
完整实验设为 `QUICK = False`、`N_RUNS = 5`、`T_TOTAL = 8640`。

## 真实微基准（论文 5.3.5 节的数据来源）

规模实验由离散事件仿真器承担，其服务速率与基础处理时间由**真实 Linux 网络命名空间微基准**标定，
而非 Mininet：Mininet 的收发包与虚拟交换全部挤在宿主 CPU 上，节点数增加后排队时延会被宿主争用放大，
测得的"网络时延"实质是宿主调度开销，不适合作为规模证据。

```bash
# 在 Ubuntu 主机上执行（2 netns + veth + tc netem 2×5 ms，自带 HTTP 压测）
sudo bash bench/netns_bench.sh          # 结果写入 bench/bench_vnf_result.csv
python run_host_independence.py         # -> data/host_independence.csv
python run_scale_cost.py                # -> data/scale_cost.csv
```

可选：`topo_sfc.py` 仍保留为**链路连通性/时延的快速校验**工具（`--test` 单拓扑连通性，
`--pair` 2 主机 + 2×5 ms 往返时延，`--report` 输出 CSV），但不用于规模实验，其结果不作为论文结论。

```bash
sudo python3 topo_sfc.py --test                # 连通性
sudo python3 topo_sfc.py --pair --report data/mininet_pair.csv
```

## 复现要点

- 每个 `Env(seed)` 使用独立的 numpy RandomState，保证同种子可复现；
- 主动式调度 = LSTM 预测到达率 → `scale_to_target()` 预扩容 + 过载节点迁移；
- 反应式调度 = 上一时隙到达率 → `scale_to_target()`（滞后 1 时隙）。
