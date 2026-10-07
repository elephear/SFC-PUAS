# 面向边缘计算场景的 SFC 智能编排与预测不确定性感知调度

面向边缘计算场景的服务功能链（SFC）智能编排与主动式调度机制的可复现实验代码。

## 立论重点

预测不确定性是主动式调度"收益与风险"的分水岭。纯主动式调度在预测失准时会产生误扩缩容与误迁移，性能劣化；本项目提出**预测不确定性感知（Uncertainty-Aware, UA）调度机制**：以预测误差的指数滑动平均实时度量预测不确定性，在"主动扩容"与"反应式保守调整"之间连续切换，兼顾收益与鲁棒。

## 方法

| 方法 | 编排（路由） | 调度 |
|---|---|---|
| Greedy | 贪心启发式 | 反应式 |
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
├── nets.py            # PPO Actor-Critic；LSTM/GRU/注意力预测器
├── agents.py          # 贪心、PPO 编排、预测器封装、反应式/主动式/UA 调度器
├── run.py             # 主实验（训练 + 评估 + 各实验）
├── run_predictors.py  # 预测器对比实验
├── plot.py            # 图表生成
├── topo_sfc.py        # Mininet 真实测试床拓扑
├── data/              # 实验数据（CSV/JSON）
└── figs/              # 论文图表
```

## 运行

```bash
# 依赖
python -m pip install numpy pandas matplotlib torch

# 完整实验
python sfc_experiment/run.py

# 仅预测器对比实验
python sfc_experiment/run_predictors.py

# 生成图表
python sfc_experiment/plot.py
```

## 主要实验结果

- 主对比：DRL+UA 平均延迟 155.6 ms，优于 Greedy（185.7 ms）、DRL-only（164.6 ms）、Pred-only（163.9 ms）、DRL+Pred（157.4 ms）。
- 预测误差敏感性（SLA 违例率）：噪声 σ 由 0 增至 0.4 时，DRL+Pred 由 0.4% 劣化至 12.6%，DRL+UA 稳定在 4.5%~6.4%。
- 预测器对比：GRU MAE 0.0697 < 注意力 0.0747 < LSTM 0.0818；UA 机制对三种预测器均显著降低 SLA 违例率（预测器无关）。

## 真实测试床

实验主机（172.16.28.218，Mininet/ONOS/Ryu/Docker）上的 SDN 拓扑脚本见 [`sfc_experiment/topo_sfc.py`](sfc_experiment/topo_sfc.py)，运行：

```bash
sudo python3 topo_sfc.py --test
```

详见 [`实验方案与步骤.md`](实验方案与步骤.md)。
