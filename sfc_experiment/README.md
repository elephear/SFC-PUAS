# SFC 智能编排与主动式调度 —— 实验代码

本目录包含"面向边缘计算场景的 SFC 智能编排与主动式调度机制"的完整实验代码，
支持两种后端：

- **仿真后端**（本机可直接运行）：`config.py / sim.py / nets.py / agents.py / run.py / plot.py`
- **Mininet 后端**（远程 SDN 测试床）：`topo_sfc.py`

## 目录结构

```
sfc_experiment/
├── config.py          # 全局参数（拓扑、资源、VNF、负载、PPO/LSTM 超参）
├── sim.py             # 离散时隙仿真器（节点/VNF/SFC/请求/扩缩容/时延）
├── nets.py            # PPO Actor-Critic 与 LSTM 预测器（PyTorch）
├── agents.py          # 贪心路由、PPO 编排、LSTM 预测、反应式/主动式调度
├── run.py             # 训练 + 评估 + 结果落盘
├── plot.py            # 读取 data/*.csv 生成图表
├── topo_sfc.py        # Mininet 拓扑（真实测试床）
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
- `figs/*.png`：论文图表

## 快速验证（小规模）

编辑 `config.py`：`QUICK = True`、`N_RUNS = 1`、`T_TOTAL = 720`；
完整实验设为 `QUICK = False`、`N_RUNS = 5`、`T_TOTAL = 8640`。

## Mininet 后端：远程测试床运行

在装有 Mininet/ONOS/Ryu 的远程主机（172.16.28.218）上：

```bash
# 上传代码
scp -r sfc_experiment sdn@172.16.28.218:~/

# 启动拓扑（进入 CLI）
sudo python3 ~/sfc_experiment/topo_sfc.py

# 或自动连通性 + SFC 时延测试
sudo python3 ~/sfc_experiment/topo_sfc.py --test

# 如需 ONOS/Ryu 控制器接管
sudo python3 ~/sfc_experiment/topo_sfc.py --controller 172.16.28.218
```

将 `sim.py` 的路由/调度决策映射为真实流表（Ryu 应用）即可完成
"仿真结论在真实 SDN 测试床上的验证"部分。

## 复现要点

- 每个 `Env(seed)` 使用独立的 numpy RandomState，保证同种子可复现；
- 主动式调度 = LSTM 预测到达率 → `scale_to_target()` 预扩容 + 过载节点迁移；
- 反应式调度 = 上一时隙到达率 → `scale_to_target()`（滞后 1 时隙）。
