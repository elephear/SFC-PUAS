```mermaid

%%{init: {
  "flowchart": {
    "nodePadding": 15
  }
}}%%
flowchart LR
    A["DRL编排器(PPO)<br/>VNF放置路由<br/>行为克隆初始化"]
    B["不确定性感知调度器(UA)<br/>EMA度量预测误差<br/>主动/反应切换<br/>VNF扩缩容迁移"]
    C["监控模块<br/>采集节点CPU/内存<br/>SFC端到端延迟"]
    D["预测模块<br/>双层LSTM负载预测<br/>输出H时隙到达率"]
    E["边缘计算网络<br/>1中心云+N边缘节点<br/>链路延迟d(i,j)<br/>承载VNF实例"]

    C -- 状态 sₜ --> A
    C <-->|预测值| D
    C -- 历史观测 --> E
    D -- 节点状态 --> E
    D -- "预测值 + 不确定性 Uₜ" --> B
    B -- 扩缩容/迁移 --> E
    A -- 路由决策 --> E
```
