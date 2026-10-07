# -*- coding: utf-8 -*-
"""Mininet 边缘网络拓扑（真实 SDN 测试床后端）。

在远程实验主机（172.16.28.218，已装 Mininet/ONOS/Ryu）上运行：
    sudo python3 topo_sfc.py            # 启动拓扑并进入 CLI
    sudo python3 topo_sfc.py --test     # 自动做连通性与 SFC 路径时延测试后退出

拓扑：1 个中心云交换机 + 12 个边缘交换机；每边缘交换机下挂 2 个主机（计算节点）。
链路用 tc 设置带宽/延迟，与仿真后端 config.py 中的语义保持一致。
"""

import argparse
import time

from mininet.cli import CLI
from mininet.link import TCLink
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.topo import Topo

N_EDGE = 12
CLOUD_BW = 200        # Mbps
EDGE_BW = 100         # Mbps
HOST_BW = 1000        # Mbps
EDGE_DELAY = "5ms"    # 边缘-边缘
CLOUD_DELAY = "40ms"  # 边缘-云


class SFCTopo(Topo):
    def build(self):
        cloud = self.addSwitch("c1")
        edges, hosts = [], []
        for i in range(1, N_EDGE + 1):
            e = self.addSwitch("e%d" % i)
            edges.append(e)
            # 边缘交换机互联（环 + 相邻互联）
            if i > 1:
                self.addLink(e, edges[i - 2], bw=EDGE_BW, delay=EDGE_DELAY)
            # 边缘-中心云
            self.addLink(e, cloud, bw=CLOUD_BW, delay=CLOUD_DELAY)
            # 每个边缘节点 2 个计算主机
            for j in (1, 2):
                h = self.addHost("h%d_%d" % (i, j))
                self.addLink(h, e, bw=HOST_BW, delay="1ms")
                hosts.append(h)
        # 闭合环
        self.addLink(edges[0], edges[-1], bw=EDGE_BW, delay=EDGE_DELAY)


def run_test(net):
    """连通性 + SFC 多跳路径时延测试。"""
    print("\n=== pingAll 连通性测试 ===")
    net.pingAll()

    print("\n=== SFC 路径时延测试（跨 3 个边缘节点，模拟 3 跳 VNF 链） ===")
    h1 = net.get("h1_1")
    targets = ["h2_1", "h5_1", "h9_1"]
    for t in targets:
        dst = net.get(t)
        result = h1.cmd("ping -c 5 -q %s" % dst.IP())
        # 提取 rtt 行
        for line in result.splitlines():
            if "rtt" in line or "round-trip" in line:
                print("  h1_1 -> %s: %s" % (t, line.strip()))
                break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="自动测试后退出")
    parser.add_argument("--controller", default="127.0.0.1",
                        help="远端控制器地址（ONOS/Ryu）")
    args = parser.parse_args()

    setLogLevel("info")
    topo = SFCTopo()
    ctrl = RemoteController("c0", ip=args.controller, port=6653) \
        if args.controller != "127.0.0.1" else None
    net = Mininet(topo=topo, link=TCLink, switch=OVSSwitch,
                  controller=ctrl, autoSetMacs=True)
    net.start()

    if args.test:
        run_test(net)
        net.stop()
        return

    print("\n拓扑已启动，进入 CLI。可用 hosts: h1_1..h%d_2" % N_EDGE)
    print("示例：h1_1 ping h12_2   # 跨多跳边缘的 SFC 时延")
    CLI(net)
    net.stop()


if __name__ == "__main__":
    main()
