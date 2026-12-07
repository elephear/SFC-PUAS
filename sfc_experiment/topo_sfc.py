# -*- coding: utf-8 -*-
"""Mininet 边缘网络拓扑（真实 SDN 测试床后端）。

在远程实验主机（172.16.28.218，已装 Mininet/ONOS/Ryu）上运行：
    sudo python3 topo_sfc.py            # 启动拓扑并进入 CLI
    sudo python3 topo_sfc.py --test     # 自动做连通性与 SFC 路径时延测试后退出

拓扑：1 个中心云交换机 + 12 个边缘交换机；每边缘交换机下挂 2 个主机（计算节点）。
链路用 tc 设置带宽/延迟，与仿真后端 config.py 中的语义保持一致。
"""

import argparse
import csv
import os
import re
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


_RTT = re.compile(r'=\s*([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+)')


def _parse_rtt(result):
    """从 ping 输出中解析 (min, avg, max, mdev)；失败返回 None。"""
    for line in result.splitlines():
        if 'rtt' in line or 'round-trip' in line:
            m = _RTT.search(line)
            if m:
                return tuple(float(x) for x in m.groups())
    return None


def _write_csv(path, rows):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.isdir(d):
        os.makedirs(d)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['src', 'dst', 'count', 'rtt_min_ms', 'rtt_avg_ms',
                    'rtt_max_ms', 'rtt_mdev_ms', 'link_delay_oneway_ms',
                    'timestamp', 'raw'])
        w.writerows(rows)
    print('[report] 已写出 %s（%d 行）' % (path, len(rows)))


def run_test(net, count=5, report=None):
    """连通性 + SFC 多跳路径时延测试；report 非空时把结果写入 CSV。"""
    print("\n=== pingAll 连通性测试 ===")
    net.pingAll()

    print("\n=== SFC 路径时延测试（跨 3 个边缘节点，模拟 3 跳 VNF 链） ===")
    h1 = net.get("h1_1")
    targets = ["h2_1", "h5_1", "h9_1"]
    rows = []
    for t in targets:
        dst = net.get(t)
        result = h1.cmd("ping -c %d -q %s" % (count, dst.IP()))
        rtt = _parse_rtt(result)
        if rtt:
            print("  h1_1 -> %s: min=%.2f avg=%.2f max=%.2f mdev=%.2f ms"
                  % ((t,) + rtt))
            rows.append(['h1_1', t, count, '%.3f' % rtt[0], '%.3f' % rtt[1],
                         '%.3f' % rtt[2], '%.3f' % rtt[3], 5,
                         time.strftime('%Y-%m-%d %H:%M:%S'),
                         'rtt min/avg/max/mdev = %.3f/%.3f/%.3f/%.3f ms' % rtt])
        else:
            print("  h1_1 -> %s: 未解析到 rtt（目标不可达或超时）" % t)
    if report:
        _write_csv(report, rows)


def run_pair_test(count=10, report=None, delay_ms=5):
    """论文 5.3.5 节所用的最小场景：2 主机 + delay_ms 单向时延链路。

    仅建立 h1--s1--h2（链路 delay=delay_ms，双向对称），从 h1 向 h2 发
    count 次 ping，输出 RTT 统计；report 非空时写入 CSV，作为"实测"证据。
    """
    net = Mininet(link=TCLink, switch=OVSSwitch, autoSetMacs=True)
    h1 = net.addHost('h1')
    h2 = net.addHost('h2')
    s1 = net.addSwitch('s1')
    net.addLink(h1, s1, delay='%dms' % delay_ms, bw=100)
    net.addLink(s1, h2, delay='%dms' % delay_ms, bw=100)
    net.start()
    try:
        print("\n=== 2 主机 + %d ms 单向时延链路：ping %d 次 ===" % (delay_ms, count))
        print("  链路配置（tc netem）:")
        print(s1.cmd('tc qdisc show dev s1-eth1').strip())
        print(s1.cmd('tc qdisc show dev s1-eth2').strip())
        result = h1.cmd('ping -c %d -q %s' % (count, h2.IP()))
        print(result.strip())
        rtt = _parse_rtt(result)
        if rtt:
            print("  期望 RTT ≈ %.1f ms（%d ms 往返 + 协议栈开销）"
                  % (2 * delay_ms, 2 * delay_ms))
            print("  实测 RTT: min=%.2f avg=%.2f max=%.2f mdev=%.2f ms"
                  % rtt)
            if report:
                _write_csv(report, [[
                    'h1', 'h2', count, '%.3f' % rtt[0], '%.3f' % rtt[1],
                    '%.3f' % rtt[2], '%.3f' % rtt[3], delay_ms,
                    time.strftime('%Y-%m-%d %H:%M:%S'),
                    'rtt min/avg/max/mdev = %.3f/%.3f/%.3f/%.3f ms' % rtt]])
    finally:
        net.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="自动测试后退出")
    parser.add_argument("--pair", action="store_true",
                        help="运行论文 5.3.5 节的 2 主机 + 5 ms 单向时延场景")
    parser.add_argument("--count", type=int, default=10, help="ping 次数")
    parser.add_argument("--report", default=None,
                        help="把 RTT 统计写入 CSV（实测证据），如 data/mininet_rtt.csv")
    parser.add_argument("--controller", default="127.0.0.1",
                        help="远端控制器地址（ONOS/Ryu）")
    args = parser.parse_args()

    setLogLevel("info")
    if args.pair:
        run_pair_test(count=args.count, report=args.report)
        return
    topo = SFCTopo()
    ctrl = RemoteController("c0", ip=args.controller, port=6653) \
        if args.controller != "127.0.0.1" else None
    net = Mininet(topo=topo, link=TCLink, switch=OVSSwitch,
                  controller=ctrl, autoSetMacs=True)
    net.start()

    if args.test:
        run_test(net, count=args.count, report=args.report)
        net.stop()
        return

    print("\n拓扑已启动，进入 CLI。可用 hosts: h1_1..h%d_2" % N_EDGE)
    print("示例：h1_1 ping h12_2   # 跨多跳边缘的 SFC 时延")
    CLI(net)
    net.stop()


if __name__ == "__main__":
    main()
