# -*- coding: utf-8 -*-
"""Kubernetes 扩缩容闭环微基准：把"调度决策 → 实例数变化"落到真实控制面。

用途（替代 Mininet 作为"真实环境"证据）：
  1) 在 k3s/k3d 或 3 台物理机的 K8s 集群上，对 Deployment 执行 replicas 变更，
     记录"决策下达 → 期望副本就绪（Ready）"的时延（含镜像已缓存/未缓存两种情况）；
  2) 通过 Ingress/Service 对 VNF 端点压测，记录端到端时延随副本数的变化。

它只跑 1 个 Service + 1 个 Deployment（3~6 个 Pod），规模恒定，因此宿主性能
不会因"节点数量"被放大；论文中用于说明扩缩容的**执行开销**（秒级）与仿真
中"每时隙 10 s"的调度周期是否匹配。

依赖：kubectl 已配置上下文；集群内已部署被测镜像；requests/urllib 可访问端点。
用法：
  python bench_k8s_scale.py --deploy vnf-lb --image nginx:alpine \
      --replicas 1 2 4 8 --out bench_k8s_result.csv
"""
import argparse
import csv
import json
import subprocess
import time


def kubectl(*args, **kw):
    return subprocess.run(['kubectl'] + list(args), capture_output=True,
                          text=True, **kw)


def ensure_deploy(name, image, replicas=1):
    kubectl('create', 'deployment', name, '--image=%s' % image,
            '--replicas=%d' % replicas)
    kubectl('expose', 'deployment', name, '--port=80', '--type=NodePort')


def set_replicas(name, n, timeout=180):
    t0 = time.perf_counter()
    kubectl('scale', 'deployment', name, '--replicas=%d' % n)
    while time.perf_counter() - t0 < timeout:
        out = kubectl('get', 'deploy', name, '-o', 'json')
        try:
            d = json.loads(out.stdout)
            ready = d['status'].get('readyReplicas', 0)
            if ready == n:
                return time.perf_counter() - t0
        except (json.JSONDecodeError, KeyError):
            pass
        time.sleep(0.5)
    return float('nan')


def port_info(name):
    out = kubectl('get', 'svc', name, '-o', 'json')
    d = json.loads(out.stdout)
    return d['spec']['ports'][0].get('nodePort')


def probe(url, n=20):
    import urllib.request
    lat = []
    for _ in range(n):
        t0 = time.perf_counter()
        try:
            urllib.request.urlopen(url, timeout=5).read()
        except Exception:
            continue
        lat.append((time.perf_counter() - t0) * 1000.0)
    if not lat:
        return float('nan'), float('nan')
    lat.sort()
    return sum(lat) / len(lat), lat[int(0.95 * (len(lat) - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deploy', default='vnf-lb')
    ap.add_argument('--image', default='nginx:alpine')
    ap.add_argument('--replicas', nargs='+', type=int, default=[1, 2, 4, 8])
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--out', default='bench_k8s_result.csv')
    args = ap.parse_args()

    ensure_deploy(args.deploy, args.image, args.replicas[0])
    port = port_info(args.deploy)
    url = 'http://%s:%s/' % (args.host, port)

    rows = []
    for n in args.replicas:
        scale_sec = set_replicas(args.deploy, n)
        mean, p95 = probe(url)
        rows.append({'replicas': n, 'scale_ready_sec': round(scale_sec, 2),
                     'probe_mean_ms': round(mean, 2),
                     'probe_p95_ms': round(p95, 2)})
        print(rows[-1])

    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('已保存:', args.out)


if __name__ == '__main__':
    main()
