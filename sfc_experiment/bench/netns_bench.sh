#!/usr/bin/env bash
# 单 VNF 真实微基准（Linux netns + veth + tc netem，无需 Docker）
#
# 目的：标定"服务时间—并发（负载率）—处理时延"关系，用于校验仿真器式(2)的排队模型；
#      规模恒定（1 服务端 + 1 客户端 + 1 条链路），因此宿主 CPU 争用不会被"节点数量"放大。
#
# 用法：sudo bash netns_bench.sh [输出CSV]
# 依赖：iproute2(tc/ip)、python3、ping
set -u
DELAY_MS=${DELAY_MS:-5}
N_REQ=${N_REQ:-1500}
CONC_LIST=${CONC_LIST:-"1 2 4 8 16 32 64"}
OUT=${1:-bench_vnf_result.csv}
SRV_NS=vnf_srv
CLI_NS=vnf_cli
SRV_IP=10.10.0.1
CLI_IP=10.10.0.2

cleanup() {
  sudo ip netns del "$CLI_NS" >/dev/null 2>&1 || true
  sudo ip netns del "$SRV_NS" >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup

echo "== 建立 2 个 netns + veth（各方向 ${DELAY_MS} ms 单向时延）=="
sudo ip netns add "$SRV_NS"
sudo ip netns add "$CLI_NS"
sudo ip link add v-srv type veth peer name v-cli
sudo ip link set v-srv netns "$SRV_NS"
sudo ip link set v-cli netns "$CLI_NS"
sudo ip netns exec "$SRV_NS" ip link set lo up
sudo ip netns exec "$CLI_NS" ip link set lo up
sudo ip netns exec "$SRV_NS" ip addr add "$SRV_IP/24" dev v-srv
sudo ip netns exec "$CLI_NS" ip addr add "$CLI_IP/24" dev v-cli
sudo ip netns exec "$SRV_NS" ip link set v-srv up
sudo ip netns exec "$CLI_NS" ip link set v-cli up
sudo ip netns exec "$SRV_NS" tc qdisc add dev v-srv root netem delay "${DELAY_MS}ms"
sudo ip netns exec "$CLI_NS" tc qdisc add dev v-cli root netem delay "${DELAY_MS}ms"
echo "-- qdisc 配置 --"
sudo ip netns exec "$SRV_NS" tc qdisc show dev v-srv
sudo ip netns exec "$CLI_NS" tc qdisc show dev v-cli

echo "== 启动服务端（ThreadingHTTPServer，1 KB 响应）=="
sudo ip netns exec "$SRV_NS" bash -c "
  mkdir -p /tmp/vnfsrv && head -c 1024 /dev/urandom > /tmp/vnfsrv/payload.bin
  cd /tmp/vnfsrv && nohup python3 -m http.server 8080 --bind $SRV_IP >/tmp/vnfsrv.log 2>&1 &
  echo \$! > /tmp/vnfsrv.pid"
sleep 2

echo "src,dst,concurrency,throughput_rps,latency_mean_ms,latency_p95_ms,latency_p99_ms,fail_pct,rtt_baseline_ms,qdisc_backlog_pkts,qdisc_drops" > "$OUT"

BASE_RTT=$(sudo ip netns exec "$CLI_NS" ping -c 20 -q "$SRV_IP" 2>/dev/null \
  | grep -o 'rtt[^=]*= *[0-9.]*' | grep -o '[0-9.]*$' | head -1)
echo "== 空载基线 RTT(avg) = ${BASE_RTT:-NA} ms（期望 ≈ $((2*DELAY_MS)) ms + 开销）=="
sudo ip netns exec "$CLI_NS" ping -c 20 -q "$SRV_IP" 2>/dev/null | tail -2

cat > /tmp/loadgen.py <<'PY'
import socket, sys, time, threading

host, port = sys.argv[1], int(sys.argv[2])
conc, total = int(sys.argv[3]), int(sys.argv[4])
per = max(1, total // conc)
lat, lock = [], threading.Lock()
payload = b'GET /payload.bin HTTP/1.0\r\nHost: %s\r\n\r\n' % host.encode()

def worker():
    loc = []
    for _ in range(per):
        t0 = time.perf_counter()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(10)
        try:
            s.connect((host, port))
            s.sendall(payload)
            data = b''
            while True:
                b = s.recv(4096)
                if not b:
                    break
                data += b
            if b'200' not in data[:32]:
                loc.append(-1.0)
            else:
                loc.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            loc.append(-1.0)
        finally:
            s.close()
    with lock:
        lat.extend(loc)

ths = [threading.Thread(target=worker) for _ in range(conc)]
t0 = time.perf_counter()
for t in ths:
    t.start()
for t in ths:
    t.join()
dt = time.perf_counter() - t0
ok = sorted(x for x in lat if x >= 0)
fail = len(lat) - len(ok)
if ok:
    mean = sum(ok) / len(ok)
    p95 = ok[int(0.95 * (len(ok) - 1))]
    p99 = ok[int(0.99 * (len(ok) - 1))]
else:
    mean = p95 = p99 = 0.0
print("%d,%.2f,%.3f,%.3f,%.3f,%.3f" %
      (conc, len(lat) / dt, mean, p95, p99, 100.0 * fail / max(1, len(lat))))
PY

sudo cp /tmp/loadgen.py /tmp/loadgen_cli.py
for C in $CONC_LIST; do
  echo "-- 并发 $C（每线程 $((N_REQ / C)) 次请求）--"
  LINE=$(sudo ip netns exec "$CLI_NS" python3 /tmp/loadgen_cli.py "$SRV_IP" 8080 "$C" "$N_REQ")
  QSTAT=$(sudo ip netns exec "$SRV_NS" tc -s qdisc show dev v-srv | tr '\n' ' ')
  BACKLOG=$(echo "$QSTAT" | grep -o 'backlog [0-9]*p' | grep -o '[0-9]*' | head -1)
  DROPS=$(echo "$QSTAT" | grep -o 'dropped [0-9]*' | grep -o '[0-9]*' | head -1)
  echo "$CLI_IP,$SRV_IP,${LINE},${BASE_RTT:-0},${BACKLOG:-0},${DROPS:-0}" >> "$OUT"
  echo "   $LINE"
done

echo "== 结束：清理 netns =="
sudo ip netns exec "$SRV_NS" bash -c 'kill $(cat /tmp/vnfsrv.pid) 2>/dev/null' || true
echo "== 结果 =="
cat "$OUT"
echo "说明：latency_*_ms 含 2×${DELAY_MS} ms 链路时延；减去 rtt_baseline_ms 即排队+处理时延，"
echo "      可据此反推服务速率 μ 与基础处理时间 p0，并与式(2) 对照。"
