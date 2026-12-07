#!/usr/bin/env bash
# 单 VNF 真实微基准：用 Docker + tc netem 标定"服务时间—负载率—处理时延"关系。
#
# 目的（回应"Mininet 节点一多就跑不动、时延被宿主性能放大"）：
#   本基准只跑 2 个容器 + 1 条 5 ms 单向链路，规模恒定，因此宿主 CPU 争用不会
#   通过"节点数量"放大；它输出的是单个 VNF 在不同负载率 rho 下的平均处理时延，
#   用于标定仿真器中 p0（基础处理时间）与 μ（服务速率）的取值，而不是充当
#   "大规模策略对比"的实验平台。
#
# 依赖：Linux + root + docker + iproute2(tc) + apache2-utils(ab) 或 wrk + python3
# 用法：sudo bash bench_vnf_tc.sh [并发等级...]
#       默认并发等级 1 2 4 8 16 32 64
# 输出：bench_vnf_result.csv（各并发下的吞吐、平均时延、丢包率）
set -u
CONCURRENCY=${@:-1 2 4 8 16 32 64}
DELAY_MS=5            # 单向时延（与论文一致）
N_REQ=4000            # 每档压测请求数
IMG=nginx:alpine
VNF=bench_vnf
CLI=bench_cli
OUT=bench_vnf_result.csv

cleanup() {
  docker rm -f "$VNF" "$CLI" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "== 启动 VNF 容器与压测容器 =="
cleanup
docker run -d --name "$VNF" --cap-add=NET_ADMIN "$IMG" >/dev/null
docker run -d --name "$CLI" --cap-add=NET_ADMIN --privileged \
  -v "$PWD":/work -w /work python:3.10-slim sleep infinity >/dev/null

VNF_IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$VNF")
CLI_IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$CLI")

echo "== 在两侧注入 ${DELAY_MS} ms 单向时延（tc netem）=="
docker exec "$VNF" sh -c "tc qdisc add dev eth0 root netem delay ${DELAY_MS}ms" || true
docker exec "$CLI" sh -c "tc qdisc add dev eth0 root netem delay ${DELAY_MS}ms" || true

echo "src,dst,concurrency,requests,throughput_rps,latency_mean_ms,latency_p95_ms,loss_pct,expect_rtt_ms" > "$OUT"
echo "== 基线 RTT（无负载）=="
docker exec "$CLI" ping -c 10 -q "$VNF_IP" | tee /tmp/ping_base.txt | tail -2
BASELINE=$(grep -o 'rtt[^=]*= *[0-9.]*' /tmp/ping_base.txt | grep -o '[0-9.]*$' | head -1)

for C in $CONCURRENCY; do
  echo "-- 并发 ${C} --"
  docker exec "$CLI" sh -c "\
    ab -n ${N_REQ} -c ${C} -q http://${VNF_IP}/ > /tmp/ab.txt 2>/dev/null; \
    grep -E 'Requests per second|Time per request|Failed requests' /tmp/ab.txt"
  RPS=$(docker exec "$CLI" sh -c "grep -oE 'Requests per second: +[0-9.]+' /tmp/ab.txt | grep -oE '[0-9.]+'")
  MEAN=$(docker exec "$CLI" sh -c "grep -E 'Time per request' /tmp/ab.txt | head -1 | grep -oE '[0-9.]+' | tail -1")
  P95=$(docker exec "$CLI" sh -c "grep -E '95%' /tmp/ab.txt | grep -oE '[0-9]+' | head -1 || echo 0")
  FAIL=$(docker exec "$CLI" sh -c "grep -oE 'Failed requests: +[0-9]+' /tmp/ab.txt | grep -oE '[0-9]+' || echo 0")
  LOSS=$(python3 -c "print(round(100.0*${FAIL}/${N_REQ},3))")
  # 压测期间的 RTT（含排队分量）
  docker exec "$CLI" ping -c 5 -q "$VNF_IP" >/dev/null 2>&1 || true
  echo "${CLI_IP},${VNF_IP},${C},${N_REQ},${RPS:-0},${MEAN:-0},${P95:-0},${LOSS},$((2*DELAY_MS))" >> "$OUT"
done

echo "== 结果 =="
cat "$OUT"
echo "基线 RTT(avg)=${BASELINE:-NA} ms；将 latency_mean_ms 与基线之差作为排队时延，"
echo "可用于反推服务速率 μ 与基础处理时间 p0，写入论文 5.1 节的参数标定说明。"
