/* -*- Mode:C++; c-file-style:"gnu"; indent-tabs-mode:nil; -*- */
/*
 * ns-3 可行性验证程序：SFC 请求沿点到点链路逐跳转发，VNF 服务时延支持两种口径：
 *   mode 0：沿用论文标定公式 p0*(1+0.5*u)/(1-rho)（与 Python 仿真器同口径）
 *   mode 1：物理自洽的 M/M/n 排队（每实例服务率 mu，指数服务时间）
 * 输入为文本场景文件（由 sfc_ns3_poc.py 生成），输出逐请求端到端时延。
 */
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/applications-module.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace ns3;

static const uint32_t PORT = 9000;
static const uint32_t HSIZE = 40;

struct Req
{
    uint32_t slot;
    uint32_t rid;
    double arr;
    uint8_t clen;
    uint32_t ingress;
    double budget;
    uint8_t nodes[6];
    uint8_t types[6];
};

struct Hdr
{
    uint32_t rid;
    uint32_t slot;
    uint32_t ingress;
    uint8_t hop;
    uint8_t clen;
    uint8_t done;
    uint8_t pad;
    double sendTime;
    uint8_t nodes[6];
    uint8_t types[6];
};

static int g_mode = 0;
static bool g_verbose = false;
static int g_N = 0;
static int g_slots = 0;
static double g_slotLen = 10.0;
static double g_p0[8];
static double g_mu[8];

static std::vector<Req> g_reqs;
static std::vector<std::vector<double>> g_link;
static std::vector<std::vector<double>> g_util;                        // [slot][node]
static std::vector<std::vector<std::vector<int>>> g_inst;             // [slot][node][type]
static std::vector<std::vector<std::vector<uint32_t>>> g_cnt;         // mode 0
static std::vector<std::vector<std::vector<double>>> g_rate;          // [slot][node][type]
static std::vector<std::vector<std::vector<std::vector<double>>>> g_srv; // mode 1 free times
static std::vector<Ptr<ExponentialRandomVariable>> g_exp;
static std::vector<Ptr<Socket>> g_sock;
static std::vector<Ipv4Address> g_ip;
static std::vector<double> g_delay;

static inline void
Put32 (uint8_t *b, uint32_t v)
{
    v = htonl (v);
    std::memcpy (b, &v, 4);
}
static inline uint32_t
Get32 (const uint8_t *b)
{
    uint32_t v;
    std::memcpy (&v, b, 4);
    return ntohl (v);
}

static Ptr<Packet>
Encode (const Hdr &h)
{
    uint8_t b[HSIZE];
    std::memset (b, 0, HSIZE);
    Put32 (b + 0, h.rid);
    Put32 (b + 4, h.slot);
    Put32 (b + 8, h.ingress);
    b[12] = h.hop;
    b[13] = h.clen;
    b[14] = h.done;
    b[15] = h.pad;
    uint64_t bits;
    std::memcpy (&bits, &h.sendTime, 8);
    bits = __builtin_bswap64 (bits);
    std::memcpy (b + 16, &bits, 8);
    std::memcpy (b + 24, h.nodes, 6);
    std::memcpy (b + 30, h.types, 6);
    return Create<Packet> (b, HSIZE);
}

static void
Decode (Ptr<Packet> p, Hdr &h)
{
    uint8_t b[HSIZE];
    p->CopyData (b, HSIZE);
    h.rid = Get32 (b + 0);
    h.slot = Get32 (b + 4);
    h.ingress = Get32 (b + 8);
    h.hop = b[12];
    h.clen = b[13];
    h.done = b[14];
    h.pad = b[15];
    uint64_t bits;
    std::memcpy (&bits, b + 16, 8);
    bits = __builtin_bswap64 (bits);
    std::memcpy (&h.sendTime, &bits, 8);
    std::memcpy (h.nodes, b + 24, 6);
    std::memcpy (h.types, b + 30, 6);
}

static double
ServiceDelay (uint32_t slot, uint32_t node, int type)
{
    int n = 0;
    if (slot < g_inst.size () && node < g_inst[slot].size () && type >= 0 && type < 8)
    {
        n = g_inst[slot][node][type];
    }
    if (n <= 0)
    {
        return 1.0; // 无可用实例，视为极长排队（正常场景不应发生）
    }
    if (g_mode == 0)
    {
        double cap = n * g_mu[type];
        double rate = g_rate[slot][node][type];
        double u_load = std::min (0.85, rate / std::max (1e-9, cap));
        double srv = g_p0[type] * (1.0 + 0.5 * g_util[slot][node]);
        return srv / (1.0 - u_load) / 1000.0;
    }
    // mode 1: M/M/n，每实例指数服务，均值 1/mu
    auto &freeT = g_srv[slot][node][type];
    if (freeT.empty ())
    {
        return 1.0;
    }
    uint32_t k = 0;
    for (uint32_t x = 1; x < freeT.size (); ++x)
    {
        if (freeT[x] < freeT[k])
        {
            k = x;
        }
    }
    double now = Simulator::Now ().GetSeconds ();
    double start = std::max (now, freeT[k]);
    g_exp[type]->SetAttribute ("Mean", DoubleValue (1.0 / g_mu[type]));
    double finish = start + g_exp[type]->GetValue ();
    freeT[k] = finish;
    return finish - now;
}

static void HandlePacket (uint32_t node, Ptr<Packet> p);

static void
Continue (uint32_t node, Ptr<Packet> p, Hdr h)
{
    h.hop += 1;
    uint32_t dst;
    if (h.hop < h.clen)
    {
        dst = h.nodes[h.hop];
    }
    else
    {
        dst = h.ingress;
        h.done = 1;
    }
    Ptr<Packet> np = Encode (h);
    if (dst == node)
    {
        Simulator::Schedule (Seconds (0), &HandlePacket, dst, np);
    }
    else
    {
        g_sock[node]->SendTo (np, 0, InetSocketAddress (g_ip[dst], PORT));
    }
}

static void
HandlePacket (uint32_t node, Ptr<Packet> p)
{
    Hdr h;
    Decode (p, h);
    if (h.done)
    {
        g_delay[h.rid] = Simulator::Now ().GetSeconds () - h.sendTime;
        return;
    }
    double sd = ServiceDelay (h.slot, node, h.types[h.hop]);
    if (g_verbose && h.rid < 12)
    {
        int t = h.types[h.hop];
        int n = (h.slot < (uint32_t)g_inst.size ()) ? g_inst[h.slot][node][t] : 0;
        std::cerr << "HOP rid=" << h.rid << " slot=" << h.slot << " node=" << node
                  << " type=" << t << " n=" << n << " rate=" << g_rate[h.slot][node][t]
                  << " util=" << g_util[h.slot][node] << " sd=" << 1000.0 * sd
                  << "ms now=" << Simulator::Now ().GetSeconds () << "\n";
    }
    Simulator::Schedule (Seconds (sd), &Continue, node, p, h);
}

static void
StartRequest (uint32_t rid)
{
    const Req &r = g_reqs[rid];
    Hdr h;
    std::memset (&h, 0, sizeof (h));
    h.rid = r.rid;
    h.slot = r.slot;
    h.ingress = r.ingress;
    h.clen = r.clen;
    h.hop = 0;
    h.done = (r.clen == 0) ? 1 : 0;
    h.sendTime = Simulator::Now ().GetSeconds ();
    std::memcpy (h.nodes, r.nodes, 6);
    std::memcpy (h.types, r.types, 6);
    Ptr<Packet> p = Encode (h);
    uint32_t dst = (r.clen == 0) ? r.ingress : r.nodes[0];
    if (dst == r.ingress)
    {
        Simulator::Schedule (Seconds (0), &HandlePacket, dst, p);
    }
    else
    {
        g_sock[r.ingress]->SendTo (p, 0, InetSocketAddress (g_ip[dst], PORT));
    }
}

static void
OnReceive (uint32_t node, Ptr<Socket> sk)
{
    Address from;
    while (Ptr<Packet> p = sk->RecvFrom (from))
    {
        HandlePacket (node, p);
    }
}

int
main (int argc, char *argv[])
{
    std::string scen;
    CommandLine cmd (__FILE__);
    cmd.AddValue ("scenario", "scenario file", scen);
    cmd.AddValue ("mode", "0=calibrated formula, 1=physical M/M/n", g_mode);
    cmd.AddValue ("verbose", "print first hops", g_verbose);
    cmd.Parse (argc, argv);

    std::ifstream f (scen.c_str ());
    if (!f)
    {
        std::cerr << "cannot open " << scen << std::endl;
        return 1;
    }
    std::string key;
    bool alloc = false;
    while (f >> key)
    {
        if (key == "NSLOTS")
        {
            f >> g_slots;
        }
        else if (key == "NNODES")
        {
            f >> g_N;
            g_link.assign (g_N, std::vector<double> (g_N, 1.0));
            g_util.assign (g_slots + 1, std::vector<double> (g_N, 0.0));
            g_inst.assign (g_slots + 1,
                           std::vector<std::vector<int>> (g_N, std::vector<int> (8, 0)));
            g_cnt.assign (g_slots + 1,
                          std::vector<std::vector<uint32_t>> (g_N,
                                                              std::vector<uint32_t> (8, 0)));
            g_rate.assign (g_slots + 1,
                           std::vector<std::vector<double>> (g_N,
                                                             std::vector<double> (8, 0.0)));
            g_srv.assign (g_slots + 1,
                          std::vector<std::vector<std::vector<double>>> (
                              g_N, std::vector<std::vector<double>> (8)));
            alloc = true;
        }
        else if (key == "SLOTLEN")
        {
            f >> g_slotLen;
        }
        else if (key == "P")
        {
            int t;
            double p0, mu;
            f >> t >> p0 >> mu;
            g_p0[t] = p0;
            g_mu[t] = mu;
        }
        else if (key == "L")
        {
            int i, j;
            double d;
            f >> i >> j >> d;
            g_link[i][j] = g_link[j][i] = d;
        }
        else if (key == "U")
        {
            int s, i;
            double u;
            f >> s >> i >> u;
            g_util[s][i] = u;
        }
        else if (key == "I")
        {
            int s, i, t, c;
            f >> s >> i >> t >> c;
            g_inst[s][i][t] = c;
        }
        else if (key == "R")
        {
            int s, i, t;
            double r;
            f >> s >> i >> t >> r;
            g_rate[s][i][t] = r;
        }
        else if (key == "Q")
        {
            Req r;
            int x;
            f >> r.slot >> r.rid >> r.arr >> x >> r.ingress >> r.budget;
            r.clen = (uint8_t)x;
            for (int k = 0; k < 6; ++k)
            {
                int v;
                f >> v;
                r.nodes[k] = (uint8_t)v;
            }
            for (int k = 0; k < 6; ++k)
            {
                int v;
                f >> v;
                r.types[k] = (uint8_t)v;
            }
            g_reqs.push_back (r);
        }
    }
    if (!alloc)
    {
        std::cerr << "bad scenario header" << std::endl;
        return 1;
    }
    for (int s = 1; s <= g_slots; ++s)
    {
        for (int i = 0; i < g_N; ++i)
        {
            for (int t = 0; t < 8; ++t)
            {
                g_srv[s][i][t].assign (g_inst[s][i][t], 0.0);
            }
        }
    }

    // 拓扑：全互联点到点链路，链路时延取场景值
    NodeContainer nodes;
    nodes.Create (g_N);
    InternetStackHelper internet;
    internet.Install (nodes);
    for (int i = 0; i < g_N; ++i)
    {
        for (int j = i + 1; j < g_N; ++j)
        {
            PointToPointHelper p2p;
            p2p.SetDeviceAttribute ("DataRate", StringValue ("1Gbps"));
            char dly[32];
            snprintf (dly, sizeof (dly), "%.6fms", g_link[i][j]);
            p2p.SetChannelAttribute ("Delay", StringValue (dly));
            NodeContainer pair (nodes.Get (i), nodes.Get (j));
            NetDeviceContainer devs = p2p.Install (pair);
            Ipv4AddressHelper ipv4;
            char base[32];
            snprintf (base, sizeof (base), "10.%d.%d.0", i + 1, j + 1);
            ipv4.SetBase (base, "255.255.255.252");
            Ipv4InterfaceContainer ifc = ipv4.Assign (devs);
            if (i == 0 && j == 1)
            {
                g_ip.assign (g_N, Ipv4Address ("0.0.0.0"));
                g_ip[0] = ifc.GetAddress (0);
            }
            if (i == 0 && j >= 1)
            {
                g_ip[j] = ifc.GetAddress (1);
            }
        }
    }
    Ipv4GlobalRoutingHelper::PopulateRoutingTables ();

    for (int t = 0; t < 8; ++t)
    {
        Ptr<ExponentialRandomVariable> ev = CreateObject<ExponentialRandomVariable> ();
        ev->SetAttribute ("Mean", DoubleValue (1.0));
        g_exp.push_back (ev);
    }
    g_sock.assign (g_N, nullptr);
    for (int i = 0; i < g_N; ++i)
    {
        Ptr<Socket> sk = Socket::CreateSocket (nodes.Get (i), UdpSocketFactory::GetTypeId ());
        sk->Bind (InetSocketAddress (Ipv4Address::GetAny (), PORT));
        sk->SetRecvCallback (MakeBoundCallback (&OnReceive, (uint32_t)i));
        g_sock[i] = sk;
    }

    g_delay.assign (g_reqs.size (), -1.0);
    for (size_t i = 0; i < g_reqs.size (); ++i)
    {
        Simulator::Schedule (Seconds (g_reqs[i].arr), &StartRequest, g_reqs[i].rid);
    }
    Simulator::Stop (Seconds (g_slots * g_slotLen + 1.0));
    Simulator::Run ();
    Simulator::Destroy ();

    double sum = 0.0;
    uint32_t n = 0, viol = 0, miss = 0;
    for (size_t i = 0; i < g_delay.size (); ++i)
    {
        if (g_delay[i] < 0)
        {
            ++miss;
            continue;
        }
        std::cout << "D " << i << " " << g_delay[i] << "\n";
        sum += g_delay[i];
        ++n;
        if (g_delay[i] * 1000.0 > g_reqs[i].budget)
        {
            ++viol;
        }
    }
    double avg = n ? sum / n : -1.0;
    double sla = n ? double (viol) / n : -1.0;
    std::cout << "SUMMARY " << n << " " << avg << " " << sla << " " << miss << std::endl;
    return 0;
}
