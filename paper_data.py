# -*- coding: utf-8 -*-
"""从 sfc_experiment/data 读取实验结果，供论文正文与表格使用。

所有正文中的数值均取自此处，保证"正文—表格—图"三者同源。
"""
import csv
import json
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'sfc_experiment', 'data')
BENCH = os.path.join(BASE, 'sfc_experiment', 'bench')


def _path(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        raise FileNotFoundError('缺少实验数据文件：%s（请先运行实验脚本）' % p)
    return p


def _rows(name, key=None, cast=True):
    with open(_path(name), newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if key is not None:
        out = {}
        for r in rows:
            d = {}
            for k, v in r.items():
                if k == key:
                    continue
                try:
                    d[k] = float(v) if cast else v
                except (TypeError, ValueError):
                    d[k] = v
            out[r[key]] = d
        return out
    return rows


def _rows_opt(path, name):
    """读取可选 CSV（不存在时返回空列表，避免影响主流程）。"""
    p = os.path.join(path, name)
    if not os.path.exists(p):
        return []
    with open(p, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def _num(rows):
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = v
        out.append(d)
    return out


def load():
    d = {}
    d['res'] = _rows('results.csv', key='name')
    d['noise'] = _num(_rows('noise_sweep.csv'))
    d['ua_stats'] = _num(_rows('ua_stats.csv'))
    d['trade'] = _num(_rows('tradeoff.csv'))
    d['pred'] = _num(_rows('predictors.csv'))
    d['alpha'] = _num(_rows('sensitivity_alpha.csv'))
    d['tau'] = _num(_rows('sensitivity_tau.csv'))
    d['unc'] = _rows('uncertainty.csv', key='method')
    d['scale'] = _num(_rows('scale.csv'))
    d['samp'] = _num(_rows('sampling.csv'))
    d['gen'] = _num(_rows('generalization.csv'))
    d['lat'] = _num(_rows('latency.csv'))
    d['load'] = _num(_rows('load_sweep.csv'))
    d['conv'] = _num(_rows('convergence.csv'))
    d['bench'] = _num(_rows_opt(BENCH, 'bench_vnf_result.csv'))
    d['host_ind'] = _num(_rows_opt(DATA, 'host_independence.csv'))
    d['scale_cost'] = _num(_rows_opt(DATA, 'scale_cost.csv'))
    with open(_path('summary.json'), encoding='utf-8') as f:
        d['summary'] = json.load(f)
    nsig = os.path.join(DATA, 'noise_ttest_n5.json')
    d['nsig'] = {}
    if os.path.exists(nsig):
        with open(nsig, encoding='utf-8') as f:
            d['nsig'] = json.load(f)
    return d


def z(x, n=2):
    return ('%.' + str(n) + 'f') % float(x)


def pc(x, n=2):
    return ('%.' + str(n) + 'f') % (float(x) * 100)


def p1(x):
    return '%.1f' % float(x)


def _match(a, b):
    if isinstance(b, str):
        return str(a) == b
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return str(a) == str(b)


def row_by(rows, **cond):
    for r in rows:
        if all(_match(r[k], v) for k, v in cond.items()):
            return r
    raise KeyError(cond)
