# -*- coding: utf-8 -*-
"""近 300 期组合搭配规律审计（临时脚本，可复现）。

只读 data/kl8_history_unordered.txt；不改方法库。
输出：
  work/audit/_combo300.json          全部原始数字
  work/audit/_combo300_tables.md     报告用表格（由主 agent 引用）
  report/chart_combo300_*.png        图表
"""
import sys
sys.dont_write_bytecode = True

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "kl8_history_unordered.txt"
OUT_JSON = ROOT / "work" / "audit" / "_combo300.json"
OUT_MD = ROOT / "work" / "audit" / "_combo300_tables.md"
REPORT = ROOT / "report"

RNG = np.random.default_rng(20261221)
W = 300          # 窗口期数
B_POOL = 20000   # 单期零分布池
B_REP = 400      # 300 期重复抽样次数（共现/交集极值）
S_MC = 1000      # 分布检验的蒙特卡洛校准次数


# ---------------------------------------------------------------- 数据
def load(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        d = dict(p.split(":", 1) for p in line.split(","))
        nums = np.array(sorted(int(x) for x in d["numbers"].split("-")), dtype=np.int16)
        rows.append((int(d["period"]), d["date"], nums))
    rows.sort(key=lambda r: r[0])
    return rows


ROWS = load(DATA)
PERIODS = np.array([r[0] for r in ROWS])
DATES = [r[1] for r in ROWS]
DRAWS = np.stack([r[2] for r in ROWS])
N = len(DRAWS)
assert N > W + 60
WIN = DRAWS[-W:]
PREV = DRAWS[-W - 1: -1]
MASK = np.zeros((N, 80), dtype=np.int8)
for i, d in enumerate(DRAWS):
    MASK[i, d - 1] = 1


# ---------------------------------------------------------------- 零分布池
def rand_draws(n):
    out = np.empty((n, 20), dtype=np.int16)
    step = 20000
    for i in range(0, n, step):
        m = min(step, n - i)
        r = RNG.random((m, 80))
        idx = np.argpartition(r, 20, axis=1)[:, :20]
        out[i:i + m] = np.sort(idx, axis=1) + 1
    return out


def feats(M):
    """单期组合特征（M 已升序，(n,20)）。"""
    n = M.shape[0]
    d = {}
    d["sum"] = M.sum(1).astype(np.int32)
    d["odd"] = (M & 1).sum(1).astype(np.int8)
    d["big"] = (M > 40).sum(1).astype(np.int8)
    d["zones"] = np.stack([((M > lo) & (M <= hi)).sum(1) for lo, hi in
                           ((0, 20), (20, 40), (40, 60), (60, 80))], 1).astype(np.int8)
    d["tails"] = np.stack([(M % 10 == t).sum(1) for t in range(10)], 1).astype(np.int8)
    d["consec"] = (np.diff(M, axis=1) == 1).sum(1).astype(np.int8)
    d["span"] = (M[:, -1] - M[:, 0]).astype(np.int8)
    d["min"] = M[:, 0].astype(np.int8)
    d["max"] = M[:, -1].astype(np.int8)
    primes = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
                       53, 59, 61, 67, 71, 73, 79], dtype=np.int16)
    d["prime"] = np.isin(M, primes).sum(1).astype(np.int8)
    d["mod3"] = np.stack([(M % 3 == r).sum(1) for r in range(3)], 1).astype(np.int8)
    d["tailpairs"] = (d["tails"] * (d["tails"] - 1) // 2).sum(1).astype(np.int8)
    d["taildistinct"] = (d["tails"] > 0).sum(1).astype(np.int8)
    eq = (np.diff(M, axis=1) == 1)
    best = np.zeros(n, dtype=np.int8)
    cur = np.zeros(n, dtype=np.int8)
    for j in range(eq.shape[1]):
        cur = (cur + 1) * eq[:, j]
        best = np.maximum(best, cur)
    d["maxrun"] = best + 1
    iu = np.triu_indices(20, 1)
    diffs = M[:, iu[0]].astype(np.int16) - M[:, iu[1]].astype(np.int16)
    ac = np.empty(n, dtype=np.int8)
    for i in range(n):
        ac[i] = len(np.unique(diffs[i])) - 19
    d["ac"] = ac
    return d


POOL = feats(rand_draws(B_POOL))
POOL_MASK = np.zeros((B_POOL, 80), dtype=np.int8)
for i, d in enumerate(rand_draws(B_POOL)):
    POOL_MASK[i, d - 1] = 1


def probs_from_pool(key, col=None):
    v = POOL[key]
    if v.ndim == 2:
        v = v[:, col]
    c = np.bincount(v.astype(np.int64))
    return c / c.sum()


# ---------------------------------------------------------------- 卡方 + MC 校准
def make_bin(probs, nbins):
    probs = np.asarray(probs, dtype=float)
    probs = probs / probs.sum()
    cdf = np.cumsum(probs)
    qs = np.linspace(0, 1, nbins + 1)[1:-1]
    edges = np.searchsorted(cdf, qs)
    support = np.arange(len(probs))
    idx = np.searchsorted(edges, support, side="right")
    exp = np.array([probs[idx == b].sum() for b in range(nbins)]) * W
    return idx, exp


def chi2_stat(vals, idx, exp):
    cnt = np.bincount(vals.astype(np.int64), minlength=len(idx))
    obs = np.bincount(idx, weights=cnt, minlength=len(exp))
    ok = exp > 1e-12
    if not ok.all() and obs[~ok].sum() > 0:
        return float("inf")
    obs, e = obs[ok], exp[ok]
    return float(((obs - e) ** 2 / e).sum())


def dist_test(vals, probs, nbins, pool_key=None, pool_col=None, pmf=None):
    idx, exp = make_bin(probs, nbins)
    obs = chi2_stat(vals, idx, exp)
    df = int((exp > 1e-12).sum()) - 1
    null = []
    if pmf is not None:
        supp = np.arange(len(pmf))
        p = np.asarray(pmf, float)
        p = p / p.sum()
        for _ in range(S_MC):
            null.append(chi2_stat(RNG.choice(supp, W, p=p), idx, exp))
    else:
        v = POOL[pool_key] if pool_col is None else POOL[pool_key][:, pool_col]
        for _ in range(S_MC):
            null.append(chi2_stat(v[RNG.integers(0, len(v), W)], idx, exp))
    p = (1 + sum(x >= obs - 1e-12 for x in null)) / (S_MC + 1)
    return obs, df, float(p)


def dist_test_multi(cols_vals, cols_probs, nbins, pool_key):
    maps = [make_bin(p, nbins) for p in cols_probs]
    obs = sum(chi2_stat(cols_vals[:, j], maps[j][0], maps[j][1]) for j in range(len(maps)))
    pv = POOL[pool_key]
    null = []
    for _ in range(S_MC):
        samp = pv[RNG.integers(0, B_POOL, W)]
        null.append(sum(chi2_stat(samp[:, j], maps[j][0], maps[j][1]) for j in range(len(maps))))
    p = (1 + sum(x >= obs - 1e-12 for x in null)) / (S_MC + 1)
    df = sum(int((m[1] > 1e-12).sum()) - 1 for m in maps)
    return float(obs), int(df), float(p)


F = feats(WIN)
RES = {"window": {"n": W, "period_from": int(PERIODS[-W]), "period_to": int(PERIODS[-1]),
                  "date_from": DATES[-W], "date_to": DATES[-1]},
       "method": {"B_POOL": B_POOL, "B_REP": B_REP, "S_MC": S_MC}}

# --- 1) 单变量形态：观测均值 vs 零分布
univ = {}
for key, label in [("sum", "和值"), ("odd", "奇数个数"), ("big", "大数(41-80)个数"),
                   ("span", "跨度 max-min"), ("consec", "相邻连号对数"),
                   ("ac", "AC 值"), ("prime", "质数个数"), ("tailpairs", "同尾对数"),
                   ("taildistinct", "不同尾数个数"), ("maxrun", "最长连号长度"),
                   ("min", "最小号"), ("max", "最大号")]:
    obs = F[key].astype(float)
    null = POOL[key].astype(float)
    z = (obs.mean() - null.mean()) / (null.std(ddof=1) / math.sqrt(W))
    univ[key] = {"label": label, "obs_mean": float(obs.mean()), "obs_sd": float(obs.std(ddof=1)),
                 "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
                 "z": float(z), "p_mean": float(2 * stats.norm.sf(abs(z)))}
RES["univ"] = univ

# --- 2) 分布检验（卡方统计 + 蒙特卡洛校准 p）
C = math.comb(80, 20)
dp = np.zeros((21, 1411))
dp[0, 0] = 1.0
for v in range(1, 81):
    for k in range(20, 0, -1):
        dp[k, v:] += dp[k - 1, :1411 - v]
sum_p = dp[20] / dp[20].sum()

dist = {}
for key, probs, nb, kw in [
        ("sum", sum_p, 8, {"pmf": sum_p}),
        ("odd", stats.hypergeom(80, 40, 20).pmf(np.arange(21)), 6, {"pmf": stats.hypergeom(80, 40, 20).pmf(np.arange(21))}),
        ("big", stats.hypergeom(80, 40, 20).pmf(np.arange(21)), 6, {"pmf": stats.hypergeom(80, 40, 20).pmf(np.arange(21))}),
        ("prime", stats.hypergeom(80, 22, 20).pmf(np.arange(23)), 6, {"pmf": stats.hypergeom(80, 22, 20).pmf(np.arange(23))}),
        ("consec", probs_from_pool("consec"), 6, {"pool_key": "consec"}),
        ("ac", probs_from_pool("ac"), 8, {"pool_key": "ac"}),
        ("span", probs_from_pool("span"), 8, {"pool_key": "span"}),
        ("tailpairs", probs_from_pool("tailpairs"), 7, {"pool_key": "tailpairs"}),
        ("taildistinct", probs_from_pool("taildistinct"), 6, {"pool_key": "taildistinct"}),
        ("maxrun", probs_from_pool("maxrun"), 5, {"pool_key": "maxrun"})]:
    obs, df, p = dist_test(F[key], probs, nb, **kw)
    dist[key] = {"chi2": obs, "df": df, "p": p}

zc = F["zones"]
z_obs, z_df, z_p = dist_test_multi(zc, [probs_from_pool("zones", j) for j in range(4)], 5, "zones")
RES["zones"] = {"mean": zc.mean(0).tolist(), "chi2": z_obs, "df": z_df, "p": z_p}

tp_obs, tp_df, tp_p = dist_test_multi(F["tails"], [probs_from_pool("tails", j) for j in range(10)], 4, "tails")
RES["tails"] = {"mean": F["tails"].mean(0).tolist(), "chi2": tp_obs, "df": tp_df, "p": tp_p}

mp_obs, mp_df, mp_p = dist_test_multi(F["mod3"], [probs_from_pool("mod3", j) for j in range(3)], 5, "mod3")
RES["mod3"] = {"mean": F["mod3"].mean(0).tolist(), "chi2": mp_obs, "df": mp_df, "p": mp_p}
RES["dist"] = dist

# --- 3) 奇偶×大小 联合形态（MC 校准）
oc = np.zeros((21, 21))
for o, b in zip(F["odd"], F["big"]):
    oc[o, b] += 1
null_ob = np.zeros((21, 21))
for o, b in zip(POOL["odd"], POOL["big"]):
    null_ob[o, b] += 1
exp_ob = null_ob / null_ob.sum() * W
cells = [(i, j) for i in range(21) for j in range(21) if exp_ob[i, j] >= 5]
obs_ob = float(sum((oc[i, j] - exp_ob[i, j]) ** 2 / exp_ob[i, j] for i, j in cells))
null_ob_stat = []
for _ in range(S_MC):
    k = RNG.integers(0, B_POOL, W)
    cnt = np.bincount(POOL["odd"][k].astype(np.int64) * 21 + POOL["big"][k], minlength=441)
    mat = cnt.reshape(21, 21)
    null_ob_stat.append(sum((mat[i, j] - exp_ob[i, j]) ** 2 / exp_ob[i, j] for i, j in cells))
RES["odd_big"] = {"chi2": obs_ob, "df": len(cells) - 1,
                  "p": float((1 + sum(x >= obs_ob for x in null_ob_stat)) / (S_MC + 1)),
                  "cells": len(cells)}
top_ob = sorted([(int(oc[i, j]), float(exp_ob[i, j]), i, j) for i in range(21) for j in range(21)],
                reverse=True)[:12]
RES["odd_big"]["top"] = [{"obs": a, "exp": round(b, 1), "odd": i, "big": j}
                         for a, b, i, j in top_ob]

zmap, znull = {}, {}
for row in F["zones"]:
    zmap[tuple(int(x) for x in row)] = zmap.get(tuple(int(x) for x in row), 0) + 1
for row in POOL["zones"]:
    znull[tuple(int(x) for x in row)] = znull.get(tuple(int(x) for x in row), 0) + 1
ztot = sum(znull.values())
top_z = sorted(zmap.items(), key=lambda kv: -kv[1])[:10]
RES["zone_top"] = [{"zones": list(k), "obs": v, "exp": round(znull.get(k, 0) / ztot * W, 1),
                    "null_prob": round(znull.get(k, 0) / ztot, 4)} for k, v in top_z]
RES["zone_unique"] = {"obs_unique": len(zmap),
                      "null_mean_unique": float(np.mean(
                          [len(set(map(tuple, POOL["zones"][RNG.integers(0, B_POOL, W)])))
                           for _ in range(200)]))}

# --- 4) 号码间关系（相对上一期）
def band_count(cur, prev, mode):
    out = []
    for c, p in zip(cur, prev):
        cs, ps = set(int(x) for x in c), set(int(x) for x in p)
        if mode == "neighbor":
            cand = {x for y in ps for x in (y - 1, y + 1) if 1 <= x <= 80} - ps
        elif mode == "tail":
            cand = {x for x in range(1, 81) if (x % 10) in {y % 10 for y in ps}} - ps
        else:
            zs = {(y - 1) // 10 for y in ps}
            cand = {x for x in range(1, 81) if (x - 1) // 10 in zs} - ps
        out.append(len(cs & cand))
    return np.array(out)


rel = {}
for mode, label in [("neighbor", "邻号(±1,不含重号)"), ("tail", "同尾(不含重号)"),
                    ("zone8", "同区(8区,不含重号)")]:
    obs = band_count(WIN, PREV, mode)
    cand_sizes = []
    for p in PREV:
        ps = set(int(x) for x in p)
        if mode == "neighbor":
            cand = {x for y in ps for x in (y - 1, y + 1) if 1 <= x <= 80} - ps
        elif mode == "tail":
            cand = {x for x in range(1, 81) if (x % 10) in {y % 10 for y in ps}} - ps
        else:
            zs = {(y - 1) // 10 for y in ps}
            cand = {x for x in range(1, 81) if (x - 1) // 10 in zs} - ps
        cand_sizes.append(len(cand))
    ps_ = np.array(cand_sizes) / 80.0
    exp_mean = float((20 * ps_).mean())
    var = float((20 * ps_ * (1 - ps_) * 60 / 79).mean())
    se = math.sqrt(var / W)
    z = (obs.mean() - exp_mean) / se
    rel[mode] = {"label": label, "obs_mean": float(obs.mean()), "obs_sd": float(obs.std(ddof=1)),
                 "exp_mean": exp_mean, "se": se, "z": float(z),
                 "p": float(2 * stats.norm.sf(abs(z))),
                 "lift": float(obs.mean() / exp_mean)}
rep = (WIN[:, :, None] == PREV[:, None, :]).any(2).sum(1)
v_rep = 20 * 0.25 * 0.75 * 60 / 79
z_rep = float((rep.mean() - 5.0) / math.sqrt(v_rep / W))
rel["repeat"] = {"label": "重号(上期号)", "obs_mean": float(rep.mean()),
                 "obs_sd": float(rep.std(ddof=1)), "exp_mean": 5.0,
                 "se": math.sqrt(v_rep / W), "z": z_rep,
                 "p": float(2 * stats.norm.sf(abs(z_rep))),
                 "lift": float(rep.mean() / 5.0)}
RES["rel"] = rel
_rep_chi2, _rep_df, _rep_p = dist_test(
    rep, stats.hypergeom(80, 20, 20).pmf(np.arange(21)), 6,
    pmf=stats.hypergeom(80, 20, 20).pmf(np.arange(21)))
dist["repeat"] = {"chi2": _rep_chi2, "df": _rep_df, "p": _rep_p}
RES["dist"] = dist

# --- 5) 共现对
X = np.zeros((W, 80), dtype=np.int8)
for i, d in enumerate(WIN):
    X[i, d - 1] = 1
Cmat = X.T.astype(np.int32) @ X.astype(np.int32)
iu = np.triu_indices(80, 1)
pc = Cmat[iu]
p_pair = 190 / math.comb(80, 2)
mu = W * p_pair
sd = math.sqrt(W * p_pair * (1 - p_pair))
z = (pc - mu) / sd
order = np.argsort(-z)
top_pairs = []
for k in order[:12]:
    i, j = iu[0][k], iu[1][k]
    top_pairs.append({"a": int(i + 1), "b": int(j + 1), "count": int(pc[k]),
                      "z": round(float(z[k]), 2), "exp": round(mu, 1)})
p_pair_all = 2 * stats.norm.sf(np.abs(z))
orderp = np.argsort(p_pair_all)
m = len(p_pair_all)
q = np.empty(m)
q[orderp] = np.minimum.accumulate((p_pair_all[orderp] * m / np.arange(1, m + 1))[::-1])[::-1]
RES["pairs"] = {"mu": mu, "sd": sd, "max_z": float(z.max()), "min_z": float(z.min()),
                "n_abs_z_gt3": int((np.abs(z) > 3).sum()),
                "n_q_lt_05": int((q < 0.05).sum()),
                "expected_abs_z_gt3": float(3160 * 2 * stats.norm.sf(3)),
                "top": top_pairs}

mc_maxz, mc_maxov = [], []
for b in range(B_REP):
    Mb = np.zeros((W, 80), dtype=np.int8)
    for i, d in enumerate(rand_draws(W)):
        Mb[i, d - 1] = 1
    cm = Mb.T.astype(np.int16) @ Mb.astype(np.int16)
    mc_maxz.append(float(((cm[iu] - mu) / sd).max()))
    ovb = Mb.astype(np.int16) @ Mb.T.astype(np.int16)
    mc_maxov.append(int(ovb[np.triu_indices(W, 1)].max()))
mc_maxz, mc_maxov = np.array(mc_maxz), np.array(mc_maxov)
RES["pairs"]["max_z_p_mc"] = float((1 + (mc_maxz >= z.max()).sum()) / (B_REP + 1))
RES["pairs"]["mc_maxz_q95"] = float(np.quantile(mc_maxz, 0.95))

ov = X.astype(np.int16) @ X.T.astype(np.int16)
ov_max = int(ov[np.triu_indices(W, 1)].max())
RES["overlap"] = {"max": ov_max, "mc_q95": float(np.quantile(mc_maxov, 0.95)),
                  "p_mc": float((1 + (mc_maxov >= ov_max).sum()) / (B_REP + 1)),
                  "mean": float(ov[np.triu_indices(W, 1)].mean())}

# --- 6) 号码频率
freq = X.sum(0)
exp_f = W * 0.25
chi2_f = float(((freq - exp_f) ** 2 / exp_f).sum())
sd_num = math.sqrt(W * 0.25 * 0.75 * 60 / 79)
znum = (freq - exp_f) / sd_num
null_chi2 = []
for _ in range(S_MC):
    cnt = POOL_MASK[RNG.integers(0, B_POOL, W)].sum(0)
    null_chi2.append(float(((cnt - exp_f) ** 2 / exp_f).sum()))
p_f = float((1 + sum(x >= chi2_f for x in null_chi2)) / (S_MC + 1))
first, second = X[:W // 2].sum(0), X[W // 2:].sum(0)
rho_split = float(stats.spearmanr(first, second).statistic)
prev300 = MASK[-2 * W:-W].sum(0)
rho_prev = float(stats.spearmanr(freq, prev300).statistic)
RES["freq"] = {"chi2": chi2_f, "p": p_f, "exp": exp_f,
               "max_z": float(znum.max()), "min_z": float(znum.min()),
               "hot": [int(x + 1) for x in np.argsort(-freq)[:10]],
               "cold": [int(x + 1) for x in np.argsort(freq)[:10]],
               "hot_counts": [int(freq[x]) for x in np.argsort(-freq)[:10]],
               "cold_counts": [int(freq[x]) for x in np.argsort(freq)[:10]],
               "rho_split": rho_split, "rho_prev300": rho_prev,
               "n_abs_z_gt2": int((np.abs(znum) > 2).sum())}

# --- 7) 跨期形态自相关
acf = {}
for key in ["sum", "odd", "span", "consec"]:
    v = F[key].astype(float)
    acf[key] = []
    for lag in range(1, 6):
        r = float(np.corrcoef(v[:-lag], v[lag:])[0, 1])
        nullr = []
        for b in range(600):
            s = RNG.choice(POOL[key], W, replace=True).astype(float)
            nullr.append(np.corrcoef(s[:-lag], s[lag:])[0, 1])
        qq = np.quantile(nullr, [0.025, 0.975])
        acf[key].append({"lag": lag, "r": round(r, 3), "lo": round(float(qq[0]), 3),
                         "hi": round(float(qq[1]), 3), "out": bool(r < qq[0] or r > qq[1])})
RES["acf"] = acf

# --- 8) 星期效应
import datetime as _dt
wd = np.array([_dt.date.fromisoformat(d).weekday() for d in DATES[-W:]])
wd_stat = {}
for key in ["sum", "odd", "span"]:
    groups = [F[key][wd == k].astype(float) for k in range(7)]
    h, p = stats.kruskal(*groups)
    wd_stat[key] = {"H": float(h), "p": float(p),
                    "means": [round(float(g.mean()), 2) for g in groups],
                    "n": [int(len(g)) for g in groups]}
RES["weekday"] = wd_stat

# --- 9) 前后 150 期稳定性
half = {}
for key in ["sum", "odd", "big", "span", "consec", "ac"]:
    a = F[key][:150].astype(float)
    b = F[key][150:].astype(float)
    obsdiff = a.mean() - b.mean()
    cnt = 0
    for _ in range(4000):
        pool_ = np.concatenate([a, b]); RNG.shuffle(pool_)
        if abs(pool_[:150].mean() - pool_[150:].mean()) >= abs(obsdiff):
            cnt += 1
    half[key] = {"a_mean": float(a.mean()), "b_mean": float(b.mean()),
                 "diff": float(obsdiff), "p_perm": (cnt + 1) / 4001}
a, b = rep[:150].astype(float), rep[150:].astype(float)
obsdiff = a.mean() - b.mean()
cnt = 0
for _ in range(4000):
    pool_ = np.concatenate([a, b]); RNG.shuffle(pool_)
    if abs(pool_[:150].mean() - pool_[150:].mean()) >= abs(obsdiff):
        cnt += 1
half["repeat"] = {"a_mean": float(a.mean()), "b_mean": float(b.mean()),
                  "diff": float(obsdiff), "p_perm": (cnt + 1) / 4001}
RES["half"] = half

# --- 10) 冷热搭配前向检验
hot_hits, cold_hits, mid_hits = [], [], []
for t in range(N - W, N):
    recent = MASK[max(0, t - 50):t].sum(0)
    order = np.argsort(-recent)
    hot = set(order[:20] + 1)
    cold = set(order[-20:] + 1)
    mid = set(order[20:60] + 1)
    draw = set(int(x) for x in DRAWS[t])
    hot_hits.append(len(draw & hot)); cold_hits.append(len(draw & cold))
    mid_hits.append(len(draw & mid))
hot_hits, cold_hits, mid_hits = map(np.array, (hot_hits, cold_hits, mid_hits))
RES["hotcold"] = {
    "hot_mean": float(hot_hits.mean()), "cold_mean": float(cold_hits.mean()),
    "mid_mean": float(mid_hits.mean()),
    "hot_z": float((hot_hits.mean() - 5) / (np.std(hot_hits, ddof=1) / math.sqrt(W))),
    "cold_z": float((cold_hits.mean() - 5) / (np.std(cold_hits, ddof=1) / math.sqrt(W))),
    "mix_10_10_mean": float(((hot_hits + cold_hits) / 2).mean()),
    "hot_sd": float(hot_hits.std(ddof=1)), "cold_sd": float(cold_hits.std(ddof=1))}

# --- 11) 滚动 30 期
roll = {}
for key, center, sdv in [("sum", 810.0, 90.0),
                         ("odd", 10.0, math.sqrt(20 * 0.25 * 60 / 79))]:
    v = F[key].astype(float)
    means = np.convolve(v, np.ones(30) / 30, mode="valid")
    zz = (means - center) / (sdv / math.sqrt(30))
    roll[key] = {"z_min": float(zz.min()), "z_max": float(zz.max()),
                 "n_abs_gt2": int((np.abs(zz) > 2).sum()), "n": int(len(zz)),
                 "exp_abs_gt2": round(len(zz) * 2 * stats.norm.sf(2), 2)}
RES["roll"] = roll

# --- 12) 汇总 p 值 + BH
pv = []
for k, v in RES["univ"].items():
    pv.append((f"均值:{v['label']}", v["p_mean"]))
for k, v in RES["dist"].items():
    pv.append((f"分布:{k}", v["p"]))
pv.append(("分布:四区合并", RES["zones"]["p"]))
pv.append(("分布:尾数合并", RES["tails"]["p"]))
pv.append(("分布:mod3合并", RES["mod3"]["p"]))
pv.append(("联合:奇偶×大小", RES["odd_big"]["p"]))
for k, v in RES["rel"].items():
    pv.append((f"关系:{v['label']}", v["p"]))
pv.append(("共现:max_z", RES["pairs"]["max_z_p_mc"]))
pv.append(("交集:max", RES["overlap"]["p_mc"]))
pv.append(("频率:chi2", p_f))
for k, v in RES["weekday"].items():
    pv.append((f"星期:{k}", v["p"]))
for k, v in RES["half"].items():
    pv.append((f"前后半:{k}", v["p_perm"]))
for k in ("hot_z", "cold_z"):
    pv.append((f"冷热:{k}", float(2 * stats.norm.sf(abs(RES["hotcold"][k])))))
labels = [x[0] for x in pv]
ps = np.array([x[1] for x in pv])
o = np.argsort(ps)
mm = len(ps)
qq = np.empty(mm)
qq[o] = np.minimum.accumulate((ps[o] * mm / np.arange(1, mm + 1))[::-1])[::-1]
RES["fdr"] = {"n": int(mm), "n_p05": int((ps < 0.05).sum()), "n_q05": int((qq < 0.05).sum()),
              "min_p": float(ps.min()), "min_q": float(qq.min()),
              "table": [{"test": labels[i], "p": float(ps[i]), "q": float(qq[i])}
                        for i in o[:15]]}

# ---------------------------------------------------------------- 输出
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(RES, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def fmt(x, n=2):
    return f"{x:.{n}f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


L = []
L.append(f"窗口：{RES['window']['period_from']}–{RES['window']['period_to']}"
         f"（{RES['window']['date_from']} ~ {RES['window']['date_to']}），共 {W} 期。")
L.append(f"零分布：{B_POOL} 期蒙特卡洛池；分布检验用 {S_MC} 次重抽样校准 p；共现/交集极值用 {B_REP} 次 300 期模拟。\n")
L.append("### 表 A 单期形态：观测 vs 随机零分布\n")
rows = []
for k, v in RES["univ"].items():
    rows.append([v["label"], f"{fmt(v['obs_mean'])} ± {fmt(v['obs_sd'])}",
                 f"{fmt(v['null_mean'])} ± {fmt(v['null_sd'])}", fmt(v["z"]), fmt(v["p_mean"], 3),
                 "噪声内" if v["p_mean"] >= 0.05 else "原始 p<0.05"])
L.append(table(["特征", "观测均值±sd", "随机均值±sd", "z", "p", "判定"], rows) + "\n")

L.append("### 表 B 分布拟合（卡方 + 蒙特卡洛校准）\n")
rows = []
for k, v in RES["dist"].items():
    rows.append([k, fmt(v["chi2"], 1), v["df"], fmt(v["p"], 3)])
L.append(table(["特征", "χ²", "df", "p(MC)"], rows) + "\n")

L.append("### 表 C 奇偶×大小 联合形态（Top 12）\n")
rows = [[f"{x['odd']}奇/{20 - x['odd']}偶 · {x['big']}大/{20 - x['big']}小", x["obs"], x["exp"],
         fmt(x["obs"] / x["exp"], 2)] for x in RES["odd_big"]["top"]]
L.append(table(["搭配", "观测期数", "随机期望", "obs/exp"], rows) + "\n")
L.append(f"联合卡方 χ²={fmt(RES['odd_big']['chi2'], 1)}, df={RES['odd_big']['df']}, "
         f"p(MC)={fmt(RES['odd_big']['p'], 3)}\n")

L.append("### 表 D 四区形态 Top 10（1-20 / 21-40 / 41-60 / 61-80）\n")
rows = [["-".join(str(x) for x in z["zones"]), z["obs"], z["exp"], z["null_prob"]] for z in RES["zone_top"]]
L.append(table(["区分布", "观测期数", "随机期望", "随机概率"], rows) + "\n")
L.append(f"四区计数（四列合并）χ²={fmt(RES['zones']['chi2'], 1)}, df={RES['zones']['df']}, "
         f"p(MC)={fmt(RES['zones']['p'], 3)}；300 期出现的不同区形态 {RES['zone_unique']['obs_unique']} 种"
         f"（随机 {fmt(RES['zone_unique']['null_mean_unique'], 1)} 种）。\n")

L.append("### 表 E 与上期的关系\n")
rows = []
for k, v in RES["rel"].items():
    rows.append([v["label"], fmt(v["obs_mean"]), fmt(v["exp_mean"]), fmt(v["lift"], 4),
                 fmt(v["z"]), fmt(v["p"], 3)])
L.append(table(["关系", "观测均值", "独立期望", "lift", "z", "p"], rows) + "\n")

L.append("### 表 F 共现对（3160 对）\n")
rows = [[f"{p['a']}-{p['b']}", p["count"], p["exp"], p["z"]] for p in RES["pairs"]["top"]]
L.append(table(["号码对", "同出期数", "期望", "z"], rows) + "\n")
L.append(f"max z={fmt(RES['pairs']['max_z'])}，300 期模拟 p={fmt(RES['pairs']['max_z_p_mc'], 3)}，"
         f"零分布 95% 分位={fmt(RES['pairs']['mc_maxz_q95'])}；|z|>3 的配对 "
         f"{RES['pairs']['n_abs_z_gt3']} 个（随机期望 {fmt(RES['pairs']['expected_abs_z_gt3'], 1)}），"
         f"FDR q<0.05 的配对 {RES['pairs']['n_q_lt_05']} 个。")
L.append(f"任意两期最大交集 = {RES['overlap']['max']} 个（300 期随机基线 95% 分位 "
         f"{fmt(RES['overlap']['mc_q95'], 1)}，p={fmt(RES['overlap']['p_mc'], 3)}；平均交集 "
         f"{fmt(RES['overlap']['mean'])}）。\n")

L.append("### 表 G 号码频率（300 期）\n")
L.append(f"χ²={fmt(RES['freq']['chi2'], 1)}, df=79, p(MC)={fmt(RES['freq']['p'], 3)}；"
         f"单号 z∈[{fmt(RES['freq']['min_z'])}, {fmt(RES['freq']['max_z'])}]，"
         f"|z|>2 的号 {RES['freq']['n_abs_z_gt2']}/80；前后 150 期频率 Spearman ρ="
         f"{fmt(RES['freq']['rho_split'], 3)}；近 300 vs 前 300 ρ={fmt(RES['freq']['rho_prev300'], 3)}。")
L.append("热号(前10)：" + "、".join(f"{a}({b})" for a, b in zip(RES["freq"]["hot"], RES["freq"]["hot_counts"])))
L.append("冷号(前10)：" + "、".join(f"{a}({b})" for a, b in zip(RES["freq"]["cold"], RES["freq"]["cold_counts"])) + "\n")

L.append("### 表 H 跨期形态自相关（lag 1–5，95% 随机带）\n")
rows = []
for k, arr in RES["acf"].items():
    for x in arr:
        rows.append([k, x["lag"], x["r"], f"[{x['lo']}, {x['hi']}]", "越界" if x["out"] else "带内"])
L.append(table(["特征", "lag", "r", "95%带", "判定"], rows) + "\n")

L.append("### 表 I 前后 150 期稳定性（置换检验）\n")
rows = [[k, fmt(v["a_mean"]), fmt(v["b_mean"]), fmt(v["diff"], 3), fmt(v["p_perm"], 3)]
        for k, v in RES["half"].items()]
L.append(table(["特征", "前150", "后150", "差", "p"], rows) + "\n")

L.append("### 表 J 冷热搭配前向检验（每期只用之前 50 期）\n")
L.append(f"热号20命中 {fmt(RES['hotcold']['hot_mean'])}（z={fmt(RES['hotcold']['hot_z'])}）、"
         f"冷号20命中 {fmt(RES['hotcold']['cold_mean'])}（z={fmt(RES['hotcold']['cold_z'])}）、"
         f"中段40命中 {fmt(RES['hotcold']['mid_mean'])}；10热+10冷 平均 "
         f"{fmt(RES['hotcold']['mix_10_10_mean'])}（随机期望 5.00）。\n")

L.append("### 表 K 滚动 30 期\n")
for k, v in RES["roll"].items():
    L.append(f"{k}: z∈[{fmt(v['z_min'])}, {fmt(v['z_max'])}]，|z|>2 的窗口 {v['n_abs_gt2']}/{v['n']}"
             f"（独立窗口期望 {v['exp_abs_gt2']}）。")
L.append("")
L.append("### 表 L 多重比较汇总\n")
L.append(f"共 {RES['fdr']['n']} 个检验，原始 p<0.05 的 {RES['fdr']['n_p05']} 个，"
         f"BH-FDR q<0.05 的 {RES['fdr']['n_q05']} 个；最小 p={fmt(RES['fdr']['min_p'], 4)}，"
         f"最小 q={fmt(RES['fdr']['min_q'], 3)}。\n")
rows = [[x["test"], fmt(x["p"], 3), fmt(x["q"], 3)] for x in RES["fdr"]["table"]]
L.append(table(["检验（最小 p 的 15 个）", "p", "q"], rows) + "\n")

OUT_MD.parent.mkdir(parents=True, exist_ok=True)
OUT_MD.write_text("\n".join(L), encoding="utf-8")

# ---------------------------------------------------------------- 图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
ax = axes[0, 0]
ax.hist(F["sum"], bins=30, density=True, color="#4C78A8", alpha=.75, label="近300期")
ax.plot(np.arange(len(sum_p)), sum_p, color="#E45756", lw=1.2, label="理论精确分布")
ax.set_title("和值分布 vs 理论"); ax.set_xlabel("20 号和值"); ax.legend(fontsize=9)
ax = axes[0, 1]
h = stats.hypergeom(80, 40, 20)
ks = np.arange(21)
ax.bar(ks - .18, np.bincount(F["odd"], minlength=21)[:21] / W, .36, color="#4C78A8", label="观测")
ax.bar(ks + .18, h.pmf(ks), .36, color="#E45756", label="超几何")
ax.set_title("奇数个数分布"); ax.legend(fontsize=9)
ax = axes[1, 0]
hr = stats.hypergeom(80, 20, 20)
ax.bar(ks - .18, np.bincount(rep, minlength=21)[:21] / W, .36, color="#4C78A8", label="观测")
ax.bar(ks + .18, hr.pmf(ks), .36, color="#E45756", label="超几何")
ax.set_title("与上期重号个数"); ax.legend(fontsize=9)
ax = axes[1, 1]
cp = probs_from_pool("consec")
ax.bar(np.arange(len(cp)) - .18, np.bincount(F["consec"], minlength=len(cp))[:len(cp)] / W, .36,
       color="#4C78A8", label="观测")
ax.bar(np.arange(len(cp)) + .18, cp, .36, color="#E45756", label="随机")
ax.set_title("相邻连号对数"); ax.set_xlabel("对"); ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(REPORT / "chart_combo300_shape.png", dpi=130)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
ax = axes[0]
ax.bar(np.arange(1, 81), freq, color="#4C78A8")
ax.axhline(exp_f, color="k", lw=1)
ax.axhline(exp_f + 2 * sd_num, color="#E45756", ls="--", lw=1)
ax.axhline(exp_f - 2 * sd_num, color="#E45756", ls="--", lw=1)
ax.set_title("300 期各号开出次数（虚线 ±2sd）"); ax.set_xlabel("号码")
ax.set_ylim(max(30, freq.min() - 10), freq.max() + 10)
ax = axes[1]
ax.scatter(first, second, s=16, color="#4C78A8")
lo, hi = min(first.min(), second.min()) - 3, max(first.max(), second.max()) + 3
ax.plot([lo, hi], [lo, hi], color="k", lw=.8, ls=":")
ax.set_xlabel("前 150 期次数"); ax.set_ylabel("后 150 期次数")
ax.set_title(f"频率前后半稳定性 ρ={rho_split:.2f}")
fig.tight_layout()
fig.savefig(REPORT / "chart_combo300_freq.png", dpi=130)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ax = axes[0]
means = np.convolve(F["sum"].astype(float), np.ones(30) / 30, mode="valid")
ax.plot((means - 810) / (90 / math.sqrt(30)), color="#4C78A8")
ax.axhline(2, color="#E45756", ls="--"); ax.axhline(-2, color="#E45756", ls="--")
ax.set_title("滚动 30 期和值均值 z"); ax.set_xlabel("窗口")
ax = axes[1]
means = np.convolve(F["odd"].astype(float), np.ones(30) / 30, mode="valid")
sd_odd = math.sqrt(20 * 0.25 * 60 / 79)
ax.plot((means - 10) / (sd_odd / math.sqrt(30)), color="#4C78A8")
ax.axhline(2, color="#E45756", ls="--"); ax.axhline(-2, color="#E45756", ls="--")
ax.set_title("滚动 30 期奇数个数均值 z"); ax.set_xlabel("窗口")
fig.tight_layout()
fig.savefig(REPORT / "chart_combo300_roll.png", dpi=130)
plt.close(fig)

print(json.dumps({"window": RES["window"], "fdr": RES["fdr"],
                  "univ_z": {k: round(v["z"], 2) for k, v in univ.items()},
                  "dist_p": {k: round(v["p"], 4) for k, v in dist.items()},
                  "zones": {k: RES["zones"][k] for k in ("chi2", "df", "p")},
                  "tails": {k: RES["tails"][k] for k in ("chi2", "df", "p")},
                  "mod3": {k: RES["mod3"][k] for k in ("chi2", "df", "p")},
                  "odd_big": {k: RES["odd_big"][k] for k in ("chi2", "df", "p")},
                  "pairs": {k: RES["pairs"][k] for k in ("max_z", "max_z_p_mc", "n_abs_z_gt3", "n_q_lt_05")},
                  "overlap": RES["overlap"], "hotcold": RES["hotcold"],
                  "roll": RES["roll"], "rel": {k: {kk: v[kk] for kk in ("obs_mean", "lift", "z", "p")}
                                               for k, v in rel.items()}},
                 ensure_ascii=False, indent=1))
