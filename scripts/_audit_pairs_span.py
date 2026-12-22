# -*- coding: utf-8 -*-
"""同出 / 关联同出 / 跨度同出 细查（最近300期 + 全期2161期）。"""
import sys
sys.dont_write_bytecode = True
import json, itertools
import numpy as np
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
rows = []
for line in (ROOT / "data/kl8_history_unordered.txt").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    d = dict(p.split(":", 1) for p in line.split(","))
    rows.append((int(d["period"]), d["date"], np.array(sorted(int(x) for x in d["numbers"].split("-")))))
rows.sort(key=lambda r: r[0])
D = np.stack([r[2] for r in rows])
N, K = D.shape

C2 = np.array(list(itertools.combinations(range(K), 2)))          # (190,2)
C3 = np.array(list(itertools.combinations(range(K), 3)))          # (1140,3)
P2 = 190.0 / 3160.0      # 指定两号同一期同出的概率
P3 = 1140.0 / 82160.0    # 指定三号同一期同出的概率
PRIMES = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
                   47, 53, 59, 61, 67, 71, 73, 79])


def fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def pair_idx(X):
    a = X[:, C2[:, 0]]
    b = X[:, C2[:, 1]]
    return (a - 1) * 80 + (b - 1)


def triple_idx(X):
    a = X[:, C3[:, 0]]
    b = X[:, C3[:, 1]]
    c = X[:, C3[:, 2]]
    return (a - 1) * 6400 + (b - 1) * 80 + (c - 1)


def group_counts(X):
    """每期的语义搭配对数：(n, 11)。"""
    n = len(X)
    out = np.zeros((n, 11), np.int64)
    a = X[:, C2[:, 0]]
    b = X[:, C2[:, 1]]
    d = b - a
    out[:, 0] = (d == 1).sum(1)
    out[:, 1] = (d == 2).sum(1)
    out[:, 2] = ((d >= 3) & (d <= 5)).sum(1)
    out[:, 3] = ((d >= 6) & (d <= 9)).sum(1)
    out[:, 4] = (d % 10 == 0).sum(1)
    out[:, 5] = (((a - 1) // 20) == ((b - 1) // 20)).sum(1)
    out[:, 6] = ((a % 2) == (b % 2)).sum(1)
    out[:, 7] = ((a <= 40) == (b <= 40)).sum(1)
    out[:, 8] = (np.isin(a, PRIMES) & np.isin(b, PRIMES)).sum(1)
    out[:, 9] = ((a // 10) == (b // 10)).sum(1)
    out[:, 10] = ((a + b) == 81).sum(1)
    return out


GN = ["邻号 d=1", "隔号 d=2", "d=3-5", "d=6-9", "同尾 d≡0(mod10)", "同区(20段)",
      "同奇偶", "同大小", "同为质数", "同十位", "镜像和81"]


# ---------- 零分布：20000 期随机 ----------
rng = np.random.default_rng(20261222)
SIM_N = 20000
XS = np.sort(np.argsort(rng.random((SIM_N, 80)), axis=1)[:, :20] + 1, axis=1)
diff_s = (XS[:, C2[:, 1]] - XS[:, C2[:, 0]]).ravel()
draw_id = np.repeat(np.arange(SIM_N), 190)
DC = np.bincount(draw_id * 80 + diff_s, minlength=SIM_N * 80).reshape(SIM_N, 80).astype(float)
DIFF_MU, DIFF_VAR = DC.mean(0), DC.var(0, ddof=1)
GC = group_counts(XS).astype(float)
GRP_MU, GRP_VAR = GC.mean(0), GC.var(0, ddof=1)


def z_from_sim(obs, W, mu, var):
    return (obs - W * mu) / np.sqrt(W * np.maximum(var, 1e-9))


def analyze(sl, label, sim_triples, sim_stick):
    X = D[sl]
    W = len(X)
    M = np.zeros((W, 80), np.int8)
    for i, d in enumerate(X):
        M[i, d - 1] = 1

    # --- 两号同出 ---
    pc = np.bincount(pair_idx(X).ravel(), minlength=6400)
    cnt = pc[pc > 0]
    p_pair = stats.binom.sf(cnt - 1, W, P2)
    q_pair = fdr(p_pair)
    pairs = dict(n_pairs=int(len(cnt)), exp=W * P2, max_cnt=int(cnt.max()),
                 max_z=float((cnt.max() - W * P2) / np.sqrt(W * P2 * (1 - P2))),
                 n_p_lt05=int((p_pair < 0.05).sum()), n_q_lt05=int((q_pair < 0.05).sum()),
                 min_q=float(q_pair.min()), min_p=float(p_pair.min()))

    # --- 差值（跨度）同出 ---
    a = X[:, C2[:, 0]]
    b = X[:, C2[:, 1]]
    dc = np.bincount((b - a).ravel(), minlength=80).astype(float)
    z_d = z_from_sim(dc[1:], W, DIFF_MU[1:], DIFF_VAR[1:])
    p_d = 2 * stats.norm.sf(np.abs(z_d))
    q_d = fdr(p_d)
    dd = np.arange(1, 80)
    exp_d = W * 190 * (80 - dd) / 3160.0
    order = np.argsort(-np.abs(z_d))[:8]
    diff = dict(n_tests=79, n_q_lt05=int((q_d < 0.05).sum()), min_q=float(q_d.min()),
                min_p=float(p_d.min()),
                top=[dict(d=int(dd[i]), obs=int(dc[dd[i]]), exp=round(float(exp_d[i]), 1),
                          z=round(float(z_d[i]), 2), p=round(float(p_d[i]), 4),
                          q=round(float(q_d[i]), 4)) for i in order])

    # --- 语义搭配组 ---
    g = group_counts(X)
    z_g = z_from_sim(g.sum(0), W, GRP_MU, GRP_VAR)
    p_g = 2 * stats.norm.sf(np.abs(z_g))
    q_g = fdr(p_g)
    groups = [dict(name=GN[i], obs=int(g[:, i].sum()), exp=round(float(W * GRP_MU[i]), 1),
                   z=round(float(z_g[i]), 2), p=round(float(p_g[i]), 4),
                   q=round(float(q_g[i]), 4)) for i in range(len(GN))]

    # --- 三号组 ---
    tidx = triple_idx(X).ravel()
    tc = np.bincount(tidx, minlength=512000)
    top = np.argsort(-tc)[:10]
    t_obs = int(tc.max())
    p_t = stats.binom.sf(t_obs - 1, W, P3)
    p_fw = 1 - (1 - p_t) ** 82160
    triples = dict(exp=round(W * P3, 2), max_cnt=t_obs, p_single=float(p_t),
                   p_family=float(min(p_fw, 1.0)),
                   top=[dict(nums=[int(tc_i // 6400) + 1, int((tc_i % 6400) // 80) + 1,
                                  int(tc_i % 80) + 1], cnt=int(tc[tc_i])) for tc_i in top])

    # --- 跨期关联：上期 A -> 本期 B ---
    Xp, Xn = M[:-1], M[1:]
    nab = Xp.T.astype(float) @ Xn.astype(float)
    na = Xp.sum(0).astype(float)
    p_t2 = stats.binom.sf(nab - 1, na[:, None], 0.25)
    lift = nab / np.maximum(na[:, None] * 0.25, 1e-9)
    z_t = (nab - na[:, None] * 0.25) / np.sqrt(na[:, None] * 0.25 * 0.75)
    mask2 = np.broadcast_to((na >= 20)[:, None], nab.shape)
    p_flat = p_t2[mask2]
    q_t2 = fdr(p_flat)
    z_flat = z_t[mask2]
    order = np.argsort(-np.abs(z_flat))[:8]
    flat_mask = np.argwhere(mask2)
    trans = dict(n_tests=int(mask2.sum()), n_q_lt05=int((q_t2 < 0.05).sum()),
                 min_q=float(q_t2.min()), max_absz=float(np.abs(z_flat).max()),
                 top=[dict(a=int(flat_mask[i][0]) + 1, b=int(flat_mask[i][1]) + 1,
                           nab=int(nab[flat_mask[i][0], flat_mask[i][1]]),
                           na=int(na[flat_mask[i][0]]),
                           lift=round(float(lift[flat_mask[i][0], flat_mask[i][1]]), 3),
                           z=round(float(z_flat[i]), 2)) for i in order])

    # --- 同出后再同出（粘性） ---
    ti = pair_idx(X)
    tset = [set(row) for row in ti]
    common = np.array([len(tset[i] & tset[i + 1]) for i in range(W - 1)])
    stick = dict(mean_common=round(float(common.mean()), 3),
                 exp_common=round(190 * 190 / 3160.0, 3),
                 n_more_than_exp=float(common.mean() / (190 * 190 / 3160.0)),
                 max_common=int(common.max()))

    # --- 跨度（单期 max-min）与其他搭配的联合 ---
    span = X[:, -1] - X[:, 0]
    tert = np.quantile(span, [1 / 3, 2 / 3])
    grp = np.digitize(span, tert)
    feat = np.c_[g[:, 0], g[:, 4], g[:, 5], g[:, 6], (X <= 20).sum(1), (X % 2).sum(1)]
    fnames = ["邻号对", "同尾对", "同区对", "同奇偶对", "1-20区个数", "奇数个数"]
    span_joint = []
    for j, fn in enumerate(fnames):
        samples = [feat[grp == k, j] for k in range(3)]
        H, p = stats.kruskal(*samples)
        span_joint.append(dict(name=fn, means=[round(float(s.mean()), 2) for s in samples],
                               H=round(float(H), 2), p=round(float(p), 4)))
    span_joint.append(dict(name="跨度本身", means=[round(float(span[grp == k].mean()), 2) for k in range(3)],
                           H=0.0, p=1.0))

    # --- 每号最强搭档 ---
    mat = pc.reshape(80, 80)
    mat = mat + mat.T
    partners = []
    for i in range(80):
        row = mat[i].copy()
        row[i] = -1
        j = int(row.argmax())
        partners.append(dict(a=i + 1, b=j + 1, cnt=int(row[j]),
                             lift=round(float(row[j] / (W * P2)), 3)))
    partners.sort(key=lambda r: -r["cnt"])

    return dict(label=label, n=W, pairs=pairs, diff=diff, groups=groups, triples=triples,
                trans=trans, stick=stick, span_joint=span_joint, partners=partners[:20])


res = dict(window=dict(n=300, from_period=int(rows[-300][0]), to_period=int(rows[-1][0])),
           full=dict(n=N, from_period=int(rows[0][0]), to_period=int(rows[-1][0])))
res["last300"] = analyze(slice(N - 300, N), "last300", None, None)
res["full"] = analyze(slice(0, N), "full", None, None)

out = ROOT / "work/audit"
(out / "_pairs_span.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------- 表 ----------
L = []
L.append(f"# 同出/跨度搭配明细\n")
L.append(f"窗口：最近300期 {rows[-300][0]}–{rows[-1][0]}；全期 {rows[0][0]}–{rows[-1][0]}（{N} 期）。")
L.append(f"指定两号同出概率 p2=190/3160={P2:.6f}；指定三号 p3={P3:.7f}。\n")
for key in ("last300", "full"):
    r = res[key]
    L.append(f"## {r['label']}（n={r['n']}）")
    p = r["pairs"]
    L.append(f"### 两号同出\n- 3160 对中非零 {p['n_pairs']} 对；期望每对 {p['exp']:.2f} 次；最大 {p['max_cnt']} 次（z={p['max_z']:.2f}）")
    L.append(f"- 原始 p<0.05：{p['n_p_lt05']} 对；FDR q<0.05：**{p['n_q_lt05']} 对**（min q={p['min_q']:.3f}）\n")
    L.append("### 差值（跨度）同出 —— 偏离最大的 8 个跨度\n")
    L.append("| 差值 d | 观测 | 期望 | z | p | q |")
    L.append("|---|---|---|---|---|---|")
    for t in r["diff"]["top"]:
        L.append(f"| {t['d']} | {t['obs']} | {t['exp']} | {t['z']:+.2f} | {t['p']:.4f} | {t['q']:.3f} |")
    L.append(f"\n79 个差值检验：FDR q<0.05 **{r['diff']['n_q_lt05']}** 个（min q={r['diff']['min_q']:.3f}）\n")
    L.append("### 语义搭配组\n")
    L.append("| 搭配 | 观测对数 | 期望 | z | p | q |")
    L.append("|---|---|---|---|---|---|")
    for g in r["groups"]:
        L.append(f"| {g['name']} | {g['obs']} | {g['exp']} | {g['z']:+.2f} | {g['p']:.4f} | {g['q']:.3f} |")
    t = r["triples"]
    L.append(f"\n### 三号组同出\n- 期望每组 {t['exp']} 次；观测最大 {t['max_cnt']} 次（单组 p={t['p_single']:.2e}，82160 组族错误 p≈{t['p_family']:.3f}）")
    L.append("- Top: " + "; ".join("+".join(f"{x:02d}" for x in tt["nums"]) + f"×{tt['cnt']}" for tt in t["top"][:6]))
    tr = r["trans"]
    L.append(f"\n### 跨期关联同出（上期A → 本期B）\n- {tr['n_tests']} 个格子；FDR q<0.05 **{tr['n_q_lt05']}** 个（min q={tr['min_q']:.3f}）；max|z|={tr['max_absz']:.2f}")
    L.append("| A上期 | B本期 | 次数 | P(B|A) | lift | z |")
    L.append("|---|---|---|---|---|---|")
    for x in tr["top"][:6]:
        L.append(f"| {x['a']:02d} | {x['b']:02d} | {x['nab']}/{x['na']} | {x['nab']/x['na']:.3f} | {x['lift']:.3f} | {x['z']:+.2f} |")
    s = r["stick"]
    L.append(f"\n### 同出粘性\n- 相邻两期共同同出的对数：均值 {s['mean_common']}（独立期望 {s['exp_common']}，比值 {s['n_more_than_exp']:.3f}），最大 {s['max_common']}")
    L.append("\n### 跨度分组与其他搭配（三分位）\n")
    L.append("| 特征 | 小跨度 | 中跨度 | 大跨度 | K-W H | p |")
    L.append("|---|---|---|---|---|---|")
    for sj in r["span_joint"]:
        L.append(f"| {sj['name']} | {sj['means'][0]} | {sj['means'][1]} | {sj['means'][2]} | {sj['H']} | {sj['p']} |")
    L.append("")
(out / "_pairs_span_tables.md").write_text("\n".join(L), encoding="utf-8")
print("OK", res["last300"]["pairs"]["n_q_lt05"], res["full"]["pairs"]["n_q_lt05"])
print("diff q<.05:", res["last300"]["diff"]["n_q_lt05"], res["full"]["diff"]["n_q_lt05"])
print("triple max:", res["last300"]["triples"]["max_cnt"], res["full"]["triples"]["max_cnt"])
print("trans q<.05:", res["last300"]["trans"]["n_q_lt05"], res["full"]["trans"]["n_q_lt05"])
print("stick:", res["last300"]["stick"], res["full"]["stick"])
