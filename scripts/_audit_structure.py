# -*- coding: utf-8 -*-
"""结构族（spatial / prime_composite / serial_remainder / dispersion / clamp_number）
审计临时脚本：A 简化点取证、B 三项数据检验、C 完整版对照、D 泄露自检。

跑法：python _audit_structure.py
产物：report\\_audit_structure.json（供写报告取数）
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from kl8pred.core import features as F
from kl8pred.core import leak_check
from kl8pred.core.contract import DRAW_SIZE, NUM_BALLS, build_all
from kl8pred.core.data import load
from kl8pred.core.evaluate import backtest
import kl8pred.methods.audit_structure_full as ASU  # noqa: F401  (触发 v2 注册)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "_audit_structure.json"
P0 = DRAW_SIZE / NUM_BALLS
rng = np.arange(NUM_BALLS)


def sp(a, b) -> float:
    return float(spearmanr(np.asarray(a).ravel(), np.asarray(b).ravel()).statistic)


def show(mat, names, title):
    print(f"\n{title}")
    print(" " * 20 + "".join(f"{n[:7]:>9s}" for n in names))
    for i, n in enumerate(names):
        print(n[:20].ljust(20) + "".join(f"{mat[i, j]:9.2f}" for j in range(len(names))))


# ---------------------------------------------------------------------------
# ① 上期开出号的结构邻居在本期开出的条件概率
# ---------------------------------------------------------------------------
def cond_prob(mask, kind: str, lo: int, hi: int) -> dict:
    rates, ncand = [], []
    for t in range(lo, hi):
        prev = np.flatnonzero(mask[t - 1])
        cand = np.zeros(NUM_BALLS, dtype=bool)
        for d in prev:
            if kind.startswith("nei"):
                if d > 0:
                    cand[d - 1] = True
                if d < NUM_BALLS - 1:
                    cand[d + 1] = True
            elif kind == "tail":
                cand |= F.TAIL == F.TAIL[d]
            elif kind == "zone":
                cand |= F.ZONE_ID == F.ZONE_ID[d]
        if kind != "nei":
            cand &= ~mask[t - 1]          # 去掉上期自身，纯"新号"
        hit = int((cand & mask[t]).sum())
        n = int(cand.sum())
        if n:
            rates.append(hit / n)
            ncand.append(n)
    r = np.asarray(rates)
    m = float(r.mean())
    se = float(r.std(ddof=1) / np.sqrt(r.size))
    return {"kind": kind, "draws": int(r.size), "mean_rate": round(m, 4),
            "se": round(se, 5), "z": round((m - P0) / se, 2),
            "mean_cands": round(float(np.mean(ncand)), 1),
            "lift": round(m / P0, 4)}


# ---------------------------------------------------------------------------
# ② clamp_number 是不是 hot_cold 换皮
# ---------------------------------------------------------------------------
def clamp_skin_test(hist, m_clamp, m_hot, steps=200):
    n = hist.n
    ts = range(n - steps, n)
    sc, f10, f30, f50, om, nbe = [], [], [], [], [], []
    inv = []
    for t in ts:
        s = m_clamp.scores(hist, t)
        sc.append(s)
        f10.append(F.frequency_rate(hist, t, 10))
        f30.append(F.frequency_rate(hist, t, 30))
        f50.append(F.frequency_rate(hist, t, 50))
        o = F.omission(hist, t)
        om.append(o)
        nbe.append(F.neighbor_exposure(hist, t, 30))
        inv.append((t, s, m_hot.scores(hist, t)))
    sc = np.asarray(sc).ravel()
    res = {
        "rho_freq10": round(sp(sc, np.asarray(f10).ravel()), 3),
        "rho_freq30": round(sp(sc, np.asarray(f30).ravel()), 3),
        "rho_freq50": round(sp(sc, np.asarray(f50).ravel()), 3),
        "rho_omission": round(sp(sc, np.asarray(om).ravel()), 3),
        "rho_neighbor_exposure": round(sp(sc, np.asarray(nbe).ravel()), 3),
        "rho_hot_cold_score": round(sp(sc, np.asarray([x[2] for x in inv]).ravel()), 3),
    }
    # 线性回归 R²：clamp 分数能被 频次/遗漏 解释多少
    X = np.column_stack([np.asarray(f10).ravel(), np.asarray(f30).ravel(),
                         np.asarray(f50).ravel(), np.asarray(om).ravel(),
                         np.log1p(np.asarray(om).ravel()), np.ones(sc.size)])
    y = sc - sc.mean()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res["R2_freq_omission"] = round(float(1 - ((y - X @ beta) ** 2).sum() / (y ** 2).sum()), 3)
    # top20 重合度
    j_hot, j_f10 = [], []
    for t, s, hs in inv:
        a = set(np.argsort(-s, kind="stable")[:20].tolist())
        j_hot.append(len(a & set(np.argsort(-hs, kind="stable")[:20].tolist())) / 20)
        f = F.frequency_rate(hist, t, 10)
        j_f10.append(len(a & set(np.argsort(-f, kind="stable")[:20].tolist())) / 20)
    res["top20_overlap_hot_cold"] = round(float(np.mean(j_hot)), 3)
    res["top20_overlap_freq10"] = round(float(np.mean(j_f10)), 3)
    # 夹持特征饱和度（原始量，不是分数）
    vals, edge, mid = [], [], []
    for t in range(n - 50, n):
        c = F.clamp_scores(hist, t, span=3, k=30)
        vals.append(c)
        edge.append(c[[0, 1, 2, NUM_BALLS - 3, NUM_BALLS - 2, NUM_BALLS - 1]].mean())
        mid.append(c[10:NUM_BALLS - 10].mean())
    V = np.asarray(vals).ravel()
    res["clamp_raw_share_eq3"] = round(float((V >= 3).mean()), 4)
    res["clamp_raw_share_le1"] = round(float((V <= 1).mean()), 4)
    res["clamp_raw_edge_mean"] = round(float(np.mean(edge)), 3)
    res["clamp_raw_middle_mean"] = round(float(np.mean(mid)), 3)
    return res


# ---------------------------------------------------------------------------
# ③ 结构特征两两相关 / 抵消
# ---------------------------------------------------------------------------
def corr_structures(hist, methods, steps=200):
    n = hist.n
    names = [m.key for m in methods]
    S = {k: [] for k in names}
    atoms = {k: [] for k in ("zone", "tail", "mod3", "mod5", "prime", "neigh", "gapdist", "overdue")}
    for t in range(n - steps, n):
        for m in methods:
            S[m.key].append(m.scores(hist, t))
        k = 30
        cnt = np.asarray(hist.mask[t - k:t], dtype=np.float64).sum(axis=0)
        zc = F.zone_counts(hist, t, k)
        z_zone = (zc - k * DRAW_SIZE / F.ZONES) / np.sqrt(
            max(k * (DRAW_SIZE / F.ZONES) * (1 - DRAW_SIZE / 80) * (80 - 20) / 79, 1e-9))
        from kl8pred.methods.statistical import _group_deficit, _z, _overdue_ratio
        atoms["zone"].append(-_z(z_zone)[F.ZONE_ID])
        atoms["tail"].append(-_z(_group_deficit(cnt, F.TAIL.astype(np.int64), 10, k)))
        atoms["mod3"].append(-_z(_group_deficit(cnt, F.MOD3.astype(np.int64), 3, k)))
        atoms["mod5"].append(-_z(_group_deficit(cnt, F.MOD5.astype(np.int64), 5, k)))
        atoms["prime"].append(-_z(_group_deficit(cnt, F.IS_PRIME.astype(np.int64), 2, k)))
        atoms["neigh"].append(_z(F.neighbor_exposure(hist, t, k)))
        pos = np.arange(NUM_BALLS, dtype=np.float64)
        dist = np.full(NUM_BALLS, 80.0)
        for row in np.asarray(hist.mask[t - 5:t], dtype=np.float64):
            h = np.flatnonzero(row > 0)
            if h.size:
                dist = np.minimum(dist, np.abs(pos[:, None] - h[None, :]).min(axis=1))
        atoms["gapdist"].append(_z(dist))
        atoms["overdue"].append(_z(np.log1p(_overdue_ratio(hist, t))))

    M = np.asarray([np.asarray(S[k]).ravel() for k in names])
    C = np.corrcoef(np.argsort(np.argsort(M, axis=1), axis=1))  # 秩相关
    A = np.asarray([np.asarray(atoms[k]).ravel() for k in atoms])
    CA = np.corrcoef(np.argsort(np.argsort(A, axis=1), axis=1))
    # 抵消率：加权和的实际方差 / 各分量方差按权重平方和的期望
    def cancel(vecs, ws):
        V = np.asarray(vecs).reshape(len(ws), -1)
        tot = float(np.var(np.dot(ws, V)))
        indep = float(np.dot(np.square(ws), np.var(V, axis=1)))
        return round(1.0 - tot / indep, 3), round(tot / indep, 3)
    pc = [atoms["prime"], atoms["tail"], atoms["mod3"], atoms["gapdist"], atoms["overdue"]]
    pc_w = [0.3, 0.3, 0.2, 0.1, 0.1]
    sp_c = [atoms["zone"], atoms["tail"]]
    return {"method_names": names, "method_corr": np.round(C, 2).tolist(),
            "atom_names": list(atoms), "atom_corr": np.round(CA, 2).tolist(),
            "prime_composite_cancel": cancel(pc, pc_w),
            "spatial_cancel": cancel(sp_c, [1.0, 0.5])}


def synth_hist(kind: str, n: int = 700, beta: float = 0.8, seed: int = 7):
    """正对照：注入已知结构的合成历史（repeat=号级回避重复；zone=区级轮动）。"""
    from kl8pred.core.data import History
    r = np.random.default_rng(seed)
    mask = np.zeros((n, NUM_BALLS), dtype=np.float32)
    draws = np.zeros((n, DRAW_SIZE), dtype=np.int16)
    v = np.zeros(NUM_BALLS)
    pz = np.full(F.ZONES, 2.5)
    for t in range(n):
        if kind == "repeat":
            logw = beta * (-(v - 0.25) / 0.433)
        else:
            logw = beta * (-(pz - 2.5) / 1.37)[F.ZONE_ID]
        u = r.random(NUM_BALLS)
        g = -np.log(-np.log(np.clip(u, 1e-12, 1 - 1e-12)))
        pick = np.argsort(-(logw + g))[:DRAW_SIZE]
        mask[t, pick] = 1.0
        draws[t] = np.sort((pick + 1).astype(np.int16))
        v = mask[t].astype(np.float64)
        pz = np.array([v[F.ZONE_ID == z].sum() for z in range(F.ZONES)])
    return History(periods=np.arange(n, dtype=np.int64), dates=[f"d{i}" for i in range(n)],
                   ordinals=np.arange(n, dtype=np.int64), draws=draws,
                   ordered=np.full((n, DRAW_SIZE), -1, dtype=np.int16),
                   order_known=np.zeros(n, dtype=bool), mask=mask)


def positive_control():
    """验证 v2 不是空实现：合成数据里确实有结构时，它必须能抓到。"""
    res = {}
    for kind, key in (("repeat", "clamp_number_v2"), ("zone", "spatial_v2")):
        h = synth_hist(kind)
        m = ASU.ClampNumberV2() if key == "clamp_number_v2" else ASU.SpatialV2()
        s = backtest(m, h, steps=150, k=20).summary()
        res[kind] = {"key": key, "mean_hits": s["mean_hits"], "se": s["se"],
                     "auc": s["mean_auc"]}
        print(f"  正对照[{kind}] {key}: hits={s['mean_hits']:.3f} "
              f"auc={s['mean_auc']:.4f} (随机 5.00/0.5)")
    return res


# ---------------------------------------------------------------------------
# ④ 200 期对照 + 泄露自检
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    hist = load()
    n = hist.n
    mask = np.asarray(hist.mask, dtype=bool)
    print(f"数据 {n} 期  末期 {hist.latest_period()}")
    out = {"n": n}

    # ①
    tests = [cond_prob(mask, k, 1, n) for k in ("nei", "nei_new", "tail", "zone")]
    # 上期开出号自身（已知事实，仅作对照）
    same = []
    for t in range(n - 200, n):
        prev = mask[t - 1]
        same.append(float((prev & mask[t]).sum() / max(prev.sum(), 1)))
    tests.append({"kind": "same_as_last", "draws": 200,
                  "mean_rate": round(float(np.mean(same)), 4),
                  "se": round(float(np.std(same, ddof=1) / np.sqrt(200)), 5),
                  "z": round((float(np.mean(same)) - P0)
                             / (float(np.std(same, ddof=1) / np.sqrt(200))), 2),
                  "mean_cands": 20.0, "lift": round(float(np.mean(same)) / P0, 4)})
    out["test1"] = tests
    for r in tests:
        print(f"  ① {r['kind']:14s} P={r['mean_rate']:.4f} se={r['se']:.5f} "
              f"z={r['z']:+.2f} lift={r['lift']:.4f} (候选 {r['mean_cands']})")

    ms = {m.key: m for m in build_all(["hot_cold", "spatial", "prime_composite",
                                       "serial_remainder", "dispersion", "clamp_number"])}
    v2 = {"clamp_number_v2": ASU.ClampNumberV2(), "spatial_v2": ASU.SpatialV2()}

    # ②
    out["test2"] = clamp_skin_test(hist, ms["clamp_number"], ms["hot_cold"])
    print("  ② clamp_number 换皮检验:", json.dumps(out["test2"], ensure_ascii=False))

    # ③
    order = ["spatial", "prime_composite", "serial_remainder", "dispersion",
             "clamp_number", "hot_cold"]
    c3 = corr_structures(hist, [ms[k] for k in order])
    out["test3"] = c3
    show(np.asarray(c3["method_corr"]), c3["method_names"],
         "③ 方法分数秩相关（200 期 × 80 号）")
    show(np.asarray(c3["atom_corr"]), c3["atom_names"], "③ 原子结构特征秩相关")
    print(f"  ③ prime_composite 抵消率={c3['prime_composite_cancel'][0]} "
          f"实/独立={c3['prime_composite_cancel'][1]}；"
          f"spatial 抵消率={c3['spatial_cancel'][0]}")

    # 区计数边际 vs 多元超几何
    from scipy.stats import chisquare
    allmask = mask.astype(np.float64)
    C = np.stack([allmask[:, F.ZONE_ID == z].sum(axis=1) for z in range(8)], axis=1)
    obs = np.bincount(C.ravel().astype(int), minlength=11)[1:11]
    # 单一号码在区内的超几何边际：P(该区开出 c 个)
    from scipy.stats import hypergeom
    pr = hypergeom.pmf(np.arange(1, 11), 80, 20, 10)
    err = 1.0 - pr.sum()
    pr = pr / pr.sum()
    chi = chisquare(obs, f_exp=pr * obs.sum())
    out["zone_chi2"] = {"chi2": round(float(chi.statistic), 2),
                        "df": 9, "p": float(chi.pvalue), "n": int(obs.sum())}
    print(f"  区计数边际 vs 超几何: chi2={chi.statistic:.1f} df=9 p={chi.pvalue:.3f}")

    # ④ 对照
    rows = {}
    for k in order + ["clamp_number_v2", "spatial_v2"]:
        m = ms.get(k) or v2[k]
        r = backtest(m, hist, steps=200, k=20)
        s = r.summary()
        rows[k] = {kk: s.get(kk) for kk in ("mean_hits", "se", "lift", "std_hits",
                                            "mean_auc", "stability", "coverage",
                                            "elapsed_s", "errors")}
        if k in v2:
            rows[k]["fit"] = {kk: vv for kk, vv in getattr(m, "last_fit", {}).items()
                              if kk in ("kappa", "tau")}
    out["backtest"] = rows
    print("\n④ 200 期对照（随机期望 5.00, sd≈1.94, se≈0.14）")
    print(f"{'key':22s}{'hits':>7s}{'se':>7s}{'auc':>7s}{'stab':>7s}{'cov':>6s}{'err':>5s}")
    for k, v in rows.items():
        print(f"{k:22s}{v['mean_hits']:7.3f}{v['se']:7.3f}{v['mean_auc']:7.4f}"
              f"{v['stability']:7.3f}{v['coverage']:6d}{len(v['errors'] or []):5d}")

    # 泄露自检
    out["leak"] = {}
    for kk, m in v2.items():
        r = leak_check.check(m, hist)
        out["leak"][kk] = {"max_abs_diff": r["max_abs_diff"], "ok": r["ok"],
                           "issues": r["issues"]}
        print(f"  leak {kk}: max|Δ|={r['max_abs_diff']:.3e} ok={r['ok']} {r['issues']}")

    out["positive_control"] = positive_control()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n耗时 {time.time() - t0:.1f}s → {OUT}")


if __name__ == "__main__":
    main()
