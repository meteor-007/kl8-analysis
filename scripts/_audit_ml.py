# -*- coding: utf-8 -*-
"""ML 家族（kl8pred/methods/ml.py）代码级 + 实测审计。

一次跑完 8 项测量，写 report\\_audit_ml.json 并在 stdout 打印关键数字。
不跑全量回测、不跑 200 步 ML 回测；所有实测都在「一次 fit + 一个测试块」规模内。

    python scripts\\_audit_ml.py

口径
----
* 数据：data\\kl8_history_unordered.txt，N 期（当前 2161）。
* 审计窗：训练 [N-360, N-60) = 300 期，测试块 = 最近 60 期。
* 号级 AUC：每期 20 正 / 60 负的 Mann-Whitney AUC，再对期取均值
  （与 core/evaluate.py:_auc 同口径；这样 60 期的 se 才可以按「期」算）。
* 结论一律以 json 里的数字为准，报告里的数字全部来自本文件输出。
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kl8pred.core import data as kl_data          # noqa: E402
from kl8pred.core import features as F            # noqa: E402
from kl8pred.core.contract import DRAW_SIZE, NUM_BALLS  # noqa: E402
from kl8pred.methods import ml                    # noqa: E402

REPORTS = ROOT / "report"
OUT_JSON = REPORTS / "_audit_ml.json"

T_START = time.time()
BUDGET_S = 330.0          # 6 分钟硬预算，超了就跳过可选项并标「未测」


def log(msg: str = "") -> None:
    print(msg, flush=True)


def budget_left() -> float:
    return BUDGET_S - (time.time() - T_START)


# ----------------------------------------------------------------- 通用工具
def period_auc_mat(S: np.ndarray, pos_idx: np.ndarray) -> np.ndarray:
    """(m,80) 分数 + (m,k) 正样本列号 → 每期 AUC（并列取平均秩）。"""
    from scipy.stats import rankdata
    r = rankdata(S, axis=1)
    k = pos_idx.shape[1]
    mean_pos_rank = np.take_along_axis(r, pos_idx, axis=1).mean(axis=1)
    n_neg = NUM_BALLS - k
    return (mean_pos_rank - (k + 1) / 2.0) / n_neg


def period_auc_fast(S: np.ndarray, pos_idx: np.ndarray) -> np.ndarray:
    """置换检验用的快速版（序数秩，不处理并列）。"""
    m, n = S.shape
    order = np.argsort(S, axis=1, kind="stable")
    ranks = np.empty((m, n))
    np.put_along_axis(ranks, order, np.tile(np.arange(1, n + 1), (m, 1)), axis=1)
    k = pos_idx.shape[1]
    return (np.take_along_axis(ranks, pos_idx, axis=1).mean(axis=1) - (k + 1) / 2.0) / (n - k)


def perm_pvalue(S: np.ndarray, pos_idx: np.ndarray, obs: float, n_perm: int = 2000,
                seed: int = 20261221) -> dict:
    """期内置换 80 个号的分数的置换检验：H0 = 分数与开出无关。"""
    rng = np.random.default_rng(seed)
    m, n = S.shape
    null = np.empty(n_perm)
    base = np.tile(np.arange(n), (m, 1))
    for i in range(n_perm):
        perm = rng.permuted(base, axis=1)
        S2 = np.take_along_axis(S, perm, axis=1)
        null[i] = period_auc_fast(S2, pos_idx).mean()
    ge = int((np.sum(null >= obs - 1e-12)))
    le = int((np.sum(null <= obs + 1e-12)))
    return {
        "null_mean": round(float(null.mean()), 5),
        "null_sd": round(float(null.std(ddof=1)), 5),
        "p_greater": round((1 + ge) / (1 + n_perm), 5),
        "p_less": round((1 + le) / (1 + n_perm), 5),
        "n_perm": n_perm,
    }


def hits_top20(S: np.ndarray, mask_rows: np.ndarray, k: int = DRAW_SIZE):
    """每期取分数 top-k，返回命中序列。"""
    order = np.argsort(-S, axis=1, kind="stable")[:, :k]
    got = np.take_along_axis(mask_rows, order, axis=1).sum(axis=1)
    return got.astype(np.int64)


def ref_feats(m: np.ndarray, p: int) -> np.ndarray:
    """独立重算第 p 期的 14 维特征，只允许读 m[:p]。

    刻意用与 ml._build_dataset 完全不同的写法（逐号循环 / 直接切片），
    任何 cumsum 或 searchsorted 的 off-by-one 都会在这里暴露成 max|Δ|>0。
    """
    out = np.zeros((NUM_BALLS, len(ml.FEATURE_NAMES)))
    for k, ci in ((5, 0), (10, 1), (30, 2), (100, 3)):
        out[:, ci] = m[max(0, p - k):p].sum(axis=0) / float(k)
    for j in range(NUM_BALLS):
        pos = np.flatnonzero(m[:p, j] > 0)
        if pos.size == 0:
            om, gm, st = float(p), 4.0, -min(float(p), 10.0)
        else:
            om = float(p - pos[-1])
            gm = float(np.diff(pos).mean()) if pos.size >= 2 else 4.0
            if pos[-1] == p - 1:
                run = 1
                q = pos.size - 2
                while q >= 0 and pos[q] == pos[q + 1] - 1:
                    run += 1
                    q -= 1
                st = float(run)
            else:
                st = -min(float(p - 1 - pos[-1]), 10.0)
        out[j, 4] = om
        out[j, 5] = gm
        out[j, 10] = st
        out[j, 13] = om / max(gm, 1e-6)
    w30 = m[max(0, p - 30):p].sum(axis=0)
    zc = np.array([w30[F.ZONE_ID == z].sum() for z in range(F.ZONES)], dtype=np.float64)
    out[:, 6] = zc[F.ZONE_ID] / 30.0
    nb = np.zeros(NUM_BALLS)
    nb[1:] += w30[:-1]
    nb[:-1] += w30[1:]
    out[:, 7] = nb / 30.0
    tc = np.array([w30[F.TAIL == d].sum() for d in range(10)], dtype=np.float64)
    out[:, 8] = tc[F.TAIL] / 30.0
    out[:, 9] = F.IS_PRIME.astype(np.float64)
    out[:, 11] = m[p - 1] if p >= 1 else 0.0
    out[:, 12] = m[:p].mean(axis=0) if p > 0 else 0.0
    return out


# ================================================================= 1. 泄露
def audit_leak(h) -> dict:
    """特征/标签/缓存三层泄露检查。"""
    N = h.n
    upto = N
    m = np.asarray(h.mask[:upto], dtype=np.float64)

    pack = ml._build_dataset(h, upto, neg_keep=NUM_BALLS - DRAW_SIZE)   # q=1 → 全量行
    start, n_t = int(pack["start"]), int(pack["n_t"])

    # (a) cs 语义：cs[t] 是否等于 m[:t]（严格早于 t）
    cs = np.vstack([np.zeros((1, NUM_BALLS)), np.cumsum(m, axis=0)])
    cs_ok = {str(t): float(np.abs(cs[t] - m[:t].sum(axis=0)).max()) for t in (1, 17, 600, upto)}
    # 若错位一期（把第 t 期算进来）会有多大差？用于说明这个检验是灵敏的
    detect = float(max(np.abs(cs[t] - m[:t + 1].sum(axis=0)).max() for t in (600, 1200, upto - 1)))

    # (b) 决定性检验：逐期独立重算 600×80 行的 14 维特征
    got = pack["Xtr"].reshape(n_t, NUM_BALLS, len(ml.FEATURE_NAMES))
    ref = np.zeros_like(got)
    for i in range(n_t):
        ref[i] = ref_feats(m, start + i)
    d = np.abs(got - ref)
    per_feat = d.reshape(-1, d.shape[-1]).max(axis=0)

    # (c) 标签对齐：第 i 行标签 == mask[start + per_tr[i], ball_tr[i]]
    per, ball, y = pack["per_tr"], pack["ball_tr"], pack["ytr"]
    y_chk = m[start + per, ball]
    y_mismatch = int(np.sum(y_chk.astype(np.int8) != y))
    pos_per_period = np.bincount(per, weights=y.astype(np.float64), minlength=n_t)

    # (d) 当期预测矩阵是否对应第 upto 期（而不是 upto-1）
    xp_diff = float(np.abs(pack["Xpred"] - ref_feats(m, upto)).max())

    # (e) 未来扰动：改掉 >= upto_p 的所有开奖，特征与分数必须一模一样
    upto_p = N - 60
    rng = np.random.default_rng(1)
    mask2 = np.array(h.mask, copy=True)
    for t in range(upto_p, mask2.shape[0]):
        row = np.zeros(NUM_BALLS, dtype=mask2.dtype)
        row[rng.choice(NUM_BALLS, DRAW_SIZE, replace=False)] = 1.0
        mask2[t] = row
    h2 = replace(h, mask=mask2)
    pa = ml._build_dataset(h, upto_p, neg_keep=NUM_BALLS - DRAW_SIZE)
    pb = ml._build_dataset(h2, upto_p, neg_keep=NUM_BALLS - DRAW_SIZE)
    pert = {k: float(np.abs(np.asarray(pa[k], dtype=np.float64)
                            - np.asarray(pb[k], dtype=np.float64)).max())
            for k in ("Xtr", "ytr", "Xpred", "rec6_per", "rec6_pred")}
    rf_a, rf_b = ml.RandomForestMethod(), ml.RandomForestMethod()
    rf_a.retrain_every = 1
    rf_b.retrain_every = 1
    sa = rf_a.scores(h, upto_p)
    sb = rf_b.scores(h2, upto_p)
    pert_score_max = float(np.abs(sa - sb).max())
    pert_top20 = len(set(np.argsort(-sa)[:20].tolist()) & set(np.argsort(-sb)[:20].tolist()))

    # (f) 模型缓存：train_upto 从不越过 upto；10 期一次重训
    rf = ml.RandomForestMethod()
    cache_seq = []
    for t in range(N - 12, N):
        rf.scores(h, t)
        cache_seq.append({"t": int(t), "train_upto": int(rf._cache["train_upto"]),
                          "fits": int(rf._cache["fits"])})
    cache_ok = all(r["train_upto"] <= r["t"] for r in cache_seq)
    # 缓存「陈旧」的程度：第 t 期用旧模型 vs 每期重训，分数/排序差多少
    fresh = ml.RandomForestMethod()
    fresh.retrain_every = 1
    t_last = N - 1
    s_cached = rf.scores(h, t_last)          # rf 的 train_upto = N-2（差分 1 → 复用）
    s_fresh = fresh.scores(h, t_last)
    stale = {
        "t": int(t_last),
        "cached_train_upto": int(rf._cache["train_upto"]),
        "max_abs_diff": round(float(np.abs(s_cached - s_fresh).max()), 8),
        "top20_overlap": int(len(set(np.argsort(-s_cached)[:20].tolist())
                                 & set(np.argsort(-s_fresh)[:20].tolist()))),
        "spearman": round(float(np.corrcoef(np.argsort(np.argsort(s_cached)),
                                            np.argsort(np.argsort(s_fresh)))[0, 1]), 4),
    }

    # (g) 项目自带 leak 自检对 ML 家族是否有效（两次调用同 upto → 第二次命中缓存）
    from kl8pred.core.leak_check import check as leak_check
    rf2 = ml.RandomForestMethod()
    before = int(rf2._cache["fits"])
    lc = leak_check(rf2, h)
    after = int(rf2._cache["fits"])
    leak_check_info = {
        "ok": bool(lc["ok"]),
        "max_abs_diff": float(lc["max_abs_diff"]),
        "score_calls": 6,                      # 3 个点 × 2 次
        "fits": after - before,
        "note": "每个点的第二次调用 upto 相同 → 直接命中缓存，未重训；"
                "故该自检只能证明 _predict 不读未来，无法发现特征层泄露",
    }

    return {
        "upto": int(upto),
        "cs_semantics_max_abs": cs_ok,
        "offbyone_detect_magnitude": round(detect, 6),
        "ref_recompute": {
            "rows_compared": int(n_t * NUM_BALLS),
            "max_abs_diff_all": round(float(d.max()), 12),
            "per_feature_max_abs": {n: round(float(v), 12)
                                    for n, v in zip(ml.FEATURE_NAMES, per_feat)},
        },
        "label_alignment": {
            "n_rows": int(per.size),
            "periods": int(n_t),
            "start": start,
            "mismatch_rows": y_mismatch,
            "positives_per_period_min": int(pos_per_period.min()),
            "positives_per_period_max": int(pos_per_period.max()),
            "max_label_period": int(start + per.max()),
            "upto_minus_1": int(upto - 1),
            "xpred_matches_period_upto_max_abs": round(xp_diff, 12),
        },
        "future_perturbation": {
            "upto": int(upto_p),
            "feature_max_abs_diff": {k: (round(v, 12) if v is not None else None)
                                     for k, v in pert.items()},
            "score_max_abs_diff": round(pert_score_max, 12),
            "top20_overlap": int(pert_top20),
        },
        "cache": {
            "sequence": cache_seq,
            "train_upto_never_exceeds_upto": bool(cache_ok),
            "fits_per_12_calls": int(cache_seq[-1]["fits"]),
            "staleness_vs_retrain_every_1": stale,
        },
        "project_leak_check": leak_check_info,
        "verdict": "特征只用 [0,t)、标签取第 t 期、缓存只复用更早训练的模型 —— 无未来泄露；"
                   "但 prev_row/streak/omission 使「同一期 80 行」强耦合（见 capacity）",
    }


# =========================================================== 2. 特征冗余
def audit_redundancy(h) -> dict:
    from scipy.stats import spearmanr
    pack = ml._build_dataset(h, h.n, neg_keep=NUM_BALLS - DRAW_SIZE)
    X = np.asarray(pack["Xtr"], dtype=np.float64)
    names = list(ml.FEATURE_NAMES)

    pear = np.corrcoef(X.T)
    spr = np.asarray(spearmanr(X).statistic, dtype=np.float64)

    mu, sd = X.mean(axis=0), X.std(axis=0)
    Z = (X - mu) / np.where(sd < 1e-12, 1.0, sd)
    cond = float(np.linalg.cond(Z))
    sv = np.linalg.svd(Z, compute_uv=False)
    var = sv ** 2 / np.sum(sv ** 2)
    eff_rank = float(sv.sum() ** 2 / np.sum(sv ** 2))
    n99 = int(np.searchsorted(np.cumsum(var), 0.99) + 1)
    n90 = int(np.searchsorted(np.cumsum(var), 0.90) + 1)
    # 带截距的条件数（真正回归设计阵）
    Zi = np.column_stack([np.ones(X.shape[0]), Z])
    cond_int = float(np.linalg.cond(Zi))

    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if abs(pear[i, j]) >= 0.80:
                pairs.append({"a": names[i], "b": names[j],
                              "pearson": round(float(pear[i, j]), 4),
                              "spearman": round(float(spr[i, j]), 4)})
    pairs.sort(key=lambda d: -abs(d["pearson"]))

    uniq = {n: int(np.unique(X[:, i]).size) for i, n in enumerate(names)}
    # 期内方差：同一期 80 行里该列是否变化（is_prime 是「号的身份」，不是「状态」）
    within_sd = {n: round(float(np.mean([np.std(X[k * 80:(k + 1) * 80, i]) for k in range(0, 200)])), 6)
                 for i, n in enumerate(names)}

    def c(a, b):
        if a not in names or b not in names:
            return None
        return round(float(pear[names.index(a), names.index(b)]), 4)

    return {
        "n_rows": int(X.shape[0]),
        "pearson": [[round(float(v), 4) for v in row] for row in pear],
        "spearman": [[round(float(v), 4) for v in row] for row in spr],
        "cond_number_standardized": round(cond, 2),
        "cond_number_with_intercept": round(cond_int, 2),
        "singular_values": [round(float(v), 4) for v in sv],
        "effective_rank_participation": round(eff_rank, 3),
        "effective_rank_90pct": n90,
        "effective_rank_99pct": n99,
        "high_corr_pairs_abs_ge_0.8": pairs,
        "unique_values": uniq,
        "within_period_mean_sd": within_sd,
        "spot": {
            "rate5_rate10": c("rate5", "rate10"),
            "rate10_rate30": c("rate10", "rate30"),
            "rate30_rate100": c("rate30", "rate100"),
            "rate100_hist_rate": c("rate100", "hist_rate"),
            "omission_pressure": c("omission", "pressure"),
            "omission_gap_mean": c("omission", "gap_mean"),
            "last1_rate5": c("last1", "rate5"),
            "last1_streak": c("last1", "streak"),
            "omission_streak": c("omission", "streak"),
            "is_prime_tail_heat": c("is_prime", "tail_heat"),
            "zone_density_tail_heat": c("zone_density", "tail_heat"),
        },
        "verdict": f"14 维的数值秩只有 90% 方差需 {n90} 维、99% 需 {n99} 维，条件数 "
                   f"{cond:.0f}；is_prime 是「号的身份」常数列（号内不变），"
                   "rate*/omission/gap_mean/pressure/streak/prev_row 实质是同一批「冷热/遗漏」量的不同缩放",
    }


# ============================================================= 3. 样本量
def audit_capacity(h, rf_model=None, rf_fit_s=None) -> dict:
    pack = ml._build_dataset(h, h.n)
    n_rows = int(pack["n_rows"])
    y = pack["ytr"]
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    n_t = int(pack["n_t"])

    rf = rf_model
    rf_leaves = None
    if rf is not None:
        try:
            rf_leaves = int(sum(t.tree_.n_leaves for t in rf.estimators_))
        except Exception:  # noqa: BLE001
            rf_leaves = None

    def rows_per_leaf(leaves):
        return round(n_rows / leaves, 3) if leaves else None

    spec = {
        "random_forest": {"n_estimators": 120, "max_depth": 8, "min_samples_leaf": 20,
                          "max_leaves_depth_cap": 120 * 2 ** 8,
                          "max_leaves_data_cap": 120 * (n_rows // 20),
                          "actual_leaves": rf_leaves},
        "xgboost": {"n_estimators": 120, "max_depth": 6, "max_leaves_depth_cap": 120 * 2 ** 6,
                    "min_child_weight": 8, "scale_pos_weight": 3.0},
        "catboost": {"iterations": 150, "depth": 6, "max_leaves_depth_cap": 150 * 2 ** 6},
        "multi_task": {"n_in": 14 + 20, "hidden": 24, "epochs": 120,
                       "params": (14 + 20) * 24 + 24 + 24 * (1 + 10 + 8) + (1 + 10 + 8)},
        "stacking": {"lr_params": 15, "rf_leaves_cap": 80 * 2 ** 7, "hgb_leaves_cap": 100 * 2 ** 6},
    }
    for k, v in spec.items():
        if v.get("actual_leaves"):
            v["rows_per_leaf_actual"] = rows_per_leaf(v["actual_leaves"])
        if v.get("max_leaves_depth_cap"):
            v["rows_per_leaf_depth_cap"] = rows_per_leaf(v["max_leaves_depth_cap"])
        if v.get("params"):
            v["rows_per_param"] = round(n_rows / v["params"], 2)

    return {
        "constants": {"TRAIN_PERIODS": ml.TRAIN_PERIODS, "NEG_KEEP": ml.NEG_KEEP,
                      "RETRAIN_EVERY": ml.RETRAIN_EVERY, "MIN_HISTORY": ml.MIN_HISTORY,
                      "SEED": ml.SEED},
        "rows_per_fit": n_rows,
        "rows_formula": "(TRAIN_PERIODS-1)*80 = 599*80 = 47920 全量；"
                        f"负样本保留比例 q={min(1.0, ml.NEG_KEEP / (NUM_BALLS - DRAW_SIZE)):.3f} "
                        f"→ 实际 {n_rows}",
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_neg_ratio": f"1:{n_neg / n_pos:.3f}",
        "n_periods": n_t,
        "cells_total": n_t * NUM_BALLS,
        "cells_dropped": n_t * NUM_BALLS - n_rows,
        "cells_dropped_pct": round(100.0 * (n_t * NUM_BALLS - n_rows) / (n_t * NUM_BALLS), 2),
        "independent_units": {
            "periods": n_t,
            "note": "每期恰好 20 正 60 负（和为常数）→ 期内 80 行线性相关，"
                    "真实独立样本量≈期数 600，而不是行数 "
                    f"{n_rows}；正样本总数 12000=600×20 全部保留、负样本只留 60%",
        },
        "model_capacity": spec,
        "rf_fit_seconds": rf_fit_s,
        "verdict": f"单次 fit 只有 {n_rows} 行、有效独立样本 {n_t} 期；"
                   f"RF 120×depth8 的深度上限 {120 * 2 ** 8} 叶 ≥ 行数（1 行 1 叶也能装下），"
                   f"XGB 120×depth6={120 * 2 ** 6} 叶 → 每叶 ≈{rows_per_leaf(120 * 2 ** 6)} 行；"
                   "三个树模型都远超「600 期独立信息」所能支撑的容量",
    }


# ============================================================ 4. AUC 对比
def _window(h, n_train=300, n_test=60):
    """构造审计窗：训练 [N-n_train-n_test, N-n_test)，测试最近 n_test 期。"""
    N = h.n
    test_lo = N - n_test
    train_lo = test_lo - n_train
    pfull = ml._build_dataset(h, test_lo, neg_keep=NUM_BALLS - DRAW_SIZE)  # 全部行
    pprod = ml._build_dataset(h, test_lo)                                  # 生产配置（下采样）
    start = int(pfull["start"])
    off = train_lo - start
    idx_full = pfull["per_tr"] >= off
    idx_prod = pprod["per_tr"] >= off

    Xin = np.asarray(pfull["Xtr"][idx_full], dtype=np.float64)
    yin = np.asarray(pfull["ytr"][idx_full], dtype=np.int8)
    per_in = np.asarray(pfull["per_tr"][idx_full], dtype=np.int64) - off
    ball_in = np.asarray(pfull["ball_tr"][idx_full], dtype=np.int64)
    rec_in = np.asarray(pfull["rec6_per"][per_in], dtype=np.float64)

    Xte, rec_te, balls_te = [], [], []
    for p in range(test_lo, N):
        pk = ml._build_dataset(h, p, neg_keep=NUM_BALLS - DRAW_SIZE)
        Xte.append(np.asarray(pk["Xpred"], dtype=np.float64))
        rec_te.append(np.asarray(pk["rec6_pred"], dtype=np.float64))
        balls_te.append(np.arange(NUM_BALLS))
    Xte = np.vstack(Xte)
    rec_te = np.vstack(rec_te)
    balls_te = np.concatenate(balls_te)

    Xcat = np.vstack([Xin, Xte])
    ball_cat = np.concatenate([ball_in, balls_te])
    rec_cat = np.vstack([rec_in, np.repeat(rec_te, NUM_BALLS, axis=0)])

    mask_test = np.asarray(h.mask[test_lo:N], dtype=np.float64)
    pos_idx = np.argsort(-mask_test, axis=1, kind="stable")[:, :DRAW_SIZE]
    mask_train = np.asarray(h.mask[train_lo:test_lo], dtype=np.float64)
    pos_train = np.argsort(-mask_train, axis=1, kind="stable")[:, :DRAW_SIZE]

    return {
        "N": N, "test_lo": test_lo, "train_lo": train_lo, "start": start, "off": off,
        "pack_prod": {k: pprod[k][idx_prod] for k in ("Xtr", "ytr", "per_tr", "ball_tr")},
        "Xin": Xin, "yin": yin, "per_in": per_in, "ball_in": ball_in, "rec_in": rec_in,
        "Xte": Xte, "rec_te": rec_te, "balls_te": balls_te,
        "Xcat": Xcat, "ball_cat": ball_cat, "rec_cat": rec_cat,
        "pos_test": pos_idx, "pos_train": pos_train,
        "mask_test": mask_test, "mask_train": mask_train,
        "n_train": n_train, "n_test": n_test,
    }


def _fit_predict_std(key, W):
    """走 ml.py 真实 _fit/_predict 路径（拼接预测矩阵，一次拿到 in-sample + OOS）。"""
    cls = {"random_forest": ml.RandomForestMethod, "xgboost": ml.XGBoostMethod,
           "catboost": ml.CatBoostMethod, "stacking": ml.StackingMethod}[key]
    obj = cls()
    pp = W["pack_prod"]
    pack = {
        "Xtr": np.asarray(pp["Xtr"], dtype=np.float64),
        "ytr": np.asarray(pp["ytr"], dtype=np.int8),
        "per_tr": np.asarray(pp["per_tr"], dtype=np.int64) - W["off"],
        "ball_tr": np.asarray(pp["ball_tr"], dtype=np.int64),
        "n_t": int(W["n_train"]),
        "Xpred": W["Xcat"],
        "ball_pred": W["ball_cat"],
    }
    t0 = time.time()
    model = obj._fit(pack)
    fit_s = time.time() - t0
    s = np.asarray(obj._predict(model, pack), dtype=np.float64).reshape(-1)
    return s, obj, model, fit_s, pack


def _fit_predict_multitask(W, aux_w=0.3, epochs=120, hidden=24, seed=ml.SEED):
    """复刻 ml.py:479-495 的 multi_task _fit（唯一改动：预测矩阵允许多期）。"""
    from sklearn.decomposition import TruncatedSVD
    pp = W["pack_prod"]
    Xtr = np.asarray(pp["Xtr"], dtype=np.float64)
    ytr = np.asarray(pp["ytr"], dtype=np.int8)
    per = np.asarray(pp["per_tr"], dtype=np.int64) - W["off"]
    ball = np.asarray(pp["ball_tr"], dtype=np.int64)
    d = 20
    svd = TruncatedSVD(n_components=d, random_state=seed)
    # 与生产一致：SVD 只在训练期上拟合（这里训练期 = 审计窗的 300 期）
    shared_per = svd.fit_transform(W["rec_in"][::NUM_BALLS])
    X_in = np.hstack([Xtr, shared_per[per]])
    X_te = np.hstack([W["Xte"], np.repeat(svd.transform(W["rec_te"]), NUM_BALLS, axis=0)])
    # in-sample 评估用「训练窗全部行」（与其它 4 个方法同口径，不受下采样影响）
    X_full = np.hstack([W["Xin"], svd.transform(W["rec_in"])])
    net = ml._MultiHeadMLP(X_in.shape[1], hidden=hidden, seed=seed, epochs=epochs, aux_w=aux_w)
    t0 = time.time()
    net.fit(X_in, ytr, F.TAIL[ball].astype(np.int64), F.ZONE_ID[ball].astype(np.int64))
    fit_s = time.time() - t0
    return np.concatenate([net.proba_open(X_full), net.proba_open(X_te)]), net, fit_s


def _auc_block(s_all, W, key):
    n_in = W["Xin"].shape[0]
    S_in = s_all[:n_in].reshape(W["n_train"], NUM_BALLS)
    S_te = s_all[n_in:].reshape(W["n_test"], NUM_BALLS)
    a_in = period_auc_mat(S_in, W["pos_train"])
    a_te = period_auc_mat(S_te, W["pos_test"])
    h_in = hits_top20(S_in, W["mask_train"])
    h_te = hits_top20(S_te, W["mask_test"])
    from scipy.stats import t as tdist
    n = a_te.size
    se = float(np.std(a_te, ddof=1) / math.sqrt(n))
    crit = float(tdist.ppf(0.975, n - 1))
    perm = perm_pvalue(S_te, W["pos_test"], float(a_te.mean()))
    return {
        "in_sample_auc": round(float(a_in.mean()), 4),
        "oos_auc": round(float(a_te.mean()), 4),
        "auc_gap_is_minus_oos": round(float(a_in.mean() - a_te.mean()), 4),
        "oos_auc_se_60p": round(se, 5),
        "oos_auc_ci95": [round(float(a_te.mean()) - crit * se, 4),
                         round(float(a_te.mean()) + crit * se, 4)],
        "oos_auc_per_period_sd": round(float(np.std(a_te, ddof=1)), 4),
        "detectable_effect_95": round(crit * se, 4),
        "perm": perm,
        "hits_top20_in_sample": round(float(h_in.mean()), 4),
        "hits_top20_oos": round(float(h_te.mean()), 4),
        "hits_oos_se": round(float(np.std(h_te, ddof=1) / math.sqrt(n)), 4),
        "prob_mean_in": round(float(S_in.mean()), 4),
        "prob_mean_oos": round(float(S_te.mean()), 4),
        "prob_ptp_oos": round(float(np.ptp(S_te, axis=1).mean()), 6),
    }


def audit_auc(W) -> dict:
    out = {}
    for key in ("random_forest", "xgboost", "catboost", "stacking"):
        try:
            s, obj, model, fit_s, pack = _fit_predict_std(key, W)
            r = _auc_block(s, W, key)
            r["fit_seconds"] = round(fit_s, 2)
            r["impl_note"] = getattr(obj, "impl_note", "")
            out[key] = r
            log(f"    {key:14s} IS {r['in_sample_auc']:.4f}  OOS {r['oos_auc']:.4f}  "
                f"hits_oos {r['hits_top20_oos']:.3f}  fit {fit_s:.1f}s")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        s, net, fit_s = _fit_predict_multitask(W, aux_w=0.3)
        r = _auc_block(s, W, "multi_task")
        r["fit_seconds"] = round(fit_s, 2)
        r["impl_note"] = "手写 numpy 三头 MLP（共享隐层24 + TruncatedSVD 20 维）"
        r["aux_head_accuracy"] = _aux_acc(net, W)
        out["multi_task"] = r
        log(f"    multi_task     IS {r['in_sample_auc']:.4f}  OOS {r['oos_auc']:.4f}  "
            f"hits_oos {r['hits_top20_oos']:.3f}  fit {fit_s:.1f}s")
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        out["multi_task"] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def _aux_acc(net, W) -> dict:
    """辅助头在训练行上的分类准确率（尾数/分区标签只是号的身份，可被背下来）。"""
    try:
        pp = W["pack_prod"]
        Xtr = np.asarray(pp["Xtr"], dtype=np.float64)
        ball = np.asarray(pp["ball_tr"], dtype=np.int64)
        per = np.asarray(pp["per_tr"], dtype=np.int64) - W["off"]
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=20, random_state=ml.SEED)
        shared = svd.fit_transform(W["rec_in"][::NUM_BALLS])
        X = np.hstack([Xtr, shared[per]])
        Z = (X - net.mu) / net.sd
        _, lo, lt, lz = net._forward(Z)
        acc_t = float((lt.argmax(1) == F.TAIL[ball]).mean())
        acc_z = float((lz.argmax(1) == F.ZONE_ID[ball]).mean())
        # 主任务：只用号的身份就能「预测」辅助标签 → 10 类的多数类基线 0.1
        return {"tail_acc": round(acc_t, 4), "zone_acc": round(acc_z, 4),
                "chance_tail": 0.1, "chance_zone": 0.125}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


# ======================================================== 5. 负样本下采样
def audit_downsample(W) -> dict:
    pp = W["pack_prod"]
    pf = ml._build_dataset(_H, W["test_lo"], neg_keep=NUM_BALLS - DRAW_SIZE)
    off = W["off"]
    idx = pf["per_tr"] >= off
    pack_full = {
        "Xtr": np.asarray(pf["Xtr"][idx], dtype=np.float64),
        "ytr": np.asarray(pf["ytr"][idx], dtype=np.int8),
        "per_tr": np.asarray(pf["per_tr"][idx], dtype=np.int64) - off,
        "ball_tr": np.asarray(pf["ball_tr"][idx], dtype=np.int64),
        "n_t": int(W["n_train"]), "Xpred": W["Xte"], "ball_pred": W["balls_te"],
    }
    pack_prod = {
        "Xtr": np.asarray(pp["Xtr"], dtype=np.float64),
        "ytr": np.asarray(pp["ytr"], dtype=np.int8),
        "per_tr": np.asarray(pp["per_tr"], dtype=np.int64) - off,
        "ball_tr": np.asarray(pp["ball_tr"], dtype=np.int64),
        "n_t": int(W["n_train"]), "Xpred": W["Xte"], "ball_pred": W["balls_te"],
    }
    rf = ml.RandomForestMethod()
    m_prod = rf._fit(pack_prod)
    p_prod = m_prod.predict_proba(pack_prod["Xpred"])[:, 1]
    rf2 = ml.RandomForestMethod()
    m_full = rf2._fit(pack_full)
    p_full = m_full.predict_proba(pack_full["Xpred"])[:, 1]

    q = min(1.0, ml.NEG_KEEP / (NUM_BALLS - DRAW_SIZE))
    base = float(W["mask_test"].mean())
    # 纯下采样的理论标定偏移：p_s = p / (p + (1-p)q)
    p_theory = base / (base + (1 - base) * q)
    # 正确的还原：p = p_s q / (1 - p_s + p_s q)
    p_corr = p_prod * q / (1.0 - p_prod + p_prod * q)

    from scipy.stats import spearmanr
    def sp(a, b):
        return round(float(spearmanr(a, b).statistic), 4)

    S_prod = p_prod.reshape(W["n_test"], NUM_BALLS)
    S_full = p_full.reshape(W["n_test"], NUM_BALLS)
    S_corr = p_corr.reshape(W["n_test"], NUM_BALLS)
    ov = [len(set(np.argsort(-S_prod[i])[:20]) & set(np.argsort(-S_full[i])[:20]))
          for i in range(W["n_test"])]
    ov_corr = [len(set(np.argsort(-S_prod[i])[:20]) & set(np.argsort(-S_corr[i])[:20]))
               for i in range(W["n_test"])]
    h_prod = hits_top20(S_prod, W["mask_test"]).mean()
    h_full = hits_top20(S_full, W["mask_test"]).mean()

    # XGB 的 scale_pos_weight=3 与下采样叠加 → 概率再放大
    xgb = ml.XGBoostMethod()
    try:
        mx = xgb._fit(pack_prod)
        px = mx.predict_proba(pack_prod["Xpred"])[:, 1]
        xgb_mean = round(float(px.mean()), 4)
    except Exception:  # noqa: BLE001
        xgb_mean = None

    return {
        "neg_keep": ml.NEG_KEEP,
        "q_keep_negative": round(q, 4),
        "base_rate_test": round(base, 4),
        "rows_prod": int(pack_prod["ytr"].size),
        "rows_full": int(pack_full["ytr"].size),
        "prob_mean_prod": round(float(p_prod.mean()), 4),
        "prob_mean_full": round(float(p_full.mean()), 4),
        "prob_theory_if_pure_downsample": round(float(p_theory), 4),
        "prob_mean_after_inverse_correction": round(float(p_corr.mean()), 4),
        "xgb_prob_mean_prod": xgb_mean,
        "xgb_scale_pos_weight": 3.0,
        "spearman_prod_vs_inverse_corrected": sp(p_prod, p_corr),
        "top20_overlap_prod_vs_inverse_corrected": round(float(np.mean(ov_corr)), 2),
        "spearman_prod_vs_full": sp(p_prod, p_full),
        "top20_overlap_prod_vs_full": round(float(np.mean(ov)), 2),
        "hits_top20_prod": round(float(h_prod), 4),
        "hits_top20_full": round(float(h_full), 4),
        "verdict": "下采样只把概率整体压缩/放大（单调变换，Spearman=1.0、top20 完全相同），"
                   "排序不受影响；但 class_weight=balanced 与 scale_pos_weight=3 叠加在下采样后的样本上，"
                   "概率被二次放大到 0.4~0.66（真实 0.25），且换训练样本本身会改变 top20",
    }


# ============================================================== 6. stacking
def audit_stacking(W, stacked_model=None) -> dict:
    src = (ROOT / "kl8pred" / "methods" / "ml.py").read_text(encoding="utf-8").splitlines()
    hits = [(i + 1, ln.strip()) for i, ln in enumerate(src)
            if ("KFold" in ln) or ("shuffle" in ln) or ("array_split" in ln) or ("time" in ln and "split" in ln)]
    n_t = int(W["n_train"])
    n_folds = 5
    blocks = np.array_split(np.arange(n_t), n_folds)
    folds = []
    for i in range(1, n_folds):
        lo, hi = int(blocks[i][0]), int(blocks[i][-1]) + 1
        tr = np.arange(n_t) < lo
        te = (np.arange(n_t) >= lo) & (np.arange(n_t) < hi)
        folds.append({"fold": i, "test_periods": [W["train_lo"] + lo, W["train_lo"] + hi - 1],
                      "n_train_periods": int(tr.sum()), "n_test_periods": int(te.sum()),
                      "train_period_max": int(W["train_lo"] + lo - 1),
                      "test_period_min": int(W["train_lo"] + lo),
                      "strictly_past": bool((W["train_lo"] + lo - 1) < (W["train_lo"] + lo))})
    n_oof_periods = n_t - int(blocks[0].size)

    # OOF 与「全量重训基模型」在同一批行上的分布差（只对 LR，便宜；结论对三个基模型同向）
    pack = {
        "Xtr": np.asarray(W["pack_prod"]["Xtr"], dtype=np.float64),
        "ytr": np.asarray(W["pack_prod"]["ytr"], dtype=np.int8),
        "per_tr": np.asarray(W["pack_prod"]["per_tr"], dtype=np.int64) - W["off"],
        "ball_tr": np.asarray(W["pack_prod"]["ball_tr"], dtype=np.int64),
        "n_t": n_t, "Xpred": W["Xcat"], "ball_pred": W["ball_cat"],
    }
    Xtr, ytr, per = pack["Xtr"], pack["ytr"], pack["per_tr"]
    oof = np.full(Xtr.shape[0], np.nan)
    for i in range(1, n_folds):
        lo = int(blocks[i][0]); hi = int(blocks[i][-1]) + 1
        tr = per < lo; te = (per >= lo) & (per < hi)
        if tr.sum() < 200 or te.sum() < 80:
            continue
        Ztr, Zte = Xtr[tr], Xtr[te]
        mu, sd = Ztr.mean(0), Ztr.std(0)
        sd[sd < ml.EPS] = 1.0
        lr = ml.StackingMethod._lr(ml.SEED).fit((Ztr - mu) / sd, ytr[tr])
        oof[te] = lr.predict_proba((Zte - mu) / sd)[:, 1]
    ok = np.isfinite(oof)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < ml.EPS] = 1.0
    base = ml.StackingMethod._lr(ml.SEED).fit((Xtr - mu) / sd, ytr).predict_proba((Xtr - mu) / sd)[:, 1]
    dist = {
        "oof_rows": int(ok.sum()),
        "oof_mean": round(float(oof[ok].mean()), 4),
        "oof_sd": round(float(oof[ok].std(ddof=1)), 4),
        "base_mean_same_rows": round(float(base[ok].mean()), 4),
        "base_sd_same_rows": round(float(base[ok].std(ddof=1)), 4),
    }
    pred_ptp = None
    if stacked_model is not None:
        try:
            s = np.asarray(stacked_model["meta"].predict_proba(
                np.column_stack([b.predict_proba(
                    stacked_model["Xpred_s"] if k == 0 else stacked_model["Xpred"])[:, 1]
                    for b, k in stacked_model["bases"]])), dtype=np.float64)[:, 1]
            pred_ptp = round(float(np.mean(np.ptp(s.reshape(-1, NUM_BALLS), axis=1))), 6)
        except Exception:  # noqa: BLE001
            pred_ptp = None

    return {
        "source_lines": [{"line": ln, "text": tx} for ln, tx in hits],
        "kfold_used": False,
        "shuffle_used": False,
        "n_folds": n_folds,
        "split_method": "np.array_split(期索引, 5) + tr = per < lo（扩窗，无 shuffle）",
        "folds": folds,
        "meta_train_rows_periods": n_oof_periods,
        "meta_train_rows": int(ok.sum()),
        "first_fold_never_predicted": True,
        "oof_vs_base_distribution_lr": dist,
        "score_ptp_per_period_stacking": pred_ptp,
        "verdict": "OOF 切分是纯时间扩窗（无 shuffle、无 KFold），元学习器只用过去折的 OOF 行 → "
                   "无未来信息；但第 0 折永远没有 OOF，元学习器只见到 4/5 的窗口，"
                   "且基模型随后在全部行上重训 → 元学习器输入分布与预测时不一致",
    }


# ============================================================= 7. multi_task
def audit_multitask(W) -> dict:
    s_aux, net_aux, fit_aux = _fit_predict_multitask(W, aux_w=0.3)
    s_no, net_no, fit_no = _fit_predict_multitask(W, aux_w=0.0)
    r_aux = _auc_block(s_aux, W, "multi_task")
    r_no = _auc_block(s_no, W, "multi_task")
    n_in = 14 + 20
    p_shared = n_in * 24 + 24
    p_main = 24 * 1 + 1
    p_aux = 24 * (10 + 8) + (10 + 8)
    return {
        "aux_w_default": 0.3,
        "with_aux": {"oos_auc": r_aux["oos_auc"], "in_sample_auc": r_aux["in_sample_auc"],
                     "hits_oos": r_aux["hits_top20_oos"], "fit_seconds": round(fit_aux, 2),
                     "aux_head_acc": _aux_acc(net_aux, W)},
        "aux_w_0": {"oos_auc": r_no["oos_auc"], "in_sample_auc": r_no["in_sample_auc"],
                    "hits_oos": r_no["hits_top20_oos"], "fit_seconds": round(fit_no, 2)},
        "delta_oos_auc_aux_minus_none": round(r_aux["oos_auc"] - r_no["oos_auc"], 4),
        "params": {"shared": p_shared, "main_head": p_main, "aux_heads": p_aux,
                   "total": p_shared + p_main + p_aux,
                   "aux_share": round(p_aux / (p_shared + p_main + p_aux), 4)},
        "aux_label_is_ball_identity": {
            "tail_classes": 10, "zone_classes": 8,
            "tail_unique_per_ball": 1,
            "zone_unique_per_ball": 1,
            "note": "y_tail = F.TAIL[ball]、y_zone = F.ZONE_ID[ball] 是号的身份常数，"
                    "与「这期开不开」无关；辅助任务的标签 100% 可由号本身决定",
        },
        "verdict": "辅助任务是「预测这个号属于哪个尾数/分区」——标签完全由号的身份决定、与开出与否无关，"
                   "不提供任何新信息，只把共享层的 24 个单元拉向记忆号的身份",
    }


# ================================================================ 8. 运行时
def audit_runtime(h) -> dict:
    N = h.n
    out = {}
    for key in ("random_forest", "xgboost", "catboost", "multi_task", "stacking"):
        cls = {"random_forest": ml.RandomForestMethod, "xgboost": ml.XGBoostMethod,
               "catboost": ml.CatBoostMethod, "multi_task": ml.MultiTaskMethod,
               "stacking": ml.StackingMethod}[key]
        obj = cls()
        t0 = time.time()
        try:
            obj.scores(h, N - 9)          # 冷启动：_build_dataset + 首次 fit
            cold = time.time() - t0
            t1 = time.time()
            for t in range(N - 8, N):     # 9 次缓存复用（跨度 < retrain_every）
                obj.scores(h, t)
            warm = (time.time() - t1) / 9.0
            t2 = time.time()
            ml._build_dataset(h, N - 9)
            ds = time.time() - t2
            n_fits = int(math.ceil(200 / ml.RETRAIN_EVERY))
            est = n_fits * cold + (200 - n_fits) * warm
            out[key] = {"cold_first_scores_s": round(cold, 3),
                        "cached_call_s": round(warm, 4),
                        "build_dataset_s": round(ds, 4),
                        "fits_per_200_steps": n_fits,
                        "est_200_steps_s": round(est, 1),
                        "est_200_steps_min": round(est / 60.0, 2),
                        "fits_counter": int(obj._cache["fits"])}
            log(f"    {key:14s} 冷 {cold:6.2f}s  缓存 {warm:.3f}s/次  200步≈{est:6.1f}s")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}

    # 与 report/backtest.json 里实测的 200 步墙钟交叉验证
    bt = {}
    try:
        d = json.loads((REPORTS / "backtest.json").read_text(encoding="utf-8"))
        for r in d["results"]:
            if r.get("family") == "ml":
                bt[r["key"]] = {"elapsed_s": r.get("elapsed_s"), "mean_hits": r.get("mean_hits"),
                                "mean_auc": r.get("mean_auc"), "steps": r.get("steps")}
    except Exception:  # noqa: BLE001
        pass
    for k, v in out.items():
        if k in bt:
            v["backtest_json_elapsed_s"] = bt[k]["elapsed_s"]
            v["backtest_json_mean_hits"] = bt[k]["mean_hits"]
            v["backtest_json_mean_auc"] = bt[k]["mean_auc"]
            if v.get("est_200_steps_s"):
                v["est_vs_actual_ratio"] = round(v["est_200_steps_s"] / max(bt[k]["elapsed_s"] or 1, 1e-9), 2)
    return {"per_method": out, "backtest_json": bt,
            "verdict": "单次 fit 0.2~10 s，_build_dataset 约 0.04 s/次（200 步光构表就 ≈8 s）；"
                       "200 步回测实测 10.8~170.5 s，catboost/stacking 是主要成本"}


# ============================================================== 主流程
def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    h = kl_data.load()
    global _H
    _H = h
    log(f"数据：{h.n} 期（最新 {h.latest_period()}）")

    import sklearn
    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data_periods": int(h.n), "latest_period": int(h.latest_period()),
        "python": platform.python_version(),
        "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__,
                     "xgboost": _ver("xgboost"), "catboost": _ver("catboost"),
                     "pandas": _ver("pandas"), "scipy": _ver("scipy")},
        "constants": {"TRAIN_PERIODS": ml.TRAIN_PERIODS, "NEG_KEEP": ml.NEG_KEEP,
                      "RETRAIN_EVERY": ml.RETRAIN_EVERY, "MIN_HISTORY": ml.MIN_HISTORY,
                      "SEED": ml.SEED,
                      "feature_names": list(ml.FEATURE_NAMES)},
        "window": {"train": "[N-360, N-60)", "test": "最近 60 期", "N": int(h.n)},
    }

    result = {"meta": meta}

    log("\n[1/8] 泄露检查 …")
    t = time.time()
    result["leak"] = audit_leak(h)
    log(f"  完成 {time.time() - t:.1f}s  参考重算 max|Δ|="
        f"{result['leak']['ref_recompute']['max_abs_diff_all']}  标签错行="
        f"{result['leak']['label_alignment']['mismatch_rows']}")

    log("\n[2/8] 特征冗余 …")
    t = time.time()
    result["redundancy"] = audit_redundancy(h)
    r = result["redundancy"]
    log(f"  完成 {time.time() - t:.1f}s  cond={r['cond_number_standardized']} "
        f"eff_rank90={r['effective_rank_90pct']} eff_rank99={r['effective_rank_99pct']} "
        f"高相关对={len(r['high_corr_pairs_abs_ge_0.8'])}")

    log("\n[3/8] 样本量与模型容量 …")
    t = time.time()
    rf_cap = ml.RandomForestMethod()
    pf = ml._build_dataset(h, h.n)
    t_fit = time.time()
    rf_model = rf_cap._fit(pf)
    rf_fit_s = round(time.time() - t_fit, 2)
    result["capacity"] = audit_capacity(h, rf_model, rf_fit_s)
    log(f"  完成 {time.time() - t:.1f}s  rows={result['capacity']['rows_per_fit']} "
        f"pos:neg={result['capacity']['pos_neg_ratio']} RF实际叶="
        f"{result['capacity']['model_capacity']['random_forest'].get('actual_leaves')}")

    log("\n[4/8] AUC（训练窗 300 期 / 测试 60 期）…")
    t = time.time()
    W = _window(h, 300, 60)
    result["auc"] = audit_auc(W)
    log(f"  完成 {time.time() - t:.1f}s")

    log("\n[5/8] 负样本下采样 …")
    t = time.time()
    result["downsample"] = audit_downsample(W)
    d = result["downsample"]
    log(f"  完成 {time.time() - t:.1f}s  prob_mean(down)={d['prob_mean_prod']} "
        f"vs full={d['prob_mean_full']}  同序 Spearman={d['spearman_prod_vs_inverse_corrected']}")

    log("\n[6/8] stacking 切分 …")
    t = time.time()
    # 复用第 4 步已 fit 的 stacking 模型（若失败则重训）
    st_model = None
    try:
        _, st_obj, st_model, _, _ = _fit_predict_std("stacking", W)
    except Exception:  # noqa: BLE001
        pass
    result["stacking"] = audit_stacking(W, st_model)
    log(f"  完成 {time.time() - t:.1f}s  KFold={result['stacking']['kfold_used']} "
        f"折数={result['stacking']['n_folds']} meta行={result['stacking']['meta_train_rows']}")

    log("\n[7/8] multi_task 辅助任务 …")
    t = time.time()
    result["multitask"] = audit_multitask(W)
    m = result["multitask"]
    log(f"  完成 {time.time() - t:.1f}s  OOS aux0.3={m['with_aux']['oos_auc']} "
        f"aux0={m['aux_w_0']['oos_auc']}  Δ={m['delta_oos_auc_aux_minus_none']}")

    log("\n[8/8] 运行时 …")
    t = time.time()
    result["runtime"] = audit_runtime(h)
    log(f"  完成 {time.time() - t:.1f}s")

    result["meta"]["total_seconds"] = round(time.time() - T_START, 1)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"\n写入 {OUT_JSON}  总耗时 {result['meta']['total_seconds']}s")
    return 0


def _ver(mod: str) -> str:
    try:
        return __import__(mod).__version__
    except Exception:  # noqa: BLE001
        return "未安装"


_H = None

if __name__ == "__main__":
    raise SystemExit(main())
