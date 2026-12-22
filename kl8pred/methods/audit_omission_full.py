# -*- coding: utf-8 -*-
"""遗漏回补族 · 审计完整版（mean_reversion_v2 / weighted_score_v2）。

审计对象是 `statistical.py` 里的 mean_reversion / weighted_score：
前者只用一个信号（当前遗漏 / 该号历史平均间隔），后者把五个模块用一组
手写权重线性相加。本文件回答两件事：

1. 把"遗漏回补"从「一个比值」换成**由数据校准的风险表**（遗漏分桶 +
   经验贝叶斯两级收缩：号 → 桶池 → 全局 0.25），再叠一个与主信号**正交**
   的冷度残差，能不能拿到 lift>1？
2. 把 weighted_score 的手写权重换成 **Fisher 线性判别解析解** w=Σ⁻¹Δμ
   （等价于先按模块协方差去相关再加权，负相关模块不会互相抵消），
   多信号的自我对冲能不能消除？

三条硬约束：
* 参数全部由数据定（收缩强度 n0、冷度窗口、残差权重 λ、五个模块权重），
  由 `fit_params()` 在训练段上估计，结果冻结进 DEFAULT_* 常量。
* 两个信号相加前先做逐期正交化，残差与主信号的偏相关恒为 0（可验证）。
* `scores()` 只读 `hist.mask[:upto]`；样本内 [0,1200) 与样本外最近 200 期分离。

注意：本模块**未**登记到 methods_loader.MODULES，审计脚本直接 import 使用。
"""
from __future__ import annotations

import numpy as np

from ..core import features as F
from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, register

P0 = DRAW_SIZE / NUM_BALLS            # 0.25
ZONES = 8

# 遗漏分桶：上界（含），最后一桶 >20。按几何分布 P(o=k)=0.25*0.75^k 设计，
# 保证每桶在 2158×80 个"号-期"样本里都有足够计数（>20 的尾部约 0.3%）。
EDGES = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 10 ** 9])
NB = EDGES.size


# ---------------------------------------------------------------------------
# 工具：遗漏状态矩阵 / 分桶 / 稳健标准化
# ---------------------------------------------------------------------------
def _z(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    scale = 1.4826 * float(np.median(np.abs(x - med)))
    if scale < 1e-9:
        scale = float(x.std())
    if scale < 1e-9:
        return np.zeros_like(x)
    return (x - med) / scale


def _bucket(om) -> np.ndarray:
    """遗漏值 → 桶下标（0..NB-1）。"""
    return np.searchsorted(EDGES, np.asarray(om), side="right")


def _omit_state(mask) -> np.ndarray:
    """(T,80) 0/1 矩阵 → (T+1,80) 遗漏状态：om[t] 表示"预测第 t 期时"的遗漏。

    om[t][j] = t - (第 t 期之前最后一次开出 j 的行号) - 1；从未开出记 t。
    只用行 0..t-1，天然无泄露。全向量化（maximum.accumulate），O(T*80)。
    """
    mask = np.asarray(mask) > 0
    T = mask.shape[0]
    out = np.zeros((T + 1, NUM_BALLS), dtype=np.float64)
    if T == 0:
        return out
    idx = np.arange(T, dtype=np.int64)[:, None]
    last = np.where(mask, idx, -1)
    last = np.maximum.accumulate(last, axis=0)
    # 第 t 行（t>=1）用 t-1 的 last，避免把当期结果提前用掉
    prev_last = np.vstack([np.full((1, NUM_BALLS), -1, dtype=np.int64), last[:-1]])
    om = idx - prev_last - 1
    om = np.where(prev_last < 0, idx, om)
    out[1:] = om
    return out


def _hazard_table(mask, n0: float):
    """两级经验贝叶斯遗漏风险表（只用 mask 的行，调用方已按 upto 切好）。

    第一级：号×桶 → 桶池（同一遗漏桶跨 80 个号合并）
    第二级：桶池 → 全局 0.25（先验强度 n0）
    """
    mask = np.asarray(mask, dtype=np.float64)
    T = mask.shape[0]
    om = _omit_state(mask)
    bs_hist = _bucket(om[:T])                      # 预测第 t 期时的状态
    bs_now = _bucket(om[T])                        # 当前状态
    cell = bs_hist.astype(np.int64) * NUM_BALLS + np.arange(NUM_BALLS)[None, :]
    flat = cell.ravel()
    cnt = np.bincount(flat, minlength=NB * NUM_BALLS).reshape(NB, NUM_BALLS).astype(np.float64)
    hit = np.bincount(flat, weights=mask.ravel(), minlength=NB * NUM_BALLS).reshape(NB, NUM_BALLS)
    pc, ph = cnt.sum(axis=1), hit.sum(axis=1)
    pool = (ph + n0 * P0) / np.maximum(pc + n0, 1e-9)              # 桶级后验
    p = (hit + n0 * pool[:, None]) / np.maximum(cnt + n0, 1e-9)    # 号级后验
    return p[bs_now, np.arange(NUM_BALLS)]


def _cooc_residual(hist, upto: int, lookback: int = 300) -> np.ndarray:
    """共现标准化残差（与 statistical._cooc_residual 同口径，独立实现）。"""
    C = F.cooccurrence(hist, upto, lookback=int(lookback))
    if not np.any(C):
        return np.zeros(NUM_BALLS)
    L = max(1, min(int(lookback), int(upto)))
    cnt = np.diag(C).astype(np.float64)
    p = (cnt + 1.0) / (L + 1.0)
    last = np.flatnonzero(np.asarray(hist.mask[upto - 1], dtype=np.float64) > 0)
    if last.size == 0:
        return np.zeros(NUM_BALLS)
    exp = cnt[last][:, None] * p[None, :]
    return ((C[last, :] - exp) / np.sqrt(exp + 1.0)).mean(axis=0)


def _group_deficit(cnt: np.ndarray, labels: np.ndarray, n_labels: int, k: int) -> np.ndarray:
    """分组欠出：近期每号出现率对 0.25 的 z 偏离，取负号（欠出给正分）。"""
    labels = np.asarray(labels, dtype=np.int64)
    sizes = np.bincount(labels, minlength=n_labels).astype(np.float64)
    obs = np.bincount(labels, weights=np.asarray(cnt, dtype=np.float64), minlength=n_labels)
    denom = np.maximum(k * sizes, 1.0)
    sd = np.sqrt(P0 * (1.0 - P0) / denom)
    z = (obs / denom - P0) / np.maximum(sd, 1e-9)
    return -z[labels]


# ---------------------------------------------------------------------------
# 0. 契约兜底基类（内部异常绝不外抛，与 statistical._StatMethod 同口径）
# ---------------------------------------------------------------------------
class _Safe(Method):
    family = "statistical"
    cost = "low"

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            out = np.asarray(self._scores(hist, int(upto)), dtype=np.float64).reshape(-1)
            if out.shape[0] != NUM_BALLS:
                return np.zeros(NUM_BALLS)
            return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:                      # noqa: BLE001
            return np.zeros(NUM_BALLS)

    def _scores(self, hist, upto: int) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 参数（由 scripts/_audit_omission.py 在 [0,1200) 上估计后冻结）
# ---------------------------------------------------------------------------
DEFAULT_MR = {"n0": 640.0, "cold_window": 30.0, "lam": 1.0}
DEFAULT_WS = {"n0": 640.0, "half_life": 20.0, "lookback": 300.0,
              "prime_window": 50.0, "zone_window": 30.0,
              "w_heat": 0.4433, "w_rebound": -0.1174, "w_cooc": -0.0786,
              "w_group": 0.1376, "w_zone": -0.2231}


# ---------------------------------------------------------------------------
# 1. 回归均值法 · 完整版
# ---------------------------------------------------------------------------
@register
class MeanReversionV2(_Safe):
    """遗漏回补完整版：数据校准的遗漏风险表 + 正交冷度残差。"""

    key = "mean_reversion_v2"
    name = "回归均值分析法（完整版）"
    family = "statistical"
    cost = "low"
    paper = "遗漏分桶经验贝叶斯风险表（号→桶池→0.25）+ 正交冷度残差"

    def _p(self, name: str) -> float:
        return float(self.params.get(name, DEFAULT_MR[name]))

    def signals(self, hist, upto: int, params: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """返回 (主信号 z, 正交冷度残差 z)，供审计脚本核对偏相关。"""
        p = dict(DEFAULT_MR)
        if params:
            p.update({k: float(v) for k, v in params.items() if k in p})
        if self.params:
            p.update({k: float(v) for k, v in self.params.items() if k in p})
        mask = np.asarray(hist.mask[:upto], dtype=np.float64)
        a = _z(_hazard_table(mask, p["n0"]))
        w = int(max(5, min(p["cold_window"], mask.shape[0])))
        cold = -_z(mask[-w:].mean(axis=0))
        denom = float(a @ a)
        res = cold if denom < 1e-12 else cold - (float(a @ cold) / denom) * a
        return a, _z(res)

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 60:
            return np.zeros(NUM_BALLS)
        a, res = self.signals(hist, upto)
        return a + self._p("lam") * res


# ---------------------------------------------------------------------------
# 2. 加权评分法 · 完整版
# ---------------------------------------------------------------------------
@register
class WeightedScoreV2(_Safe):
    """加权评分完整版：五模块先逐期 z 化，权重用 Fisher 判别解析解 Σ⁻¹Δμ。"""

    key = "weighted_score_v2"
    name = "加权评分法（完整版）"
    family = "statistical"
    cost = "low"
    paper = "五模块逐期 z 化 + Fisher 判别权重 Σ⁻¹Δμ（自动去相关，消除自我对冲）"

    MODULES = ("heat", "rebound", "cooc", "group", "zone")

    def _p(self, name: str) -> float:
        return float(self.params.get(name, DEFAULT_WS[name]))

    def weights(self) -> np.ndarray:
        w = np.array([self._p("w_" + m) for m in self.MODULES], dtype=np.float64)
        s = float(np.abs(w).sum())
        return w / s if s > 0 else np.full(len(w), 1.0 / len(w))

    def modules(self, hist, upto: int) -> np.ndarray:
        """(5,80) 逐期 z 化后的模块矩阵，行序 = MODULES。"""
        mask = np.asarray(hist.mask[:upto], dtype=np.float64)
        k = mask.shape[0]
        n0 = self._p("n0")
        heat = _z(F.recency_weighted(hist, upto, self._p("half_life")))
        rebound = _z(_hazard_table(mask, n0))
        cooc = _z(_cooc_residual(hist, upto, int(self._p("lookback"))))
        kw = int(max(10, min(self._p("prime_window"), k)))
        cnt = mask[-kw:].sum(axis=0)
        group = _z(_z(_group_deficit(cnt, F.IS_PRIME.astype(np.int64), 2, kw))
                   + _z(_group_deficit(cnt, F.TAIL.astype(np.int64), 10, kw)))
        kz = int(max(10, min(self._p("zone_window"), k)))
        zc = F.zone_counts(hist, upto, kz)
        sd = np.sqrt(max(kz * (DRAW_SIZE * (10 / NUM_BALLS) * (1 - 10 / NUM_BALLS)
                               * (NUM_BALLS - DRAW_SIZE) / (NUM_BALLS - 1)), 1e-9))
        zone = _z(-((zc - kz * DRAW_SIZE / ZONES) / sd)[F.ZONE_ID])
        return np.vstack([heat, rebound, cooc, group, zone])

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 60:
            return np.zeros(NUM_BALLS)
        base = self.weights() @ self.modules(hist, upto)
        # 分区分档约束：与 statistical.spatial / clamp_number 同一套先验
        # （Hypergeom(80,10,20)：P(单区=0)=4.58%、P(≥6)=1.32%、P(≥7)=0.18%）。
        # 原实现允许单区吃掉 10/20 个号、和值只有 419（期望 810），结构上不成立。
        from kl8pred.methods.statistical import _capacity
        return _capacity(base, cap=int(self.params.get("zone_cap", 6)),
                         floor=int(self.params.get("zone_floor", 1)))


# ---------------------------------------------------------------------------
# 3. 参数拟合（只在训练段上做，结果冻结进 DEFAULT_*）
# ---------------------------------------------------------------------------
def _auc(scores: np.ndarray, actual: np.ndarray) -> float:
    pos = scores[actual > 0]
    neg = scores[actual <= 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def _hits(order: np.ndarray, actual: np.ndarray, k: int = DRAW_SIZE) -> int:
    return int(np.intersect1d(order[:k], np.flatnonzero(actual > 0)).size)


def fit_params(hist, upto_end: int, verbose: bool = False) -> dict:
    """在 [0, upto_end) 上估计全部参数；返回 {"mr": {...}, "ws": {...}}。

    做法：
      * 把训练段再切两半：前半 [0, half) 当"估计集"，后半 [half, upto_end) 当
        "选参集"，用来选 n0（对数损失）与 (cold_window, lam)（选参集 AUC）。
      * Fisher 权重在整段训练段的逐期模块矩阵上解析求 w=Σ⁻¹Δμ。
    """
    mask = np.asarray(hist.mask[:upto_end], dtype=np.float64)
    n = mask.shape[0]
    half = n // 2
    est, sel = mask[:half], mask[half:]
    lo = max(60, est.shape[0] // 2)          # 估计集内部再留一段预热

    # --- n0：用"估计集"建表，在"选参集"上算对数损失 ---
    best_n0, best_ll = 40.0, np.inf
    for n0 in (10.0, 40.0, 160.0, 640.0):
        ll, cnt = 0.0, 0
        for t in range(half, n, 7):          # 每 7 期取一个评估点，省时
            if t - lo < 60:
                continue
            p = _hazard_table(mask[lo:t], n0)
            p = np.clip(p, 1e-6, 1 - 1e-6)
            ll += float(-(sel[t - half] * np.log(p) + (1 - sel[t - half]) * np.log(1 - p)).sum())
            cnt += NUM_BALLS
        if cnt and ll / cnt < best_ll:
            best_n0, best_ll = n0, ll / cnt

    # --- (cold_window, lam)：在选参集上直接看 AUC ---
    grid_w = (30, 60, 100, 200)
    grid_l = (0.0, 0.25, 0.5, 1.0)
    aucs = np.zeros((len(grid_w), len(grid_l)))
    for iw, w in enumerate(grid_w):
        A, R = [], []
        for t in range(half, n):
            rr = dict(DEFAULT_MR, n0=best_n0, cold_window=w)
            m = _as_method(MeanReversionV2, rr)
            a, res = m.signals(hist, t)
            A.append(a); R.append(res)
        A = np.asarray(A); R = np.asarray(R)
        act = sel > 0
        for il, lam in enumerate(grid_l):
            S = A + lam * R
            aucs[iw, il] = float(np.mean([_auc(S[i], act[i]) for i in range(S.shape[0])]))
    iw, il = np.unravel_index(int(np.argmax(aucs)), aucs.shape)
    best_w, best_lam = grid_w[iw], grid_l[il]

    # --- Fisher 权重：整段训练段逐期模块矩阵 ---
    m = _as_method(WeightedScoreV2, dict(DEFAULT_WS, n0=best_n0))
    Z, Y = [], []
    for t in range(max(60, n // 4), n):
        Z.append(m.modules(hist, t)); Y.append(mask[t])
    Z = np.stack(Z)                                            # (T, 5, 80)
    T_ = Z.shape[0]
    X = np.transpose(Z, (0, 2, 1)).reshape(-1, len(WeightedScoreV2.MODULES))   # (T*80, 5)
    yy = np.asarray(Y).reshape(-1) > 0
    dmu = X[yy].mean(axis=0) - X[~yy].mean(axis=0)
    cov = np.cov(X[yy], rowvar=False) * yy.mean() + np.cov(X[~yy], rowvar=False) * (~yy).mean()
    w = np.linalg.pinv(cov + 1e-9 * np.eye(len(dmu))) @ dmu
    w = w / max(np.abs(w).sum(), 1e-12)

    out = {
        "mr": {"n0": float(best_n0), "cold_window": float(best_w), "lam": float(best_lam)},
        "ws": {"n0": float(best_n0), "half_life": 20.0, "lookback": 300.0,
               "prime_window": 50.0, "zone_window": 30.0,
               **{f"w_{k}": float(v) for k, v in zip(WeightedScoreV2.MODULES, w)}},
        "diag": {"n0_logloss": float(best_ll), "mr_auc_grid": aucs.tolist(),
                 "fisher_dmu": dmu.tolist(), "fisher_w": w.tolist()},
    }
    if verbose:
        print(f"[fit] n0={best_n0:g} logloss={best_ll:.5f} cold_window={best_w} lam={best_lam}")
        print(f"[fit] 选参集 AUC 最好={aucs.max():.4f} 最差={aucs.min():.4f} 全网格均值={aucs.mean():.4f}")
        print(f"[fit] Δμ={np.round(dmu, 4).tolist()}")
        print(f"[fit] Fisher w={np.round(w, 4).tolist()}")
    return out


def _as_method(cls, params: dict):
    return cls(**params)
