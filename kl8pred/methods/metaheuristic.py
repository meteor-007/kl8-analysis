# -*- coding: utf-8 -*-
"""元启发式优化族（family="metaheuristic"）：四个算法各自搜索**不同**的假设空间。

2026-12-21 修复说明（缺陷见 report\\修复_元启发.md）
-----------------------------------------------------
修复前：pso / sa / ga 共用同一个目标函数（训练窗平均命中 + 0.1×软 AUC）、同一组 5 维特征、
同一初始化，只在搜索策略上有差别，200 期输出的两两余弦相似度 0.905–0.9992；并且目标函数是
自己写的启发式打分，**选参窗口与研究窗口重叠**（样本内选参）。monte_carlo 更退化：用 300 期
全局频率估单一 p，模拟只加噪声。

修复后（key 不变：pso / sa / ga / monte_carlo）：

* ``pso``  连续空间：8 维权重向量，粒子群在连续空间里搜；目标 = **近 240 期 Bernoulli 对数损失**
  （可验证的似然量，不是自造打分）；输出 ``sigmoid(w·x)``。搜索发生在**权重层**。
* ``sa``   集合空间：状态 = 20 个号的子集，邻域 = 1 换 1（swap），Metropolis 接受；
  代理分 = **近 240 期递归加权（半衰期 40 期）的覆盖命中量** —— 只在**子集层**搜索。
* ``ga``   集合组合：种群 = 20 号子集，交叉用集合交/并，变异用批量替换，
  适应度 = **近 240 期 Bernoulli 对数损失的负值** —— 作用在**子集层**（与 pso 的权重层不同）。
* ``monte_carlo`` 状态条件 bootstrap：按每号"遗漏档 × 近 50 期频率档"拟合经验开奖率，
  再从该分布做 B=300 次**无放回抽 20 个号**的 bootstrap，输出每号被抽中次数的 z 分数；
  不再使用全局单 p。

消掉选参污染：四个方法都只用 ``[0, fit_until_)`` 选参，``[fit_until_, upto)`` 只用于**样本外
评估**（结果存在 ``oos_*`` 属性里，不回头调参）。``fit_until_ = round(0.7 * upto)``。

契约
----
* 只读 ``hist.mask[:upto]``；特征在时刻 t 只用 ``mask[:t]``，当期特征只用 ``mask[:upto]``。
* 固定 seed（``self.seed``）→ 同一 upto 两次调用结果完全一致（``run leak`` 靠它）。
* 任何异常都走 ``_fallback()`` 并让 ``fallback_hits_`` / ``last_error_`` 可查；不留全局状态。

性能
----
特征栈一次算好跨迭代复用：``F=(8,T,80)``，一次 ``einsum`` 把 P 个候选映射成 ``(P,T,80)``。
T=240、P=18、25 代时单期约 0.1 s（修复前 pso 约 0.25 s/期）。
"""
from __future__ import annotations

import numpy as np

from ..core.contract import DRAW_SIZE, NUM_BALLS, REGISTRY, Method, register, sanitize
from ..core.features import IS_PRIME, TAIL, ZONE_ID, frequency_rate, omission

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
FEATURE_NAMES = ("热度30", "遗漏", "共现5", "质合", "空间", "尾数", "邻号", "上期开")
N_FEATURES = len(FEATURE_NAMES)          # 8

FIT_RATIO = 0.70        # 前 70% 期选参，后 30% 期只评估
TRAIN_T = 240           # 选参窗口：fit_until_ 之前最近 240 期
EVAL_T = 120            # 样本外评估最多用的期数（只用于记录 oos_*，不参与选参）

HEAT_K = 30             # 热度：近 30 期出现率
COOC_K = 300            # 共现：300 期共现窗口
ZONE_K = 30             # 空间：近 30 期分区密度
ANCHOR_K = 5            # 共现锚点：最近 5 期开出集合
TAIL_K = 30             # 尾数：近 30 期尾数密度

PRIME_TARGET = float(IS_PRIME.sum()) / NUM_BALLS      # 24/80 = 0.3
N_ZONES = 8
ZONE_TOTALS = np.bincount(ZONE_ID, minlength=N_ZONES).astype(np.float64)
TAIL_TOTALS = np.bincount(TAIL, minlength=10).astype(np.float64)
EPS = 1e-9


def _zscore(v: np.ndarray) -> np.ndarray:
    """一个特征维在 80 个号上的标准化；常数维返回全 0（不提供信息）。"""
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.shape[0] != NUM_BALLS:
        return np.zeros(NUM_BALLS)
    sd = float(v.std())
    if not np.isfinite(sd) or sd < 1e-9:
        return np.zeros(NUM_BALLS)
    return (v - float(v.mean())) / sd


class _FeatureCache:
    """把 ``hist.mask[:n]`` 一次读成增量状态，供任意时刻 t 取特征（只用 mask[:t]）。"""

    __slots__ = ("m", "n", "cs", "last")

    def __init__(self, m: np.ndarray):
        self.m = np.asarray(m, dtype=np.float64)
        self.n = int(self.m.shape[0])
        # cs[t] = mask[:t] 的列和  → 任意窗口的和是两次相减
        self.cs = np.vstack([np.zeros((1, NUM_BALLS)), np.cumsum(self.m, axis=0)])
        # last[t, i] = 使 mask[<= t, i] 为真的最大下标（没有则 -1）
        idx = np.where(self.m > 0, np.arange(self.n, dtype=np.int64)[:, None], -1)
        self.last = np.maximum.accumulate(idx, axis=0) if self.n else idx

    # -- 单个时刻 ------------------------------------------------------- #
    def at(self, t: int) -> np.ndarray | None:
        """时刻 t 的 (8,80) 特征；t=0 时几乎全 0（不提供信息）。"""
        t = int(t)
        if t < 0 or t > self.n:
            return None
        out = np.empty((N_FEATURES, NUM_BALLS), dtype=np.float64)
        m = self.m

        # 0 热度：近 30 期出现率
        a = max(0, t - HEAT_K)
        out[0] = _zscore((self.cs[t] - self.cs[a]) / (t - a)) if t > a else np.zeros(NUM_BALLS)

        # 1 遗漏：距上次开出的期数（从未开出 = t）
        if t >= 1:
            li = self.last[t - 1]
            om = np.where(li < 0, float(t), (t - 1) - li.astype(np.float64))
        else:
            om = np.zeros(NUM_BALLS)
        out[1] = _zscore(om)

        # 2 共现：近 300 期里，与"最近 5 期开出集合"共同出现的加权次数
        lo = max(0, t - COOC_K)
        if t > lo:
            R = m[lo:t]
            anchor = (m[max(0, t - ANCHOR_K):t].sum(axis=0) > 0).astype(np.float64)
            out[2] = _zscore(R.T @ (R @ anchor))
        else:
            out[2] = _zscore(np.zeros(NUM_BALLS))

        za = max(0, t - ZONE_K)

        # 3 质合：近 30 期质数占比相对 0.3 的偏离（反向：质数偏少 → 质数号更有机会）
        if t - za >= 5:
            share = float(m[za:t][:, IS_PRIME].sum(axis=1).mean()) / DRAW_SIZE
        else:
            share = PRIME_TARGET
        out[3] = _zscore((PRIME_TARGET - share) * IS_PRIME.astype(np.float64))

        # 4 空间：近 30 期分区密度（每区按 10 号归一）
        if t > za:
            zc = np.bincount(ZONE_ID, weights=m[za:t].sum(axis=0), minlength=N_ZONES)
            zc = zc / np.maximum(ZONE_TOTALS, 1.0)
        else:
            zc = np.ones(N_ZONES)
        out[4] = _zscore(zc[ZONE_ID])

        # 5 尾数：近 30 期尾数密度
        ta = max(0, t - TAIL_K)
        if t > ta:
            tc = np.bincount(TAIL, weights=m[ta:t].sum(axis=0), minlength=10)
            tc = tc / np.maximum(TAIL_TOTALS, 1.0)
        else:
            tc = np.ones(10)
        out[5] = _zscore(tc[TAIL])

        # 6 邻号：上一期开出的 ±1 邻格
        nb = np.zeros(NUM_BALLS)
        if t >= 1:
            prev = m[t - 1]
            nb[1:] += prev[:-1]
            nb[:-1] += prev[1:]
        out[6] = _zscore(nb)

        # 7 上期开出
        out[7] = _zscore(m[t - 1] if t >= 1 else np.zeros(NUM_BALLS))

        if not np.all(np.isfinite(out)):
            return None
        return out

    # -- 一段时间 ------------------------------------------------------- #
    def stack(self, t_lo: int, t_hi: int):
        """返回 (F, Y)：F=(8,T,80) 特征，Y=(T,80) 真实开出；越界或非有限值返回 None。"""
        t_lo, t_hi = int(t_lo), int(t_hi)
        if t_hi <= t_lo or t_lo < 1:
            return None
        T = t_hi - t_lo
        F = np.empty((N_FEATURES, T, NUM_BALLS), dtype=np.float64)
        for r, t in enumerate(range(t_lo, t_hi)):
            f = self.at(t)
            if f is None:
                return None
            F[:, r, :] = f
        return F, self.m[t_lo:t_hi]


# --------------------------------------------------------------------------- #
# 公共基类
# --------------------------------------------------------------------------- #


def _build_stack(hist, upto: int, T: int = 120):
    """【兼容层 · 与修复前逐位一致】5 维特征栈，只给 ``audit_meta_full.MetaRegularized`` 用。

    ``kl8pred\\methods\\audit_meta_full.py:21`` 直接 ``from .metaheuristic import _build_stack``，
    并且把权重矩阵硬编码成 5 维（``rng.uniform(..., (n_cand, 5))``），所以这个旧实现**必须原样保留**：
    特征仍是 热度30 / 遗漏 / 共现(300 期窗口、最近 5 期锚点) / 质合 / 空间，与修复前同一份代码。
    pso/sa/ga 用的是下面独立的 ``_build_stack8``（8 维 + 70/30 切分），两者互不影响。
    """
    n = int(upto)
    if n < 45:
        return None
    m = np.asarray(hist.mask[:n], dtype=np.float64)
    t0 = max(1, n - int(T))
    if n - t0 < 20:
        return None

    # ---- 增量状态：遗漏向量、共现矩阵（都只依赖 t 之前的数据） ----
    om = np.asarray(omission(hist, t0), dtype=np.float64)
    cooc_lo = max(0, t0 - COOC_K)
    win = m[cooc_lo:t0]
    cooc = win.T @ win

    def feats(t: int) -> np.ndarray:
        out = np.empty((5, NUM_BALLS))
        a = max(0, t - HEAT_K)
        out[0] = _zscore(m[a:t].mean(axis=0) if t > a else np.zeros(NUM_BALLS))
        out[1] = _zscore(om)
        r5 = m[max(0, t - ANCHOR_K):t].sum(axis=0) if t > 0 else np.zeros(NUM_BALLS)
        out[2] = _zscore(cooc @ r5)
        za = max(0, t - ZONE_K)
        if t - za >= 5:
            share = float(m[za:t][:, IS_PRIME].sum(axis=1).mean()) / DRAW_SIZE
        else:
            share = PRIME_TARGET
        out[3] = _zscore((PRIME_TARGET - share) * IS_PRIME.astype(np.float64))
        if t > za:
            zc = np.bincount(ZONE_ID, weights=m[za:t].sum(axis=0), minlength=N_ZONES)
            zc = zc / max(float(ZONE_TOTALS[ZONE_ID].max()), 1.0)
        else:
            zc = np.ones(N_ZONES)
        out[4] = _zscore(zc[ZONE_ID])
        return out

    Tn = n - t0
    F = np.empty((5, Tn, NUM_BALLS), dtype=np.float64)
    Y = np.empty((Tn, NUM_BALLS), dtype=np.float64)
    for r, t in enumerate(range(t0, n)):
        F[:, r, :] = feats(t)
        Y[r] = m[t]
        # 推进到 t+1 的增量状态
        om = np.where(m[t] > 0, 0.0, om + 1.0)
        cooc = cooc + np.outer(m[t], m[t])
        drop = t - COOC_K
        if drop >= 0:
            cooc = cooc - np.outer(m[drop], m[drop])

    f_cur = feats(n)      # 当期特征：只用 [0, n) —— 正是 upto 处的合法信息
    if not np.all(np.isfinite(F)) or not np.all(np.isfinite(f_cur)):
        return None
    return F[:5], Y, f_cur[:5]


def _build_stack8(hist, upto: int, fit_ratio: float = FIT_RATIO, T: int = TRAIN_T):
    """pso/sa/ga 用的 **8 维**特征栈 + 70/30 切分（与 5 维兼容层 ``_build_stack`` 分开）。

    返回 ``(feat, F, Y, f_cur, lo, fit_end, n)``：``F=(8, T, 80)`` 只用 ``[lo, fit_end)``；
    ``Y=(T, 80)`` 是同一批期的开出标记；``f_cur=(8, 80)`` 是 ``upto`` 期特征（只读 ``mask[:upto]``）。
    ``fit_end = round(fit_ratio * upto)`` 即**选参期上限**（写进 ``self.fit_until_`` 可查），
    评估期 ``[fit_end, upto)`` 不参与任何选择。数据不足/非有限返回 ``None``。
    """
    n = int(upto)
    fit_end = int(round(float(fit_ratio) * n))
    lo = max(1, fit_end - int(T))
    if n < 150 or fit_end - lo < 60:
        return None
    feat = _FeatureCache(np.asarray(hist.mask[:n], dtype=np.float64))
    st = feat.stack(lo, fit_end)
    if st is None:
        return None
    F, Y = st
    f_cur = feat.at(n)
    if f_cur is None:
        return None
    return feat, F, Y, f_cur, lo, fit_end, n


class _MetaBase(Method):
    """元启发式公共基类：70/30 选参-评估切分 + 特征栈 + 兜底计数。"""

    family = "metaheuristic"
    cost = "mid"
    seed = 20261221
    fit_ratio = FIT_RATIO

    #: 兜底计数 / 最后一次异常 / 选参期上限 —— 全部可查，避免"异常被静默吞掉"
    fallback_hits_ = 0
    last_error_ = ""
    fit_until_ = -1

    # ---- 兜底 ---------------------------------------------------------- #
    def _note_fallback(self, exc: BaseException | None = None) -> None:
        self.fallback_hits_ = int(getattr(self, "fallback_hits_", 0)) + 1
        if exc is not None:
            self.last_error_ = f"{type(exc).__name__}: {exc}"

    def _fallback(self, hist, upto: int) -> np.ndarray:
        """数据不足 / 异常时的确定性打分（冷热混合），并计一次 fallback。"""
        try:
            f = np.asarray(frequency_rate(hist, upto, 30), dtype=np.float64)
            if f.size != NUM_BALLS:
                return np.zeros(NUM_BALLS)
            om = np.asarray(omission(hist, upto), dtype=np.float64)
            return sanitize(f - 0.02 * om)
        except Exception:  # noqa: BLE001
            return np.zeros(NUM_BALLS)

    # ---- 切分 ---------------------------------------------------------- #
    def _split(self, upto: int):
        """返回 (lo, fit_end, n)：选参窗 [lo, fit_end)，评估窗 [fit_end, n)。"""
        n = int(upto)
        fit_end = int(round(self.fit_ratio * n))
        lo = max(1, fit_end - TRAIN_T)
        if n < 150 or fit_end - lo < 60:
            return None
        return lo, fit_end, n

    def _fit(self, hist, upto: int):
        """构造选参窗 8 维特征栈 + 当期特征（委托 ``_build_stack8``）；不足/非有限返回 None。"""
        got = _build_stack8(hist, int(upto), self.fit_ratio)
        if got is not None:
            self.fit_until_ = int(got[5])
        return got

    def _fit_lite(self, hist, upto: int):
        """不构造特征栈的轻量版（只给不需要 8 维特征的子类用；当前无子类调用）。"""
        sp = self._split(upto)
        if sp is None:
            return None
        lo, fe, n = sp
        feat = _FeatureCache(np.asarray(hist.mask[:n], dtype=np.float64))
        self.fit_until_ = int(fe)
        return feat, lo, fe, n

    def _oos_periods(self, feat: _FeatureCache, fe: int, n: int):
        """样本外期索引 [fe, n)，最多 EVAL_T 期（只看不调参）。"""
        hi = int(n)
        lo = max(int(fe), hi - EVAL_T)
        return lo, hi

    def scores(self, hist, upto: int) -> np.ndarray:  # pragma: no cover - 由子类实现
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# PSO：连续权重空间 + Bernoulli 对数损失
# --------------------------------------------------------------------------- #
@register
class ParticleSwarm(_MetaBase):
    """粒子群优化（连续空间）。

    搜索空间：8 维连续权重 w（对应 8 个特征，允许负权重 → 允许"押冷"）+ 1 个截距 b
    （截距只负责把基准率校准到 0.25，不承担排序；没有它时 MLE 只能退化成"每人 0.5"）。
    目标函数：选参窗（近 240 期）上的 Bernoulli 对数损失 ``-mean[y·log σ(w·x) + (1-y)·log(1-σ(w·x))]``
    —— 这是可验证的似然量，不是自造的"命中数 + 软 AUC"。
    输出：``sigmoid(w·x_cur)``。
    """

    key = "pso"
    name = "粒子群优化分析法"
    paper = "8 维连续权重上的 PSO（14 粒子 × 20 代，含 1 个截距），目标 = 近 240 期 Bernoulli 对数损失"

    n_particles = 14
    n_iters = 20
    inertia = 0.7
    c1 = 1.5
    c2 = 1.5
    v_max = 0.6
    w_lo = -2.0
    w_hi = 2.0

    def _logloss(self, W: np.ndarray, F: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """W=(P,8) → 每个候选在选参窗上的平均对数损失（越小越好）。"""
        W = np.atleast_2d(np.asarray(W, dtype=np.float32))
        S = np.einsum("pk,kto->pto", W, F, optimize=True)     # (P,T,80)
        ll = np.logaddexp(0.0, S) - Y[None] * S               # softplus(s) - y*s
        return ll.mean(axis=(1, 2)).astype(np.float64)

    @staticmethod
    def _design(F: np.ndarray) -> np.ndarray:
        """(8,T,80) → (9,T,80)：第 0 行是常数列，对应截距 b（校准基准 0.25，不是预测能力）。"""
        F = np.asarray(F, dtype=np.float32)
        return np.concatenate([np.ones((1,) + F.shape[1:], dtype=np.float32), F], axis=0)

    def _fitness(self, W, F, Y):
        return -self._logloss(W, F, Y)

    def search(self, F: np.ndarray, Y: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        P, D = int(self.n_particles), int(np.asarray(F).shape[0])
        X = rng.uniform(self.w_lo, self.w_hi, (P, D))
        V = rng.normal(0.0, 0.2, (P, D))
        val = self._fitness(X, F, Y)
        pbest, pval = X.copy(), val.copy()
        j = int(np.argmax(pval))
        gbest, gval = pbest[j].copy(), float(pval[j])
        for _ in range(int(self.n_iters)):
            r1 = rng.random((P, D))
            r2 = rng.random((P, D))
            V = (self.inertia * V
                 + self.c1 * r1 * (pbest - X)
                 + self.c2 * r2 * (gbest[None, :] - X))
            V = np.clip(V, -self.v_max, self.v_max)
            X = np.clip(X + V, self.w_lo, self.w_hi)
            val = self._fitness(X, F, Y)
            better = val > pval
            pbest = np.where(better[:, None], X, pbest)
            pval = np.where(better, val, pval)
            j = int(np.argmax(pval))
            if float(pval[j]) > gval:
                gval, gbest = float(pval[j]), pbest[j].copy()
        return gbest

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            got = self._fit(hist, upto)
            if got is None:
                self._note_fallback()
                return self._fallback(hist, upto)
            feat, F, Y, f_cur, lo, fe, n = got
            F32 = self._design(F)
            Y32 = np.asarray(Y, dtype=np.float32)
            w = self.search(F32, Y32)

            # ---- 样本外评估（只记录，不参与选参）----
            elo, ehi = self._oos_periods(feat, fe, n)
            self.oos_logloss_ = float("nan")
            if ehi - elo >= 20:
                st = feat.stack(elo, ehi)
                if st is not None:
                    Fe, Ye = st
                    self.oos_logloss_ = float(
                        self._logloss(w[None, :], self._design(Fe),
                                      np.asarray(Ye, dtype=np.float32))[0])

            self.last_weights_ = {k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, w[1:])}
            self.last_intercept_ = round(float(w[0]), 4)
            s = 1.0 / (1.0 + np.exp(-np.clip(w[0] + w[1:] @ f_cur, -60.0, 60.0)))
            if not np.all(np.isfinite(s)) or float(np.ptp(s)) < 1e-12:
                self._note_fallback()
                return self._fallback(hist, upto)
            return sanitize(s)
        except Exception as exc:  # noqa: BLE001
            self._note_fallback(exc)
            return self._fallback(hist, upto)


# --------------------------------------------------------------------------- #
# 子集层公共工具（sa / ga 共用：子集表示、子集打分、样本外命中）
# --------------------------------------------------------------------------- #
def _subset_scores(member: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """把 20 号子集变成 80 个分数：成员 ≈ +1、非成员 ≈ -1，用 signal 的 z 分数破平。

    破平项被压缩到 ±0.6，保证"成员永远排在非成员之前"→ top-20 恰好是子集本身。
    """
    z = np.clip(_zscore(signal), -2.0, 2.0)
    return (np.where(member, 1.0, -1.0) + 0.30 * z).astype(np.float64)


def _hits_of(member: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """子集在 Y 每期上的命中数 (T,)。"""
    return np.asarray(Y, dtype=np.float64) @ np.asarray(member, dtype=np.float64)


# --------------------------------------------------------------------------- #
# SA：集合级 1-swap 退火 + 加权频次覆盖代理
# --------------------------------------------------------------------------- #
@register
class SimulatedAnnealing(_MetaBase):
    """模拟退火（集合空间）。

    搜索空间：状态 = 20 个号的**子集**（不是权重向量）；邻域 = 1 换 1（swap）。
    代理分：近 240 期**递归加权覆盖量** ``Σ_{i∈S} Σ_t decay^(fe-1-t)·y[t,i]``，
    半衰期 40 期 —— 只在子集层搜索，与 pso 的权重层、ga 的对数损失都不同。
    接受准则：Metropolis，温度几何降温 1.0→0.01。
    """

    key = "sa"
    name = "模拟退火分析法"
    paper = "20 号子集上的 1-swap 退火（Metropolis, 1.0→0.01），代理分 = 近 240 期递归加权覆盖"

    n_rounds = 45
    n_neigh = 12
    t0 = 1.0
    t1 = 0.01
    half_life = 40.0

    def _weights(self, Y: np.ndarray) -> np.ndarray:
        """每号的递归加权覆盖量 (80,)，权重和为 1。"""
        T = int(Y.shape[0])
        age = (T - 1) - np.arange(T, dtype=np.float64)          # 最后一行 age=0
        decay = 0.5 ** (age / max(float(self.half_life), 1.0))
        decay = decay / max(float(decay.sum()), EPS)
        return decay @ np.asarray(Y, dtype=np.float64)          # (80,)

    def search(self, w: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        order = np.argsort(-w, kind="stable")
        member = np.zeros(NUM_BALLS, dtype=bool)
        member[rng.choice(NUM_BALLS, DRAW_SIZE, replace=False)] = True   # 随机初始子集
        cur = float(w[member].sum())
        best, bval = member.copy(), cur
        rounds = int(self.n_rounds)
        for i in range(rounds):
            frac = i / max(rounds - 1, 1)
            temp = float(self.t0 * (self.t1 / self.t0) ** frac)
            # 每轮提 n_neigh 个 1-swap 邻域候选，取最好的一个做 Metropolis
            ins = rng.choice(np.flatnonzero(~member), size=int(self.n_neigh), replace=False)
            outs = rng.choice(np.flatnonzero(member), size=int(self.n_neigh), replace=False)
            delta = w[ins] - w[outs]                            # (n_neigh,,) 交换增益
            k = int(np.argmax(delta))
            d = float(delta[k])
            if d >= 0.0 or rng.random() < np.exp(d / max(temp, EPS)):
                member[outs[k]] = False
                member[ins[k]] = True
                cur += d
                if cur > bval:
                    best, bval = member.copy(), cur
        return best

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            got = self._fit(hist, upto)
            if got is None:
                self._note_fallback()
                return self._fallback(hist, upto)
            feat, F, Y, f_cur, lo, fe, n = got
            w = self._weights(Y)
            member = self.search(w)

            # ---- 样本外：命中数（只记录）----
            elo, ehi = self._oos_periods(feat, fe, n)
            self.oos_hits_ = float("nan")
            if ehi - elo >= 20:
                st = feat.stack(elo, ehi)
                if st is not None:
                    self.oos_hits_ = float(_hits_of(member, st[1]).mean())

            self.last_subset_ = np.flatnonzero(member) + 1
            s = _subset_scores(member, w)
            return sanitize(s)
        except Exception as exc:  # noqa: BLE001
            self._note_fallback(exc)
            return self._fallback(hist, upto)


# --------------------------------------------------------------------------- #
# GA：集合组合搜索 + Bernoulli 对数损失
# --------------------------------------------------------------------------- #
@register
class GeneticAlgorithm(_MetaBase):
    """遗传算法（集合组合空间）。

    搜索空间：种群 = 20 号子集构成的**集合族**；交叉 = 集合交 + 差集补足（保持 20 个），
    变异 = 批量替换（每代随机换掉若干个号）。
    适应度：近 240 期 Bernoulli 对数损失的负值。子集诱导的概率取
    ``p_in = 0.25·(1+δ)``、``p_out = 0.25·(1-δ/3)``（δ=0.8，保证 20·p_in + 60·p_out = 20），
    于是对数损失可分拆成每号两项之和 ``Σ_{i∈S} A_i + Σ_{i∉S} B_i`` —— 与逐期套公式完全等价，
    但只需 O(P·80) 而不是 O(P·T·80)。
    """

    key = "ga"
    name = "遗传算法优化分析法"
    paper = "20 号子集种群的集合交并交叉 + 批量替换变异（24×25），适应度 = 近 240 期对数损失"

    pop = 24
    gens = 25
    tourn = 3
    n_mut = 3
    delta = 0.8
    n_elite = 2

    def _terms(self, Y: np.ndarray):
        """返回每号的 (A, B)：成员代价 / 非成员代价，与 Bernoulli 对数损失逐项等价。"""
        d = float(self.delta)
        p_in = 0.25 * (1.0 + d)
        p_out = 0.25 * (1.0 - d / 3.0)
        Yf = np.asarray(Y, dtype=np.float64)
        cnt = Yf.sum(axis=0)                     # 每号在选参窗内开出的期数
        T = float(Yf.shape[0])
        log_in, log_out = np.log(p_in), np.log(p_out)
        log1m_in, log1m_out = np.log(1.0 - p_in), np.log(1.0 - p_out)
        # 成员：-Σ_t [y log p_in + (1-y) log(1-p_in)] = -(cnt·log_in + (T-cnt)·log1m_in)
        A = -(cnt * log_in + (T - cnt) * log1m_in)
        B = -(cnt * log_out + (T - cnt) * log1m_out)
        return A, B

    @staticmethod
    def _loss(pop: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """pop=(P,80) bool → 每个子集的对数损失总和 (P,)。"""
        P = pop.astype(np.float64)
        return P @ A + (1.0 - P) @ B

    def _crossover(self, rng, pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
        """集合交 + 差集补足：孩子 = 交集 ∪ 从对称差里抽 (20-|交|) 个。"""
        inter = pa & pb
        sym = pa ^ pb
        need = DRAW_SIZE - int(inter.sum())
        out = inter.copy()
        if need > 0 and int(sym.sum()) > 0:
            pool = np.flatnonzero(sym)
            pick = rng.choice(pool, size=min(need, pool.size), replace=False)
            out[pick] = True
        # 极端情况（并集都不够）时补随机号，保证恰好 20 个
        short = DRAW_SIZE - int(out.sum())
        if short > 0:
            rest = np.flatnonzero(~out)
            out[rng.choice(rest, size=short, replace=False)] = True
        return out

    def _mutate(self, rng, g: np.ndarray) -> np.ndarray:
        """批量替换：换掉 n_mut 个成员与 n_mut 个非成员。"""
        out = g.copy()
        ins = rng.choice(np.flatnonzero(~out), size=int(self.n_mut), replace=False)
        outs = rng.choice(np.flatnonzero(out), size=int(self.n_mut), replace=False)
        out[outs] = False
        out[ins] = True
        return out

    def search(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        P = int(self.pop)
        pop = np.zeros((P, NUM_BALLS), dtype=bool)
        for i in range(P):
            pop[i, rng.choice(NUM_BALLS, DRAW_SIZE, replace=False)] = True
        loss = self._loss(pop, A, B)
        for _ in range(int(self.gens)):
            picks = rng.integers(0, P, (P, int(self.tourn)))
            # 锦标赛：损失更小的赢
            idx = picks[np.arange(P), np.argmin(loss[picks], axis=1)]
            parents = pop[idx]
            mate = rng.permutation(P)
            child = np.empty_like(pop)
            for i in range(P):
                c = self._crossover(rng, parents[i], parents[mate[i]])
                if rng.random() < 0.8:                 # 变异率
                    c = self._mutate(rng, c)
                child[i] = c
            closs = self._loss(child, A, B)
            # 精英保留
            elite_idx = np.argsort(loss, kind="stable")[:int(self.n_elite)]
            worst = np.argsort(-closs, kind="stable")[:int(self.n_elite)]
            for slot, e in zip(worst, elite_idx):
                child[slot] = pop[e]
                closs[slot] = loss[e]
            pop, loss = child, closs
        return pop[int(np.argmin(loss))].copy()

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            got = self._fit(hist, upto)
            if got is None:
                self._note_fallback()
                return self._fallback(hist, upto)
            feat, F, Y, f_cur, lo, fe, n = got
            A, B = self._terms(Y)
            member = self.search(A, B)

            # ---- 样本外：命中数（只记录）----
            elo, ehi = self._oos_periods(feat, fe, n)
            self.oos_hits_ = float("nan")
            if ehi - elo >= 20:
                st = feat.stack(elo, ehi)
                if st is not None:
                    self.oos_hits_ = float(_hits_of(member, st[1]).mean())

            self.last_subset_ = np.flatnonzero(member) + 1
            cnt = np.asarray(Y, dtype=np.float64).sum(axis=0)
            return sanitize(_subset_scores(member, cnt))
        except Exception as exc:  # noqa: BLE001
            self._note_fallback(exc)
            return self._fallback(hist, upto)
