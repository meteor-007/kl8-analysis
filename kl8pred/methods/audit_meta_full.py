# -*- coding: utf-8 -*-
"""元启发式 / 蒙特卡洛家族的完整版（审计用，暂未登记进 methods_loader.MODULES）。

key
---
* ``mc_v2``            蒙特卡洛**条件重采样**版：按「当前遗漏状态」分桶估计条件开出率，
                       桶内做 Bernoulli bootstrap 得到每次模拟的概率，再用 Gumbel-top-k
                       抽 20 个号，统计入选频率。不再假设所有号固定 0.25。
* ``meta_regularized`` 元启发式**正则化**版：目标 = 训练段命中 + 0.1×软 AUC - λ‖w‖²，
                       训练窗口内部按时间 70/30 切分，λ 只在后 30% 上选，
                       再把选中的 w 回代打分（不触碰 upto 及之后的数据）。

两者都遵守契约：只读 ``hist.mask[:upto]``，只实现 ``scores``，固定 seed 可复现。
"""
from __future__ import annotations

import numpy as np

from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, register, sanitize
from ..core.features import frequency_rate, omission
from .metaheuristic import _build_stack

# --------------------------------------------------------------------------- #
# mc_v2：条件重采样蒙特卡洛
# --------------------------------------------------------------------------- #
OM_BINS = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 13.0, 20.0])
N_BUCKETS = OM_BINS.size + 1          # 0..8


def _omission_matrix(m: np.ndarray) -> np.ndarray:
    """om[t, j] = 第 t 期开奖**之前**号 j 的遗漏期数（只用 <t 的行）。"""
    T = m.shape[0]
    idx = np.where(m > 0, np.arange(T, dtype=np.float64)[:, None], -1.0)
    last = np.maximum.accumulate(idx, axis=0)
    last_prev = np.vstack([np.full((1, NUM_BALLS), -1.0), last[:-1]])
    return np.maximum(np.arange(T, dtype=np.float64)[:, None] - 1.0 - last_prev, 0.0)


@register
class MonteCarloConditional(Method):
    """按当前遗漏状态分桶的条件开出率 + 桶内 bootstrap + Gumbel-top-k 抽样。

    与旧 ``monte_carlo`` 的差别：旧版用 300 期经验频率（≈常数先验）做 2000 次同一
    分布的模拟，模拟只增加噪声、排序等价于频率排序；本版把「号 j 当前遗漏 b 期」
    这一条件状态下的历史开出率作为概率，并对每个 (号, 桶) 的 Bernoulli 样本做
    非参数 bootstrap，使每次模拟的概率向量都不同。
    """

    key = "mc_v2"
    name = "蒙特卡洛条件重采样（完整版）"
    family = "statistical"
    cost = "mid"
    paper = "遗漏状态分桶条件开出率 + 桶内 Bernoulli bootstrap + Gumbel-top-k 抽样"

    sims = 1200
    lookback = 800
    kappa = 25.0
    seed = 20261221

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            n = int(upto)
            if n < 150:
                return sanitize(frequency_rate(hist, n, min(max(n, 1), 100)))
            m = np.asarray(hist.mask[:n], dtype=np.float64)
            T = m.shape[0]
            om = _omission_matrix(m)
            bucket = np.digitize(om, OM_BINS)                 # (T,80) 0..8

            lo = max(0, T - int(self.lookback))
            bb = bucket[lo:T].astype(np.int64)
            yy = m[lo:T]
            flat = (np.arange(NUM_BALLS)[None, :] * N_BUCKETS + bb).ravel()
            size = NUM_BALLS * N_BUCKETS
            cnt = np.bincount(flat, minlength=size).reshape(NUM_BALLS, N_BUCKETS).astype(np.float64)
            hit = np.bincount(flat, weights=yy.ravel(), minlength=size).reshape(NUM_BALLS, N_BUCKETS)

            # 全局（长期）开出率，作为层级收缩的中心
            g = (m.sum(axis=0) + 4.0 * 0.25) / (T + 4.0)
            kappa = float(self.kappa)
            p = (hit + kappa * g[:, None]) / (cnt + kappa)    # (80,9) 条件概率

            last_now = np.maximum.accumulate(
                np.where(m > 0, np.arange(T, dtype=np.float64)[:, None], -1.0), axis=0)[-1]
            cur_om = np.maximum(T - 1.0 - last_now, 0.0)
            cur_b = np.digitize(cur_om, OM_BINS)              # (80,)
            cnt_cur = cnt[np.arange(NUM_BALLS), cur_b]

            rng = np.random.default_rng(self.seed + n % 97)
            sims = int(self.sims)
            boot = rng.binomial(cnt[None, :, :].astype(np.int64),
                                np.clip(p, 0.0, 1.0)[None, :, :])
            cur = np.take_along_axis(
                boot, np.broadcast_to(cur_b[None, :, None], (sims, NUM_BALLS, 1)), axis=2)[:, :, 0]
            p_sim = (cur + kappa * g[None, :]) / (cnt_cur[None, :] + kappa)   # (S,80)
            p_sim = np.clip(p_sim, 1e-9, None)

            u = rng.random((sims, NUM_BALLS))
            gumbel = -np.log(-np.log(np.clip(u, 1e-12, 1.0 - 1e-12)))
            keys = np.log(p_sim) + gumbel
            idx = np.argpartition(-keys, DRAW_SIZE, axis=1)[:, :DRAW_SIZE]
            counts = np.bincount(idx.ravel(), minlength=NUM_BALLS).astype(np.float64)
            return sanitize(counts / float(sims))
        except Exception:  # noqa: BLE001 - 契约要求不抛
            try:
                f = np.asarray(frequency_rate(hist, int(upto), 300), dtype=np.float64)
                omv = np.asarray(omission(hist, int(upto)), dtype=np.float64)
                return sanitize(f - 0.01 * omv)
            except Exception:  # noqa: BLE001
                return np.zeros(NUM_BALLS)


# --------------------------------------------------------------------------- #
# meta_regularized：L2 正则 + 时间 70/30 内部验证
# --------------------------------------------------------------------------- #
def _batch_eval(W: np.ndarray, F: np.ndarray, Y: np.ndarray):
    """W=(P,5) → (目标值, 命中均值, 软AUC均值)。批量，无 Python 循环。"""
    W = np.atleast_2d(np.asarray(W, dtype=np.float64))
    S = np.einsum("pk,kto->pto", W, F, optimize=True)
    top = np.argpartition(-S, DRAW_SIZE, axis=2)[:, :, :DRAW_SIZE]
    Yb = np.broadcast_to(Y, (W.shape[0], Y.shape[0], NUM_BALLS))
    hits = np.take_along_axis(Yb, top, axis=2).sum(axis=2)
    pos = (S * Y[None]).sum(axis=2) / float(DRAW_SIZE)
    soft = ((pos - S.mean(axis=2)) / (S.std(axis=2) + 1e-9)).mean(axis=1)
    hm = hits.mean(axis=1)
    return hm + 0.1 * soft, hm, soft


@register
class MetaRegularized(Method):
    """带 L2 正则、且只用时间前 70% 选参的元启发式权重搜索。

    * 目标：``命中 + 0.1×软AUC - λ‖w‖²``（λ 越大越把权重压向 0，抑制"600 次评估
      里挑最好"的选择偏差）。
    * 时间切分：窗口内前 70% 行用于拟合，后 30% 行只用于选 λ（不参与拟合）。
    * 搜索：480 个随机候选 + 坐标式精修（固定 seed，结果可复现）。
    """

    key = "meta_regularized"
    name = "正则化元启发式（完整版）"
    family = "metaheuristic"
    cost = "mid"
    paper = "L2 正则目标 + 训练窗内 70/30 时间切分选 λ + 坐标精修权重"

    T = 240
    n_cand = 480
    lams = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)
    seed = 20261221
    w_lo = -1.5
    w_hi = 1.5

    def _fallback(self, hist, upto: int) -> np.ndarray:
        try:
            f = np.asarray(frequency_rate(hist, upto, 30), dtype=np.float64)
            om = np.asarray(omission(hist, upto), dtype=np.float64)
            return sanitize(f - 0.02 * om)
        except Exception:  # noqa: BLE001
            return np.zeros(NUM_BALLS)

    def _fit(self, F: np.ndarray, Y: np.ndarray) -> np.ndarray:
        T = F.shape[1]
        split = int(max(40, min(T - 20, round(0.7 * T))))
        Ftr, Ytr = F[:, :split], Y[:split]
        Fva, Yva = F[:, split:], Y[split:]
        rng = np.random.default_rng(self.seed)
        W = rng.uniform(self.w_lo, self.w_hi, (int(self.n_cand), 5))
        jtr, _, _ = _batch_eval(W, Ftr, Ytr)
        jva, _, _ = _batch_eval(W, Fva, Yva)
        nrm = (W ** 2).sum(axis=1)

        best_w, best_val = None, -np.inf
        for lam in self.lams:
            k = int(np.argmax(jtr - lam * nrm))
            val = float(jva[k] - lam * nrm[k])
            if val > best_val:
                best_val, best_w = val, (W[k].copy(), float(lam))

        w, lam = best_w
        # 坐标式精修（只优化训练段目标，不碰验证段）
        obj = float(_batch_eval(w[None, :], Ftr, Ytr)[0][0] - lam * float(w @ w))
        for _ in range(2):
            for d in range(5):
                for step in (0.5, 0.2, 0.08):
                    cand = np.repeat(w[None, :], 2, axis=0)
                    cand[0, d] += step
                    cand[1, d] -= step
                    np.clip(cand, self.w_lo, self.w_hi, out=cand)
                    vals = _batch_eval(cand, Ftr, Ytr)[0] - lam * (cand ** 2).sum(axis=1)
                    j = int(np.argmax(vals))
                    if float(vals[j]) > obj + 1e-9:
                        obj, w = float(vals[j]), cand[j].copy()
        return w

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            prep = _build_stack(hist, int(upto), self.T)
            if prep is None:
                return self._fallback(hist, upto)
            F, Y, f_cur = prep
            w = self._fit(F, Y)
            s = w @ f_cur
            if not np.all(np.isfinite(s)):
                return self._fallback(hist, upto)
            return sanitize(s)
        except Exception:  # noqa: BLE001
            return self._fallback(hist, upto)
