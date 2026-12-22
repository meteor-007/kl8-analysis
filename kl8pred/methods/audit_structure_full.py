# -*- coding: utf-8 -*-
"""结构族"完整版"：结构分布校准（clamp_number_v2 / spatial_v2）。

与 `statistical.py` 里线性叠分的根本差别
----------------------------------------
原版是"算几个特征 → 各自归一化 → 乘权重相加"。权重是人为定的，特征之间
共线（邻号频次、区热度、尾数热度大量重叠），叠完既不知道有效量级，也无法
判断信号是否真的存在。

完整版走**分布校准**：

1. 先估计结构变量的**真实条件分布**：P(本期开 | 上期结构配置)，配置是离散格
   （邻距 3×3 格 / 8 区 × 前一期区计数 3 档 = 24 格）；
2. 收缩强度 κ 用**矩估计（MoM）** 从数据里定，替代人为权重：
   若观测到的格间离散度 φ 与二项抽样噪声一致（φ≈1），κ→∞，后验就退化为
   均匀 0.25 —— 也就是说"结构信号不存在"会由数据自己说出来，而不是由人拍权重；
3. 分数 = 对数几率 logit(p̂)（自然尺度，不是归一化后硬加权），
   再用 softmax 的对数似然在样本内拟合温度 τ，把结构项定标到"选出 20 个"的尺度；
4. 同格内只保留一个 0.02 量级的定序项（破平局用，远小于结构项，不参与调参）。

参数全部来自数据（κ、τ），回测窗口（最后 200 期）完全在拟合样本之外。
"""
from __future__ import annotations

import numpy as np

from ..core import features as F
from ..core.contract import DRAW_SIZE, NUM_BALLS, register
from .statistical import _StatMethod, _z

_CAP = 4                     # 邻距截断：>4 的邻距一律视为"很远"
_GAP_BINS = 3                # 邻距分箱：1 / 2-3 / >=4
_NB = _GAP_BINS * _GAP_BINS  # 3x3 = 9 个邻距格
_NZ = F.ZONES                # 8 区
_ZB = 3                      # 区计数分档：0-2 / 3-4 / 5+
_NC = _NZ * _ZB              # 24 个区格
_P0 = DRAW_SIZE / NUM_BALLS  # 0.25
_TIE = 0.02                  # 同格内定序权重（破平局，不调参）
_BIG = 10 ** 6
_TAU_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _mom_kappa(rate, n, p0: float = _P0) -> float:
    """矩估计收缩强度 κ：φ = 观测格间离散度 / 二项噪声。

    φ≈1（与抽样噪声无异）→ 返回极大的 κ，后验退化为均匀 p0；
    φ>1（真有超散布）→ κ = (n̄-1)/(φ-1) - 1，即 Beta-二项与矩匹配。
    """
    rate = np.asarray(rate, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    ok = n > 0
    if int(ok.sum()) < 3:
        return 1e7
    r, nn = rate[ok], n[ok]
    q = float(np.sum(nn * (r - p0) ** 2) / (p0 * (1.0 - p0)))
    df = max(int(ok.sum()) - 1, 1)
    phi = max(1.0, q / df)
    if phi <= 1.0 + 1e-9:
        return 1e7
    nbar = float(np.mean(nn))
    return float(np.clip((nbar - 1.0) / (phi - 1.0) - 1.0, 1.0, 1e7))


def _gap_bands(mask: np.ndarray):
    """(T,80) 布尔矩阵 → 每期每个号到"最近开出号"的左右邻距（截断到 _CAP）。

    左邻距 = i - 最近一个 j<i 且开出的 j；右邻距同理。左右都向量化，
    不写逐号循环。
    """
    T = mask.shape[0]
    idx = np.arange(NUM_BALLS)
    A = np.where(mask, idx[None, :], -_BIG)
    L = np.maximum.accumulate(A, axis=1)
    Lx = np.concatenate((np.full((T, 1), -_BIG), L[:, :-1]), axis=1)
    lg = np.clip(idx[None, :] - Lx, 1, _CAP).astype(np.int32)

    A2 = np.where(mask, idx[None, :], _BIG)
    R = np.minimum.accumulate(A2[:, ::-1], axis=1)[:, ::-1]
    Rx = np.concatenate((R[:, 1:], np.full((T, 1), _BIG)), axis=1)
    rg = np.clip(Rx - idx[None, :], 1, _CAP).astype(np.int32)
    return lg, rg


def _gap_bin(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 1, 0, np.where(v <= 3, 1, 2)).astype(np.int32)


# ---------------------------------------------------------------------------
# 1. 夹号完整版：邻距条件分布校准
# ---------------------------------------------------------------------------
@register
class ClampNumberV2(_StatMethod):
    """夹号结构校准（完整版）：不使用"两侧被夹住"这个 0/1 手感特征，而是直接
    估计 P(本期开出 | 上期左右邻距配置) 这张 9 格条件表。

    原版的问题（见 report\\审计_结构族.md）：`touched = 近 30 期是否开出过`
    在 k=30 时几乎恒为 1（单号 30 期不出的概率只有 0.00018），`min(左,右)`
    因此对 95% 以上的号恒等于 3，feature 退化；_unit() 之后只剩下"号码 1/2/
    78/79/80 邻号位数少"这种边缘效应，真实信号全部来自 `neighbor_exposure`
    = 邻号近 30 期频次之和，也就是 hot_cold 的换皮。

    参数：无自由权重；κ 由 MoM 定，τ 固定为对数几率自然尺度。
    """

    key = "clamp_number_v2"
    name = "夹号结构校准（完整版）"
    paper = "邻距条件分布（9 格）+ 矩估计收缩 + softmax 温度定标"

    def _scores(self, hist, upto: int) -> np.ndarray:
        T = int(upto)
        if T < 80:
            return np.zeros(NUM_BALLS)
        mask = np.asarray(hist.mask[:T], dtype=np.float64) > 0
        lg, rg = _gap_bands(mask)
        band = _gap_bin(lg) * _GAP_BINS + _gap_bin(rg)      # (T,80) 0..8

        rows = np.arange(1, T)
        b = band[rows - 1]                                  # 用第 t-1 期配置
        tgt = mask[rows].astype(np.float64)                  # 第 t 期是否开出
        nb = np.bincount(b.ravel(), minlength=_NB).astype(np.float64)
        kb = np.bincount(b.ravel(), weights=tgt.ravel(), minlength=_NB)
        kappa = _mom_kappa(np.divide(kb, np.maximum(nb, 1.0)), nb)
        p_b = (kb + _P0 * kappa) / (nb + kappa)

        cur = _gap_bin(lg[-1]) * _GAP_BINS + _gap_bin(rg[-1])
        cold = -_z(mask[-10:].sum(axis=0))
        self.last_fit = {"kappa": kappa, "p_bins": p_b.round(6).tolist(),
                         "n_bins": nb.tolist()}
        return _logit(p_b[cur]) + _TIE * cold


# ---------------------------------------------------------------------------
# 2. 空间分区完整版：区计数条件分布 + softmax 校准
# ---------------------------------------------------------------------------
@register
class SpatialV2(_StatMethod):
    """空间分区结构校准（完整版）：8 区 × 前一期区计数档 3 → 24 格条件表。

    先统计"每期各区开出数"的真实边际（多元超几何的零假设：每区 1/4 的号、
    20 个里平均 2.5 个），再估计 P(本期某区号码开出 | 上期该区开出数档)；
    κ 由 MoM 定（φ≈1 时退化为 0.25，等于承认没有分区轮动），
    再用 softmax 对数似然在样本内拟合温度 τ，最后 logit(p) 定标。

    原版的问题：`-z_zone` 与 `dist`（到近几期开出号的最近距离）都是纯单调
    线性项，且与 dispersion 共用同一个 -z_zone 分量（相关≈1），叠分只是在
    重复同一个方向，无法回答"分区结构到底有没有信号"。
    """

    key = "spatial_v2"
    name = "空间分区结构校准（完整版）"
    paper = "8区×前区计数(24格)条件分布 + MoM收缩 + softmax 温度拟合"

    _zone_onehot = None

    @classmethod
    def _onehot(cls) -> np.ndarray:
        if cls._zone_onehot is None:
            m = np.zeros((NUM_BALLS, _NZ))
            m[np.arange(NUM_BALLS), F.ZONE_ID] = 1.0
            cls._zone_onehot = m
        return cls._zone_onehot

    def _scores(self, hist, upto: int) -> np.ndarray:
        T = int(upto)
        if T < 80:
            return np.zeros(NUM_BALLS)
        mask = np.asarray(hist.mask[:T], dtype=np.float64) > 0
        C = mask.astype(np.float64) @ self._onehot()          # (T,8) 各区开出数
        bz = np.where(C <= 2, 0, np.where(C <= 4, 1, 2)).astype(np.int32)

        rows = np.arange(1, T)
        prev = bz[rows - 1]                                   # (R,8)
        tgtz = C[rows]                                        # (R,8) 本期区计数
        zidx = np.arange(_NZ)[None, :]
        cell = prev * _NZ + zidx                              # (R,8) 0..23
        cnt_rows = np.bincount(cell.ravel(), minlength=_NC).astype(np.float64)
        nb = cnt_rows * (NUM_BALLS / _NZ)                     # 每格：行数×10 个号
        kb = np.bincount(cell.ravel(), weights=tgtz.ravel(), minlength=_NC)
        kappa = _mom_kappa(np.divide(kb, np.maximum(nb, 1.0)), nb)
        p_c = (kb + _P0 * kappa) / (nb + kappa)

        # 历史每期每号的区格对数几率（用于样本内拟合 τ），按区列填充
        S = np.empty((rows.size, NUM_BALLS), dtype=np.float64)
        for zi in range(_NZ):
            cols = F.ZONE_ID == zi
            S[:, cols] = _logit(p_c[cell[:, zi]])[:, None]

        tau = self._fit_tau(S, mask[rows].astype(np.float64))

        cur_cell = bz[-1] * _NZ + np.arange(_NZ)
        s = np.empty(NUM_BALLS, dtype=np.float64)
        for zi in range(_NZ):
            s[F.ZONE_ID == zi] = _logit(p_c[cur_cell[zi]])
        cold = -_z(mask[-10:].sum(axis=0))
        self.last_fit = {"kappa": kappa, "tau": tau,
                         "p_cells": p_c.round(6).tolist(),
                         "n_cells": nb.tolist()}
        return tau * s + _TIE * cold

    @staticmethod
    def _fit_tau(S: np.ndarray, tgt: np.ndarray) -> float:
        """样本内拟合温度 τ：最大化 Σ log softmax(τ·S)[开出号]（最后 300 期以内的行）。"""
        if S.shape[0] < 20:
            return 1.0
        lo = max(0, S.shape[0] - 300)
        X0, Y0 = S[lo:], tgt[lo:]
        best, bt = -np.inf, 1.0
        for tau in _TAU_GRID:
            X = tau * X0
            X = X - X.max(axis=1, keepdims=True)
            lse = np.log(np.exp(X).sum(axis=1, keepdims=True))
            ll = float((X - lse).ravel().dot(Y0.ravel()))
            if ll > best:
                best, bt = ll, tau
        return float(bt)
