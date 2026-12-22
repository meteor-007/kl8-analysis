# -*- coding: utf-8 -*-
"""统计与概率类方法（family="statistical"，共 12 个）。

契约：`scores(hist, upto)` 只读取 `hist` 的 `[0, upto)` 行，返回长度 80 的
"越大越看好"分数；`upto` 即待预测期索引。空历史（upto<10）与任何内部数值
异常都由 `_StatMethod.scores` 兜底为长度 80 的零向量，绝不向外抛异常。

共用特征来自 `kl8pred.core.features`；本模块只新增"统计提炼"逻辑。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom, norm, rankdata

from ..core import features as F
from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, register

_EPS = 1e-12
_P0 = DRAW_SIZE / NUM_BALLS          # 单号每期开出概率 = 0.25
_ZONES = F.ZONES


# ---------------------------------------------------------------------------
# 工具：稳健标准化 / 归一化 / 历史切片
# ---------------------------------------------------------------------------
def _mask(hist, upto: int) -> np.ndarray:
    """[0, upto) 的 0/1 矩阵（float64 副本只在调用处按需小窗切片）。"""
    upto = max(0, min(int(upto), hist.n))
    return np.asarray(hist.mask[:upto], dtype=np.float64)


def _z(x) -> np.ndarray:
    """稳健 z 分数（中位数/MAD），退化时退回标准差，再退化返回全零。"""
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    scale = 1.4826 * float(np.median(np.abs(x - med)))
    if scale < 1e-9:
        scale = float(x.std())
    if scale < 1e-9:
        return np.zeros_like(x)
    return (x - med) / scale


def _unit(x) -> np.ndarray:
    """压到 [0,1]；常量输入返回 0.5（与原顺序无关）。"""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.full(x.shape, 0.5, dtype=np.float64)
    return (x - lo) / (hi - lo)


def _hyper_sd(k: int, group_size: int) -> float:
    """k 期内某"每组 group_size 个号"的组命中总数的理论标准差（超几何近似）。"""
    if k <= 0:
        return 1.0
    per_draw_var = (DRAW_SIZE * (group_size / NUM_BALLS)
                    * (1.0 - group_size / NUM_BALLS)
                    * (NUM_BALLS - DRAW_SIZE) / (NUM_BALLS - 1))
    return float(np.sqrt(max(k * per_draw_var, 1e-9)))


def _capacity(base, cap: int = 5, n_sel: int = DRAW_SIZE, floor: int = 2) -> np.ndarray:
    """按"每区最多 cap 个"的先验约束做贪心选号，再把选中掩码编码回分数。

    为什么要有这个约束：每期 20 个号落在 8 个区（每区 10 号），单区期望 2.5 个；
    单区实开 ≥8 的概率约 1e-3 量级、≥10 约 1e-6 量级。原实现按"分区分数"整体排序，
    前 3~4 个热门区会把整张名单吃光（实测 spatial 单区 10/20 且 01–40 全空、
    clamp_number 单区 8/20），等于自愿放弃半个号池——这是实现层面的结构缺陷，
    不是"补冷区"这个想法本身的问题。

    做法：先给每个区保底 floor 个（区内最高分），再按 base 从高到低贪心补齐，
    某区已取满 cap 个就跳过该区其余号；floor=0 即纯 cap 约束。
    选中的号加一个大常数偏移（大于 base 的极差 ×1e3），使"取前 n_sel 个"
    恰好等于这个受限子集，区内相对顺序保持不变。
    """
    base = np.asarray(base, dtype=np.float64).reshape(-1)
    if n_sel <= 0:
        return base
    cap = int(max(1, min(cap, n_sel)))
    floor = int(max(0, min(floor, cap)))
    zone = np.asarray(F.ZONE_ID, dtype=np.int64)
    order = np.argsort(-base, kind="stable")
    used = np.zeros(_ZONES, dtype=np.int64)
    mask = np.zeros(base.shape[0], dtype=bool)
    taken = 0
    for z in range(_ZONES):
        if floor <= 0:
            break
        idx = [i for i in order if int(zone[i]) == z]
        for i in idx[:floor]:
            if taken >= n_sel:
                break
            mask[i] = True
            used[z] += 1
            taken += 1
    for i in order:
        if taken >= n_sel:
            break
        if mask[i]:          # 已被 floor 阶段选过，跳过（否则重复计数、名单短一截）
            continue
        z = int(zone[i])
        if used[z] >= cap:
            continue
        used[z] += 1
        mask[i] = True
        taken += 1
    if taken < n_sel:  # cap 过紧时的兜底：补齐剩余最高分
        for i in order:
            if taken >= n_sel:
                break
            if not mask[i]:
                mask[i] = True
                taken += 1
    spread = float(base.max() - base.min())
    bonus = (spread + 1.0) * 1e3
    return base + bonus * mask


def _group_deficit(cnt: np.ndarray, labels: np.ndarray, n_labels: int, k: int) -> np.ndarray:
    """按分组统计"近期每号出现率"对均衡值 0.25 的偏离，返回每号的"欠出"分数。

    labels: 长度 80 的组标签；cnt: 80 个号近 k 期出现次数。
    欠出（近期偏冷）的组给正分，过热的组给负分。
    """
    labels = np.asarray(labels, dtype=np.int64)
    sizes = np.bincount(labels, minlength=n_labels).astype(np.float64)
    obs = np.bincount(labels, weights=np.asarray(cnt, dtype=np.float64), minlength=n_labels)
    denom = np.maximum(k * sizes, 1.0)
    rate = obs / denom
    sd = np.sqrt(_P0 * (1.0 - _P0) / denom)
    z = (rate - _P0) / np.maximum(sd, 1e-9)
    return -z[labels]


def _cooc_residual(hist, upto: int, lookback: int = 500) -> np.ndarray:
    """共现标准化残差：以上一期开出号为条件，算每个候选号的搭配"热度偏离"。

    r_ij = (C_ij - c_i * p_j) / sqrt(c_i * p_j + 1)，对上一期 20 个号求均值。
    """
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
    num = C[last, :] - exp
    den = np.sqrt(exp + 1.0)
    return (num / den).mean(axis=0)


def _overdue_ratio(hist, upto: int) -> np.ndarray:
    """当前遗漏 / 期望间隔：>1 表示比"正常间隔"更久未开，隐含回补压力。"""
    om = F.omission(hist, upto)
    gap = np.clip(F.gap_mean(hist, upto), 1.0, None)
    return (om + 1.0) / (gap + 1.0)


def _rank_resid(y, x) -> np.ndarray:
    """逐期（横截面）正交化：把 y 的秩对 x 的秩做一元最小二乘，返回残差。

    因为回归是在"秩"上做的，残差与 x 的 Spearman 相关严格为 0（数值误差级），
    用来把两个本质同源的方法真正解耦，而不是靠调参掩盖共线。
    """
    ry = rankdata(np.asarray(y, dtype=np.float64))
    rx = rankdata(np.asarray(x, dtype=np.float64))
    ry = ry - ry.mean()
    rx = rx - rx.mean()
    den = float(np.dot(rx, rx))
    if den < 1e-12:
        return ry
    beta = float(np.dot(rx, ry)) / den
    return ry - beta * rx


def _cooc_pair_stats(C: np.ndarray, L: int):
    """共现对 (i<j) 的二项 z 值 + Benjamini-Hochberg FDR 的 q 值。

    零假设：在给定两号各自边际频率 p_i、p_j 时，两号同开的期数
    ~ Binomial(L, p_i*p_j)。3160 个配对同时检验，必须做多重比较校正。
    """
    c = np.diag(C).astype(np.float64)
    p = np.clip(c / max(int(L), 1), 1e-6, 1.0 - 1e-6)
    exp = float(L) * np.outer(p, p)
    var = np.maximum(exp * (1.0 - np.outer(p, p)), 1.0)
    z = (C - exp) / np.sqrt(var)
    iu = np.triu_indices(NUM_BALLS, 1)
    zz = np.clip(z[iu], -8.0, 8.0)
    pv = 2.0 * norm.sf(np.abs(zz))
    m = int(pv.size)
    order = np.argsort(pv)
    q_sorted = np.minimum.accumulate((pv[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    q = np.empty(m, dtype=np.float64)
    q[order] = np.clip(q_sorted, 0.0, 1.0)
    return iu, zz, q


def _cooc_greedy(hist, upto: int, lookback: int = 500, q_thresh: float = 0.10) -> np.ndarray:
    """共现矩阵 → BH 校正 → 加权覆盖贪心搭配出 20 号。

    1) 用近 lookback 期共现计数算每对号的二项 z（对边际频率去偏）；
    2) BH-FDR 校正：q<=q_thresh 的配对保留全权重，其余收缩到 SHRINK
       （不做硬阈值清零，否则"无显著配对"时矩阵全零、贪心退化成按号序取号）；
    3) 贪心：从"搭配中心性"最高的号起步，每步选与已选集合平均搭配强度
       边际增益最大的号，直到 20 个；
    4) 分数 = 已选号按选入次序给高台（保证 top-20 就是贪心解），未选号按
       与最终 20 号集合的平均搭配强度平滑排序（不制造并列，AUC 才有意义）。
    """
    L = max(1, min(int(lookback), int(upto)))
    C = F.cooccurrence(hist, upto, lookback=L)
    if not np.any(C) or L < 10:
        return np.zeros(NUM_BALLS)
    iu, zz, q = _cooc_pair_stats(C, L)
    shrink = 0.25
    w = np.where(q <= float(q_thresh), 1.0, shrink)
    A = np.zeros((NUM_BALLS, NUM_BALLS), dtype=np.float64)
    A[iu] = zz * w
    A = A + A.T

    deg = A.sum(axis=1)
    picked = [int(np.argmax(deg))]
    for _ in range(DRAW_SIZE - 1):
        g = A[:, picked].mean(axis=1)
        g[picked] = -np.inf
        picked.append(int(np.argmax(g)))

    base = _z(A[:, picked].mean(axis=1))
    if float(base.std()) < 1e-9:                      # 极端退化：用近期频率破平局
        base = _z(F.frequency_rate(hist, upto, min(int(upto), 20)))
    out = base.copy()
    hi = float(base.max()) + 1.0
    for rank, j in enumerate(picked):
        out[j] = hi + (DRAW_SIZE - rank) * 0.01        # 选入越早分越高
    return out


# ---------------------------------------------------------------------------
# 基类：统一兜底（不抛异常 / 形状与 NaN 保护）
# ---------------------------------------------------------------------------
class _StatMethod(Method):
    family = "statistical"
    cost = "low"

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            out = np.asarray(self._scores(hist, int(upto)), dtype=np.float64).reshape(-1)
            if out.shape[0] != NUM_BALLS:
                return np.zeros(NUM_BALLS)
            return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:  # noqa: BLE001 - 契约要求绝不向外抛异常
            return np.zeros(NUM_BALLS)

    def _scores(self, hist, upto: int) -> np.ndarray:  # pragma: no cover - 接口
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. 冷热号
# ---------------------------------------------------------------------------
@register
class HotCold(_StatMethod):
    """冷热号分析法：10/30/100 期出现率分别做稳健 z 分数后加权成"热度"，
    再叠加"遗漏相对期望间隔"的回归项；热度与回归各有权重，可负、可调。

    参数：hot_weight / cold_weight（默认 0.55 / 0.45）、w10/w30/w100（0.5/0.3/0.2）。
    """
    key = "hot_cold"
    name = "冷热号分析法"
    paper = "多窗口热度加权 + 遗漏回归（热号延续与冷号回补两头给分）"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        w10 = float(self.params.get("w10", 0.5))
        w30 = float(self.params.get("w30", 0.3))
        w100 = float(self.params.get("w100", 0.2))
        heat = (w10 * _z(F.frequency_rate(hist, upto, 10))
                + w30 * _z(F.frequency_rate(hist, upto, 30))
                + w100 * _z(F.frequency_rate(hist, upto, 100)))
        overdue = np.log1p(_overdue_ratio(hist, upto))
        wh = float(self.params.get("hot_weight", 0.55))
        wc = float(self.params.get("cold_weight", 0.45))
        return wh * _z(heat) + wc * _z(overdue)


# ---------------------------------------------------------------------------
# 2. 超几何 / 二项显著性
# ---------------------------------------------------------------------------
@register
class Hypergeometric(_StatMethod):
    """超几何分布分析法：每号近 N 期开出次数 ~ Binomial(N, 20/80)（80 取 20 的超几何），
    用 P(X>=c) 与 P(X<=c) 衡量"反常偏高/偏低"，两侧异常都换算成 -log10(p) 计分。

    参数：window=30（近 N 期）、hot_weight=0.4、cold_weight=0.6。
    """
    key = "hypergeometric"
    name = "超几何分布分析法"
    paper = "Binomial(N,0.25) 显著性检验：偏高/偏低两侧 -log10(p) 加权"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        n = int(self.params.get("window", 30))
        n = max(1, min(n, upto))
        cnt = np.asarray(hist.mask[upto - n:upto], dtype=np.float64).sum(axis=0)
        p_hi = binom.sf(cnt - 1.0, n, _P0)          # P(X >= c)
        p_lo = binom.cdf(cnt, n, _P0)               # P(X <= c)
        anom_hi = -np.log10(np.clip(p_hi, 1e-12, 1.0))
        anom_lo = -np.log10(np.clip(p_lo, 1e-12, 1.0))
        wh = float(self.params.get("hot_weight", 0.4))
        wc = float(self.params.get("cold_weight", 0.6))
        return wh * _z(anom_hi) + wc * _z(anom_lo)


# ---------------------------------------------------------------------------
# 3. 朴素贝叶斯（手写高斯 NB，避免每次 fit 的固定开销）
# ---------------------------------------------------------------------------
@register
class NaiveBayes(_StatMethod):
    """朴素贝叶斯分析法：以近 100 期"每期是否开出"为标签，用该号
    近 10 期频次、近 30 期频次、当前遗漏、尾数区近 30 期热度 4 个特征
    训练高斯朴素贝叶斯，输出 P(开出) 的对数几率之差。

    参数：train_window=100（训练期数）、smoothing=1e-3（方差下限）。
    """
    key = "naive_bayes"
    name = "朴素贝叶斯分析法"
    paper = "高斯朴素贝叶斯：频次/遗漏/尾数热度 4 特征 → P(开出)"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        w = max(20, int(self.params.get("train_window", 100)))
        smooth = float(self.params.get("smoothing", 1e-3))
        M = _mask(hist, upto)
        T = M.shape[0]
        # 前缀和：P[t] = 前 t 期累计出现次数（长度 T+1）
        P = np.vstack([np.zeros((1, NUM_BALLS)), np.cumsum(M, axis=0)])
        # 尾数分组累计：PTC[t] = 前 t 期各尾数累计出现次数
        tail_onehot = np.zeros((NUM_BALLS, 10))
        tail_onehot[np.arange(NUM_BALLS), F.TAIL] = 1.0
        PTC = np.vstack([np.zeros((1, 10)), np.cumsum(M @ tail_onehot, axis=0)])
        # 每期的"之前最后一次开出位置"：om[t] = t-1-last_hit(<t)
        idxmat = np.where(M > 0, np.arange(T, dtype=np.float64)[:, None], -1.0)
        last = np.maximum.accumulate(idxmat, axis=0)
        # last_before[t] = 第 t 期之前最后一次开出的位置（t=0 为 -1），长度 T+1
        last_before = np.vstack([np.full((1, NUM_BALLS), -1.0), last])

        def feats(ts: np.ndarray) -> np.ndarray:
            f10 = (P[ts] - P[np.maximum(ts - 10, 0)]) / 10.0
            f30 = (P[ts] - P[np.maximum(ts - 30, 0)]) / 30.0
            om = np.maximum(ts[:, None] - 1.0 - last_before[ts], 0.0)
            th = (PTC[ts] - PTC[np.maximum(ts - 30, 0)]) / (30.0 * 8.0)
            return np.stack([f10, f30, om, th[:, F.TAIL]], axis=2)     # (R,80,4)

        t0 = max(30, T - w)
        if T - t0 < 20:                                # 训练样本过少：退回频次先验
            return _z(F.frequency_rate(hist, upto, min(upto, 100)))
        rows = np.arange(t0, T)
        X = feats(rows).reshape(-1, 4)
        y = (M[rows] > 0).reshape(-1).astype(np.float64)
        prior1 = float(np.clip(y.mean(), 0.05, 0.95))
        X1, X0 = X[y > 0.5], X[y <= 0.5]
        mu1, mu0 = X1.mean(axis=0), X0.mean(axis=0)
        v1 = X1.var(axis=0) + smooth
        v0 = X0.var(axis=0) + smooth
        xc = feats(np.array([T]))[0]                   # 当期特征 (80,4)

        def loglik(x, mu, var):
            return (-0.5 * np.sum(np.log(2.0 * np.pi * var))
                    - 0.5 * np.sum((x - mu) ** 2 / var, axis=1))

        return (loglik(xc, mu1, v1) + np.log(prior1)
                - loglik(xc, mu0, v0) - np.log(1.0 - prior1))


# ---------------------------------------------------------------------------
# 4. 回归均值
# ---------------------------------------------------------------------------
@register
class MeanReversion(_StatMethod):
    """回归均值分析法：用该号历史平均间隔（gap_mean）作"期望间隔"，以
    当前遗漏相对期望的偏离 r=当前遗漏/期望间隔 计分；r 越大越"该回补"。

    参数：cap=5（偏离上限，抑制极端遗漏独占）、use_log=True。
    """
    key = "mean_reversion"
    name = "回归均值分析法"
    paper = "遗漏对期望间隔的偏离度：偏离越大回补概率越高"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        cap = float(self.params.get("cap", 5.0))
        r = _overdue_ratio(hist, upto)
        r = np.clip(r, 1.0 / max(cap, 1.0), cap)
        if bool(self.params.get("use_log", True)):
            return np.log(r)
        return r


# ---------------------------------------------------------------------------
# 5. 组合分析
# ---------------------------------------------------------------------------
@register
class Combination(_StatMethod):
    """组合分析法（v1 修复：名副其实的"组合搭配"）。

    口径：近 lookback 期共现矩阵 → 每对号的二项 z（对边际频率去偏）→
    Benjamini-Hochberg FDR（3160 个配对同时检验，q_thresh=0.10）→
    加权覆盖贪心：从搭配中心性最高的号起步，每步取"与已选集合平均搭配强度"
    边际增益最大的号，凑满 20 号；未被选中的号按与最终集合的平均搭配强度排序。

    与原实现的区别（原实现名不副实，已被审计判定）：
    - 原实现是"以上一期 20 号为条件的共现标准化残差"，没有任何组合/覆盖步骤；
    - 原实现不做多重比较校正，80×20 配对里噪声配对与真信号同权；
    - 新实现有真正的"20 号组合"（贪心覆盖）与 BH 校正，且只用 [0,upto) 数据。

    参数：lookback=500（共现统计窗口）、q_thresh=0.10（BH 显著阈值）。
    """
    key = "combination"
    name = "组合分析法"
    paper = "共现二项 z + BH-FDR 校正后的加权覆盖贪心搭配（选 20 号组合）"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        lookback = int(self.params.get("lookback", 500))
        return _cooc_greedy(hist, upto, lookback=lookback,
                            q_thresh=float(self.params.get("q_thresh", 0.10)))


# ---------------------------------------------------------------------------
# 6. 蒙特卡洛
# ---------------------------------------------------------------------------
@register
class MonteCarlo(_StatMethod):
    """蒙特卡洛模拟分析法（v2 修复：状态条件 bootstrap，不再用全局单 p）。

    旧实现（审计判无效）：用近 300 期**全局**频率估一个 p，80 个号同分布，2000 次
    Gumbel-top-k 模拟只是给"频率排序"加噪声（200 期命中 4.850、AUC 0.4886）。

    新实现：
    1. **消掉选参污染**：选参窗 = 前 ``fit_ratio`` 期（``fit_until_ = round(0.7*upto)``，
       只用 ``[fit_until_-fit_span, fit_until_)``），评估期 ``[fit_until_, upto)`` 只读不选参。
    2. **状态分格**：每号按「当前遗漏档 ∈{0-4,5-9,10-19,20-39,40+} × 近 ``freq_win`` 期
       频率档(4 档)」落到 20 个格子；用选参窗内每个 (期, 号) 的「格子 → 该期是否开出」
       拟合每格经验开奖率，并做 Beta 向 0.25 收缩（伪计数 ``pseudo``）。
    3. **当期状态条件概率**：每号取自己格子的率 p_i（不再是全局同一个 p），
       做 B=``B`` 次「加权无放回抽 20 个号」（Gumbel-top-k 精确等价），
       对每号被抽中次数取稳健 z 分数输出。

    参数：fit_ratio=0.7、fit_span=300、freq_win=50、B=300、seed=67、pseudo=20。
    固定 seed ⇒ 完全可复现；任何异常兜底为 0 向量并计入 ``fallback_hits_``（可查）。
    """

    key = "monte_carlo"
    name = "蒙特卡洛模拟分析法"
    paper = "遗漏档×近 50 期频率档的经验开奖率 + B 次状态条件无放回 bootstrap 的 z 分数"

    #: 可查状态：兜底次数 / 最后一次异常 / 选参期上限
    fallback_hits_ = 0
    last_error_ = ""
    fit_until_ = -1

    _OM_EDGES = (5.0, 10.0, 20.0, 40.0)      # 5 档遗漏：0-4 / 5-9 / 10-19 / 20-39 / 40+
    _FQ_EDGES = (0.15, 0.25, 0.35)           # 4 档近 freq_win 期出现率
    _N_CELLS = 20                            # 5 × 4

    # ---- 档位编号（与训练期、当期完全同口径）----------------------------- #
    @classmethod
    def _cells(cls, om: np.ndarray, rate: np.ndarray) -> np.ndarray:
        om_b = np.searchsorted(np.asarray(cls._OM_EDGES), np.asarray(om, dtype=np.float64), side="right")
        fr_b = np.searchsorted(np.asarray(cls._FQ_EDGES), np.asarray(rate, dtype=np.float64), side="right")
        return om_b * 4 + fr_b

    def scores(self, hist, upto: int) -> np.ndarray:
        """契约入口：绝不外抛异常，兜底时累加 ``fallback_hits_``。"""
        try:
            out = np.asarray(self._scores(hist, int(upto)), dtype=np.float64).reshape(-1)
            if out.shape[0] != NUM_BALLS:
                raise ValueError(f"score 长度 {out.shape[0]} != {NUM_BALLS}")
            return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception as exc:  # noqa: BLE001 - 契约要求绝不向外抛异常
            self.fallback_hits_ = int(getattr(self, "fallback_hits_", 0)) + 1
            self.last_error_ = f"{type(exc).__name__}: {exc}"
            return np.zeros(NUM_BALLS)

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        fit_ratio = float(np.clip(self.params.get("fit_ratio", 0.7), 0.3, 0.95))
        fit_span = max(60, int(self.params.get("fit_span", 300)))
        freq_win = max(10, int(self.params.get("freq_win", 50)))
        nsim = max(50, int(self.params.get("B", 300)))
        seed = int(self.params.get("seed", 67))
        pseudo = max(1.0, float(self.params.get("pseudo", 20.0)))

        fe = max(1, int(round(fit_ratio * upto)))
        self.fit_until_ = fe
        lo = max(0, fe - fit_span)
        if fe - lo < 30:
            return np.zeros(NUM_BALLS)

        m = np.asarray(hist.mask[:upto], dtype=np.float64)      # 只读 [0, upto)
        n = m.shape[0]
        cum = np.cumsum(m, axis=0)

        # ---- 选参窗内每期的 (遗漏, 近 freq_win 期出现率) ----
        rows = np.arange(lo, fe)
        idx = np.where(m > 0, np.arange(n, dtype=np.int64)[:, None], -1)
        last_before = np.maximum.accumulate(idx, axis=0)
        last_before = np.vstack([np.full((1, NUM_BALLS), -1, dtype=np.int64), last_before])
        om_tr = np.where(last_before[rows] < 0,
                         rows[:, None].astype(np.float64),
                         rows[:, None].astype(np.float64) - 1.0 - last_before[rows])
        om_tr = np.maximum(om_tr, 0.0)
        hi = np.maximum(rows - freq_win, 0)
        fr_tr = (cum[rows] - cum[hi]) / np.maximum(rows - hi, 1)[:, None]
        cells = self._cells(om_tr, fr_tr).astype(np.int64)
        y = m[lo:fe]
        n_cell = np.bincount(cells.ravel(), minlength=self._N_CELLS).astype(np.float64)
        n_pos = np.bincount(cells.ravel(), weights=y.ravel(), minlength=self._N_CELLS)
        p_cell = (n_pos + pseudo * _P0) / (n_cell + pseudo)      # Beta 向 0.25 收缩

        # ---- 当期（upto）每号档位 → 状态条件开奖率 p_i ----
        om_now = np.maximum(
            np.where(last_before[n] < 0,
                     float(n),
                     float(n) - 1.0 - last_before[n].astype(np.float64)), 0.0)
        a = max(n - freq_win, 0)
        rate_now = (cum[n - 1] - (cum[a - 1] if a > 0 else 0.0)) / float(max(n - a, 1))
        cell_now = self._cells(om_now, rate_now).astype(np.int64)
        p = np.clip(p_cell[cell_now], 0.02, 0.75)

        # ---- 状态条件 bootstrap：B 次加权无放回抽 20 个号 ----
        rng = np.random.default_rng(seed)
        u = rng.random((nsim, NUM_BALLS))
        g = -np.log(-np.log(np.clip(u, 1e-12, 1.0 - 1e-12)))     # Gumbel 噪声
        keys = np.log(p)[None, :] + g
        pick = np.argpartition(-keys, DRAW_SIZE, axis=1)[:, :DRAW_SIZE]
        counts = np.bincount(pick.ravel(), minlength=NUM_BALLS).astype(np.float64)

        self.last_p_ = np.round(p, 4)
        self.last_cell_cnt_ = n_cell
        if not np.all(np.isfinite(counts)):
            return np.zeros(NUM_BALLS)
        sd = float(counts.std())
        if sd < 1e-12:
            # 极端退化（所有 p 完全相同且抽中次数一样）：退回状态的确定性别名
            return np.nan_to_num(_z(om_now - rate_now * freq_win))
        return _z(counts)


# ---------------------------------------------------------------------------
# 7. 空间分布
# ---------------------------------------------------------------------------
@register
class Spatial(_StatMethod):
    """空间分布筛选法：8 个分区（每区 10 号）近 k 期冷热，用超几何标准差算分区 z；
    按离散系数放大"补冷区"力度、给过热区扣分，再用区内自身频率差破同区平局。

    参数：window=30、disp_gain=1（离散系数放大系数）、within_weight=0.5。
    """
    key = "spatial"
    name = "空间分布筛选法"
    paper = "分区冷热 + 离散系数：补冷区、避过热区"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        k = max(5, min(int(self.params.get("window", 30)), upto))
        zc = F.zone_counts(hist, upto, k)
        exp = k * DRAW_SIZE / _ZONES
        z_zone = (zc - exp) / _hyper_sd(k, NUM_BALLS // _ZONES)
        cv = float(F.dispersion(hist, upto, k))
        gain = float(self.params.get("disp_gain", 1.0))
        strength = 1.0 + gain * float(np.clip(cv, 0.0, 2.0))
        fnum = F.frequency_rate(hist, upto, k)
        zmean = np.array([fnum[F.ZONE_ID == z].mean() for z in range(_ZONES)])
        within = fnum - zmean[F.ZONE_ID]
        w_within = float(self.params.get("within_weight", 0.5))
        base = -strength * _z(z_zone)[F.ZONE_ID] + w_within * _z(within)
        return _capacity(base, cap=int(self.params.get("zone_cap", 6)),
                         floor=int(self.params.get("zone_floor", 1)))


# ---------------------------------------------------------------------------
# 8. 定位质合数
# ---------------------------------------------------------------------------
@register
class PrimeComposite(_StatMethod):
    """定位质合数动态分析法（v1 修复：与 serial_remainder 彻底拆开）。

    只保留"质合结构 + 尾数偏离"两个维度，且用**指数衰减加权 + 有效样本量**的
    二项 z，不再统计"整窗 flat 计数除以窗口"：
    - 质数维度：每期质数个数 pc_t 对期望 20*22/80 的偏离，按半衰期 k/2 的指数
      权重累加，除以 sqrt(weff*var_one_draw) 得 z；质数整体过热 → 质数扣分、
      合数加分（反之亦然）。
    - 尾数维度：10 个尾数各 8 号，同样做衰减加权偏离，映射回同尾号。

    与原实现的区别（审计判定"与 serial_remainder 共用同一 _group_deficit，
    只差窗口 40 vs 50"，等于一份代码跑两次）：本方法已不再调用 _group_deficit，
    也不再使用余数 3/4/5 维度（余数维度移交 serial_remainder 的轮动公式）。
    参数 w_mod3/w_mod4/w_mod5 保留仅为兼容旧调用，已不起作用。

    参数：window=50、w_prime=0.3、w_tail=0.3、half_life=None（默认 k/2）。
    """
    key = "prime_composite"
    name = "定位质合数动态分析法"
    paper = "质合/尾数两维度的指数衰减加权二项 z（余数维度移交 serial_remainder）"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        k = max(5, min(int(self.params.get("window", 50)), upto))
        m = np.asarray(hist.mask[upto - k:upto], dtype=np.float64)
        half = float(self.params.get("half_life", 0) or 0) or max(1.0, k / 2.0)
        age = np.arange(k - 1, -1, -1, dtype=np.float64)          # 最近一期 age=0
        wt = 0.5 ** (age / half)
        weff = float(wt.sum() ** 2 / max(float((wt ** 2).sum()), 1e-9))

        # --- 质合结构 -----------------------------------------------------
        is_prime = F.IS_PRIME.astype(np.float64)
        n_prime = float(is_prime.sum())
        q_p = n_prime / NUM_BALLS
        var_p = (DRAW_SIZE * q_p * (1.0 - q_p)
                 * (NUM_BALLS - DRAW_SIZE) / (NUM_BALLS - 1))
        pc = m @ is_prime                                          # 每期质数个数
        z_p = float((wt * (pc - DRAW_SIZE * q_p)).sum()) / np.sqrt(
            max(weff * var_p, 1e-9))
        s_prime = np.where(is_prime > 0, -z_p, z_p)                # 质数过热→扣分

        # --- 尾数偏离 -----------------------------------------------------
        onehot = np.zeros((NUM_BALLS, 10))
        onehot[np.arange(NUM_BALLS), F.TAIL] = 1.0
        size_t = onehot.sum(axis=0)
        q_t = size_t / NUM_BALLS
        var_t = (DRAW_SIZE * q_t * (1.0 - q_t)
                 * (NUM_BALLS - DRAW_SIZE) / (NUM_BALLS - 1))
        tc = m @ onehot                                            # (k,10)
        z_t = ((wt[:, None] * (tc - DRAW_SIZE * q_t[None, :])).sum(axis=0)
               / np.sqrt(np.maximum(weff * var_t, 1e-9)))
        s_tail = -z_t[F.TAIL]

        wp = float(self.params.get("w_prime", 0.3))
        wta = float(self.params.get("w_tail", 0.3))
        return wp * _z(s_prime) + wta * _z(s_tail)


# ---------------------------------------------------------------------------
# 9. 夹号
# ---------------------------------------------------------------------------
@register
class ClampNumber(_StatMethod):
    """夹号分析模型（v1 修复：min(左,右) 换成 p=4 soft-min）。

    已知饱和（审计实测）：原实现用"近 k 期是否出现过"的二值 touched 再取
    min(左,右)，k=30、span=3 时 92.5% 的号左=右=3（近 30 期几乎每个号都被碰过），
    分数退化成常数层，只剩 ±1 邻号项在起作用。

    修复：两侧强度改用**出现次数**（cnt 而非 0/1，取值 0..k），再取 p=4 的
    soft-min：s = (0.5*((l+eps)^-p + (r+eps)^-p))^(-1/p) - eps。
    l=r=c 时精确等于 c；一侧为 0 时 s≈0（保留"两侧都被夹住才算夹号"的语义），
    两侧差 1 时从 min=c 变为约 0.4c，消除硬饱和、保留梯度。

    参数：span=3、window=30、softmin_p=4、clamp_weight=0.65、neighbor_weight=0.35。
    """
    key = "clamp_number"
    name = "夹号分析模型"
    paper = "两侧 span 内出现次数的 p=4 soft-min 夹持强度 + ±1 邻号暴露度"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        span = int(self.params.get("span", 3))
        k = max(5, min(int(self.params.get("window", 30)), upto))
        cnt = np.asarray(hist.mask[upto - k:upto], dtype=np.float64).sum(axis=0)
        pos = np.arange(NUM_BALLS)
        lo = np.clip(pos - span, 0, NUM_BALLS)              # 左邻窗起点
        hi2 = np.clip(pos + 1 + span, 0, NUM_BALLS)         # 右邻窗终点(不含)
        cs = np.concatenate([[0.0], np.cumsum(cnt)])
        left = cs[pos] - cs[lo]                             # cnt[i-span .. i-1]
        right = cs[hi2] - cs[pos + 1]                       # cnt[i+1 .. i+span]
        p = float(self.params.get("softmin_p", 4.0))
        eps = 1e-3
        clamp = (0.5 * ((left + eps) ** -p + (right + eps) ** -p)) ** (-1.0 / p) - eps
        clamp = np.clip(clamp, 0.0, None)
        nb = F.neighbor_exposure(hist, upto, k=k)
        wc = float(self.params.get("clamp_weight", 0.65))
        wn = float(self.params.get("neighbor_weight", 0.35))
        base = wc * _unit(clamp) + wn * _unit(nb)
        return _capacity(base, cap=int(self.params.get("zone_cap", 6)),
                         floor=int(self.params.get("zone_floor", 1)))


# ---------------------------------------------------------------------------
# 10. 连号 + 余数轮动
# ---------------------------------------------------------------------------
@register
class SerialRemainder(_StatMethod):
    """连号和余数轮动模型（v1 修复：余数部分改为自己的"轮动"公式）。

    连号部分不变：近 k1 期连号对出现率（有出球顺序时再叠加顺序连号率）。

    余数部分原本直接调用 `_group_deficit`（与 prime_composite 同一函数，只差窗口），
    现改为**半窗动量 + 水平欠出**的轮动口径，每次对 mod=3/4/5 各自计算：
    - z_lvl：整窗该类出现数对期望的偏离（正 = 过热）；
    - z_old / z_new：前/后半窗各自的同尺度偏离；
    - 类得分 = -z_lvl + 0.5*(z_new - z_old)：既要求"仍然欠出"，又要求"正在回升"
      （轮动 = 冷了很久开始转热），因此与 prime_composite 的静态衰减偏离不再同源。

    参数：pair_window=60、order_window=100、rem_window=40、
    w_serial=0.45、w_remainder=0.55、w_order=0.35、rotation_weight=0.5。
    """
    key = "serial_remainder"
    name = "连号和余数轮动模型"
    paper = "连号对出现率（可叠加出球顺序）+ 余数类半窗动量轮动补位"
    needs_order = False          # 无顺序档案时自动退化为纯连号 + 余数

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        k1 = max(10, min(int(self.params.get("pair_window", 60)), upto))
        pair_cnt, _pair_mean = F.serial_pair_rate(hist, upto, k1)
        serial = _z(pair_cnt)
        if hist.order_known[:upto].any():
            ko = max(10, min(int(self.params.get("order_window", 100)), upto))
            ord_rate = F.ordered_serial_rate(hist, upto, ko)
            if np.any(ord_rate > 0):
                serial = serial + float(self.params.get("w_order", 0.35)) * _z(ord_rate)

        k2 = max(10, min(int(self.params.get("rem_window", 40)), upto))
        m = np.asarray(hist.mask[upto - k2:upto], dtype=np.float64)
        h = max(1, k2 // 2)
        tot_all = m.sum(axis=0)
        old_all = m[:h].sum(axis=0)
        new_all = m[h:].sum(axis=0)
        n_new = max(1, k2 - h)
        gamma = float(self.params.get("rotation_weight", 0.5))
        rem = np.zeros(NUM_BALLS)
        for table, n_lab in ((F.MOD3, 3), (F.MOD4, 4), (F.MOD5, 5)):
            table = table.astype(np.int64)
            sizes = np.bincount(table, minlength=n_lab).astype(np.float64)
            q = sizes / NUM_BALLS
            var1 = (DRAW_SIZE * q * (1.0 - q)
                    * (NUM_BALLS - DRAW_SIZE) / (NUM_BALLS - 1))       # 单期方差
            tot = np.bincount(table, weights=tot_all, minlength=n_lab)
            old = np.bincount(table, weights=old_all, minlength=n_lab)
            new = np.bincount(table, weights=new_all, minlength=n_lab)
            z_lvl = ((tot - k2 * DRAW_SIZE * q)
                     / np.sqrt(np.maximum(k2 * var1, 1e-9)))
            z_old = ((old - h * DRAW_SIZE * q)
                     / np.sqrt(np.maximum(h * var1, 1e-9)))
            z_new = ((new - n_new * DRAW_SIZE * q)
                     / np.sqrt(np.maximum(n_new * var1, 1e-9)))
            cls = -z_lvl + gamma * (z_new - z_old)
            rem += _z(cls)[table]
        rem = rem / 3.0
        ws = float(self.params.get("w_serial", 0.45))
        wr = float(self.params.get("w_remainder", 0.55))
        return ws * _z(serial) + wr * _z(rem)


# ---------------------------------------------------------------------------
# 11. 离散系数
# ---------------------------------------------------------------------------
@register
class Dispersion(_StatMethod):
    """离散系数分析法（v1 修复：与 spatial 正交化）。

    问题（审计实测）：原实现的分数与 spatial 逐期 ρ=0.75，本质是"同一份分区密度
    换皮"——两者都直接用 zone_counts 的分区 z 作为主项。

    修复口径：只用**位置空档结构**（不含任何分区冷热项），再对 spatial 的分数做
    逐期秩回归取残差：
    - 空档项：每号到近 gap_window 期开出号的最近距离（越大越空）；
    - 局部密度项：每号 ±span 邻域在近 k 期的出现数对期望的二项 z（欠出给正分）；
    - 正交化：`_rank_resid(d, spatial_score)`，残差与 spatial 的 Spearman 恒为 0，
      因此两方法在同一个号池里提供的是互补而非重复信息。

    参数：window=30、gap_window=5、span=3、gap_weight=0.6、density_weight=0.4。
    """
    key = "dispersion"
    name = "离散系数分析法"
    paper = "号间距空档 + 局部密度欠出，并对 spatial 分数逐期秩回归正交化"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        k = max(5, min(int(self.params.get("window", 30)), upto))
        g = max(1, min(int(self.params.get("gap_window", 5)), upto))
        pos = np.arange(NUM_BALLS, dtype=np.float64)
        dist = np.full(NUM_BALLS, float(NUM_BALLS))
        for row in np.asarray(hist.mask[upto - g:upto], dtype=np.float64):
            hit = np.flatnonzero(row > 0)
            if hit.size:
                dist = np.minimum(dist, np.abs(pos[:, None] - hit[None, :]).min(axis=1))

        span = int(self.params.get("span", 3))
        cnt = np.asarray(hist.mask[upto - k:upto], dtype=np.float64).sum(axis=0)
        cs = np.concatenate([[0.0], np.cumsum(cnt)])
        idx = np.arange(NUM_BALLS)
        lo = np.clip(idx - span, 0, NUM_BALLS)
        hi = np.clip(idx + span + 1, 0, NUM_BALLS)
        loc = cs[hi] - cs[lo]
        width = (hi - lo).astype(np.float64)
        exp_loc = k * DRAW_SIZE * width / NUM_BALLS
        z_loc = ((loc - exp_loc)
                 / np.sqrt(np.maximum(exp_loc * (1.0 - width / NUM_BALLS), 1e-9)))

        wg = float(self.params.get("gap_weight", 0.6))
        wd = float(self.params.get("density_weight", 0.4))
        d = wg * _z(dist) + wd * _z(-z_loc)          # 空档越大、局部越欠出 → 分越高
        r = _rank_resid(d, Spatial().scores(hist, upto))
        if float(np.std(r)) < 1e-9:                  # 极端共线退化时退回纯空档项
            return _z(d)
        return r


# ---------------------------------------------------------------------------
# 12. 加权评分
# ---------------------------------------------------------------------------
@register
class WeightedScore(_StatMethod):
    """加权评分法：把热度（指数衰减命中）、遗漏回归、共现搭配、质合/尾数欠出、
    空间分区五个模块各自归一化到 [0,1] 后按可解释权重线性相加。

    权重含义与默认值：w_heat=0.25（近期热度延续）、w_omission=0.20（遗漏回补）、
    w_cooc=0.20（上期搭配）、w_prime=0.15（质合/尾数/余数欠出）、w_zone=0.20（分区补冷）。
    权重之和为 1，均为类参数，可按回测结果整体调节。
    """
    key = "weighted_score"
    name = "加权评分法"
    paper = "热度/遗漏/共现/质合/空间 五模块归一化线性加权"

    def _scores(self, hist, upto: int) -> np.ndarray:
        if upto < 10:
            return np.zeros(NUM_BALLS)
        half_life = float(self.params.get("half_life", 20.0))
        heat = _unit(F.recency_weighted(hist, upto, half_life))
        overdue = _unit(np.log1p(_overdue_ratio(hist, upto)))
        cooc = _unit(_cooc_residual(hist, upto, int(self.params.get("lookback", 300))))
        k = max(10, min(int(self.params.get("prime_window", 50)), upto))
        cnt = np.asarray(hist.mask[upto - k:upto], dtype=np.float64).sum(axis=0)
        prime = _unit(_z(_group_deficit(cnt, F.IS_PRIME.astype(np.int64), 2, k))
                      + _z(_group_deficit(cnt, F.TAIL.astype(np.int64), 10, k)))
        kz = max(10, min(int(self.params.get("zone_window", 30)), upto))
        zc = F.zone_counts(hist, upto, kz)
        z_zone = (zc - kz * DRAW_SIZE / _ZONES) / _hyper_sd(kz, NUM_BALLS // _ZONES)
        zone = _unit(-z_zone[F.ZONE_ID])

        w = {
            "heat": float(self.params.get("w_heat", 0.25)),
            "omission": float(self.params.get("w_omission", 0.20)),
            "cooc": float(self.params.get("w_cooc", 0.20)),
            "prime": float(self.params.get("w_prime", 0.15)),
            "zone": float(self.params.get("w_zone", 0.20)),
        }
        return (w["heat"] * heat + w["omission"] * overdue + w["cooc"] * cooc
                + w["prime"] * prime + w["zone"] * zone)
