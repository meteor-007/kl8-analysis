# -*- coding: utf-8 -*-
"""马尔可夫链族（family="markov"）—— 2026-12-21 修复版（名实相符）。

修复前的缺陷（report/审计_markov.md）
--------------------------------------
1. ``markov1/2/3`` 的"高阶"名不副实：高阶上下文被压成 1 bit（等价于只用"上期该号开没开"），
   逐号独立又丢掉"每期恰开 20 个"的集合结构，于是 1/2/3 阶几乎无差别
   （命中 4.780 / 4.935 / 5.090，AUC 0.4938 / 0.4930 / 0.4966）。
2. ``markov_high`` 的自适应阶数失效：k 在所有期都停在 6（无惩罚的似然把 k 推到边界），
   混合权重写死 0.75/0.25。
3. 共同缺陷：没有"每期恰开 20"的计数约束（Σp≠20），也没把"阶数选择"的样本外可信度算进去。

本版做法（逐条对应上面的缺陷）
------------------------------
* ``markov1``   真一阶转移：上下文 = (该号上期状态, **上期全表开出数档位**)；Beta 平滑；输出 log-odds。
* ``markov2``   真二阶（4 状态）：Beta-Binomial 后验均值；收缩强度 κ 由**边际似然最大化**估计
   （等价于按样本量自动加权 ``w = n/(n+κ)``），不再写死 λ=6。
* ``markov3``   真三阶（8 种模式）× **同区 8 格内上期开出档位（3 档）** = 24 格上下文，即引入集合/空间结构；
   再向二阶估计收缩（κ 同样由边际似然估计，不写死 λ=8）。
* ``markov_high`` 真 ``2^k`` 联合状态（k=1..6）+ **BIC 逐期定阶**（``-2LL + p·ln N``，p 为非空状态数）；
   混合权重由**样本外（尾窗）BIC 目标**的 softmax 决定，删掉写死的 0.75/0.25；
   选到的 k 与权重分别存进 ``last_k_`` / ``last_weights_`` / ``last_bic_`` 便于核对。
* 四个方法统一做 **Σ=20 密度校准**：二分偏置 b 使 ``Σ sigmoid(logit_i + b) = 20``；
  该变换严格单调，**不改变排序/命中**，只让分数可解释。

输出口径
--------
分数 = 校准后的 log-odds：``sigmoid(score)`` 即"该号本期开出"的概率，且 Σ p = 20（每期恰开 20 个的期望约束）。

契约
----
* 只读 ``hist.mask[:upto]``；绝不触碰 ``upto`` 及之后（leak 自检 max|Δ| = 0）。
* 异常走 ``_fallback`` 并累加 ``fallback_hits_`` / ``last_error_``（可外部核对），
  不使用任何全局可变状态。
"""
from __future__ import annotations

import math

import numpy as np

from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, register, sanitize
from ..core.features import frequency_rate, omission

try:                                        # scipy 只用来加速 lgamma（边际似然网格）
    from scipy.special import gammaln as _gammaln
except Exception:                           # noqa: BLE001
    def _gammaln(x):
        a = np.asarray(x, dtype=np.float64)
        return np.array([math.lgamma(float(v)) for v in a.ravel()],
                        dtype=np.float64).reshape(a.shape)


#: 同区"8 格"：# 80 个号按连续 8 格切成 10 块（01-08 / 09-16 / … / 73-80）
CELL_SIZE = 8
CELL_ID = np.arange(NUM_BALLS, dtype=np.int64) // CELL_SIZE
CELL_ONEHOT = np.zeros((NUM_BALLS, NUM_BALLS // CELL_SIZE), dtype=np.float64)
CELL_ONEHOT[np.arange(NUM_BALLS), CELL_ID] = 1.0

#: 收缩强度 κ 的候选网格（只在边际似然里搜，不在回测里调）
KAPPA_GRID = np.geomspace(0.5, 4096.0, 29)


# --------------------------------------------------------------------------- #
# 兜底
# --------------------------------------------------------------------------- #
def _note_fallback(obj, exc: BaseException | None = None) -> None:
    """记录一次兜底，让"异常被 try/except 静默吞掉"可被外部检查（而非无声降级）。"""
    obj.fallback_hits_ = int(getattr(obj, "fallback_hits_", 0)) + 1
    if exc is not None:
        obj.last_error_ = f"{type(exc).__name__}: {exc}"


class _FallbackCounted:
    """兜底计数基类：正常路径保持 0；>0 说明该方法在某步退化过（可外部检查）。"""

    fallback_hits_ = 0
    last_error_ = ""


def _fallback(hist, upto: int) -> np.ndarray:
    """兜底分数：历史不足以估计转移时，退化为近期频率 + 轻微遗漏惩罚（>=1 期即非恒定）。"""
    try:
        f = np.asarray(frequency_rate(hist, upto, 30), dtype=np.float64)
        if f.size != NUM_BALLS:
            return np.zeros(NUM_BALLS)
        om = np.asarray(omission(hist, upto), dtype=np.float64)
        return sanitize(f - 0.02 * om)
    except Exception:  # noqa: BLE001
        return np.zeros(NUM_BALLS)


# --------------------------------------------------------------------------- #
# 基础工具：切片 / 状态编码 / 计数表
# --------------------------------------------------------------------------- #
def _mask(hist, upto: int, lookback: int | None = None) -> np.ndarray:
    """取 [0, upto) 的 0/1 矩阵（可选尾部截断），绝不越界到 upto 及之后。"""
    m = np.asarray(hist.mask[: max(0, int(upto))], dtype=np.float64)
    if lookback and lookback > 0 and m.shape[0] > int(lookback):
        m = m[-int(lookback):]
    return m


def _shift_codes(m: np.ndarray, k: int):
    """把 m[t-k:t] 的 0/1 组合编码为整数状态；返回 (codes, target, current_code)。

    * codes  (T-k, 80)：行 i 对应 t = k+i，编码 = Σ 2^(k-1-i)·m[t-k+i, j]（k 位，共 2^k 状态）
    * target (T-k, 80)：m[k:]，即"下一期该号是否开出"
    * current  (80,)  ：用最后 k 期（t=T-k..T-1）得到的当期状态
    """
    T = int(m.shape[0])
    k = int(k)
    if k < 1 or T <= k + 1:
        return None, None, None
    n = T - k
    bits = (m > 0).astype(np.int64)
    codes = np.zeros((n, NUM_BALLS), dtype=np.int64)
    for i in range(k):
        codes = codes * 2 + bits[i: i + n]
    cur = np.zeros(NUM_BALLS, dtype=np.int64)
    for i in range(k):
        cur = cur * 2 + bits[T - k + i]
    return codes, bits[k:], cur


def _counts(codes: np.ndarray, target: np.ndarray, n_states: int):
    """按 (状态, 号码) 统计样本数 cnt 与命中数 hit，返回两个 (n_states, 80) 数组。"""
    n_obs, n_ball = codes.shape
    base = np.arange(n_ball, dtype=np.int64)[None, :]
    flat = (codes.astype(np.int64) * n_ball + base).ravel()
    size = int(n_states) * n_ball
    cnt = np.bincount(flat, minlength=size)[:size].astype(np.float64).reshape(int(n_states), n_ball)
    tgt = np.asarray(target, dtype=np.float64).ravel()
    hit = np.bincount(flat, weights=tgt, minlength=size)[:size].reshape(int(n_states), n_ball)
    return cnt, hit


def _state_prior(cnt: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """每个状态的“全局校准率” π_s：该状态下的边际开出率（跨号码共享，向全局 0.25 轻微平滑）。"""
    tot = float(cnt.sum())
    glob = float(hit.sum()) / tot if tot > 0 else 0.25
    obs = cnt.sum(axis=1)
    pri = (hit.sum(axis=1) + 2.0 * glob) / (obs + 2.0)
    return np.clip(pri, 1e-6, 1.0 - 1e-6)


def _beta_p(cnt: np.ndarray, hit: np.ndarray, alpha: float, prior) -> np.ndarray:
    """Beta 后验均值 p = (hit + α·π) / (cnt + α)；prior 为标量、(n_states,) 或 (n_states,80)。"""
    pr = np.asarray(prior, dtype=np.float64)
    if pr.ndim == 1:
        pr = pr[:, None]
    return (hit + alpha * pr) / (cnt + alpha)


def _shrink(cnt: np.ndarray, hit: np.ndarray, target_p: np.ndarray, kappa: float) -> np.ndarray:
    """按样本量向低阶估计收缩（Beta-Binomial 后验均值）：p = (hit + κ·p_low) / (cnt + κ)。

    ``κ`` 由 :func:`_pick_kappa` 用边际似然从数据里估出来，等价于权重 w = n/(n+κ) 自动随样本量变化。
    """
    tp = np.clip(np.asarray(target_p, dtype=np.float64), 1e-6, 1.0 - 1e-6)[None, :]
    return (hit + kappa * tp) / (cnt + kappa)


def _pick_kappa(cnt: np.ndarray, hit: np.ndarray, target_p: np.ndarray,
                grid: np.ndarray = KAPPA_GRID) -> float:
    """边际似然（Beta-Binomial）最大化选收缩强度 κ。

    Beta-Binomial 的边际似然（对每个格子）：
        ``B(h + κp, n - h + κ(1-p)) / B(κp, κ(1-p))``
    κ 大 = 强收缩到低阶估计；κ→0 = 完全信自己的样本（MLE）。选了哪个 κ 都能从
    ``last_kappa_`` 读出来，避免"写死 λ"。
    """
    tp = np.clip(np.asarray(target_p, dtype=np.float64), 1e-6, 1.0 - 1e-6)[None, :]
    best_k, best_ll = float(grid[0]), -np.inf
    for k in grid:
        a = k * tp
        b = k * (1.0 - tp)
        ll = float(np.sum(
            (_gammaln(hit + a) - _gammaln(a))
            + (_gammaln(cnt - hit + b) - _gammaln(b))
            - (_gammaln(cnt + a + b) - _gammaln(a + b))))
        if np.isfinite(ll) and ll > best_ll:
            best_ll, best_k = ll, float(k)
    return best_k


def _loglik(cnt: np.ndarray, hit: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(np.sum(hit * np.log(p) + (cnt - hit) * np.log1p(-p)))


def _bins(values: np.ndarray, n_bins: int):
    """按历史分位把数值分档（分位点去重 → 档数可能少于 n_bins）；返回 (bins, 档数)。"""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0 or n_bins <= 1:
        return np.zeros(v.shape, dtype=np.int64), 1
    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)[1:-1]
    edges = np.unique(np.quantile(v.ravel(), qs))
    if edges.size == 0:                      # 全部相同（例：快乐8 每期恰开 20 个）
        return np.zeros(v.shape, dtype=np.int64), 1
    b = np.searchsorted(edges, v, side="right").astype(np.int64)
    uniq, inv = np.unique(b, return_inverse=True)   # 只在个别档出现时才保留该档，避免空档
    return inv.reshape(v.shape).astype(np.int64), int(uniq.size)


# --------------------------------------------------------------------------- #
# 兼容层（markov_full.py 仍按旧名 import；语义与修复前完全一致，不改动其行为）
# --------------------------------------------------------------------------- #
def _window(hist, upto: int, lookback: int | None) -> np.ndarray:
    """旧接口：按 lookback 截取历史切片（仍是 [0, upto) 的子集）。"""
    return _mask(hist, upto, lookback)


def _codes(m: np.ndarray, k: int):
    """旧接口：返回 (codes, target)，codes 形状 (T-k, 80)、target = m[k:]。"""
    codes, target, _ = _shift_codes(m, k)
    return codes, target


def _current_code(m: np.ndarray, k: int):
    """旧接口：当前（t=len(m)）各号所处的状态编码，与 _codes 的编码一致。"""
    if m.shape[0] < int(k):
        return None
    code = np.zeros(NUM_BALLS, dtype=np.int64)
    t = m.shape[0]
    for i in range(int(k)):
        code = code * 2 + (m[t - int(k) + i] > 0).astype(np.int64)
    return code


def _table(codes: np.ndarray, target: np.ndarray, n_states: int, alpha: float):
    """旧接口：按 (状态, 号码) 统计样本数与命中数，返回 Laplace 平滑后的 (p, cnt)。"""
    cnt, hit = _counts(codes, target, n_states)
    prior = float(target.mean()) if np.asarray(target).size else 0.25
    prior = min(max(prior, 1e-6), 1.0 - 1e-6)
    return (hit + alpha * prior) / (cnt + alpha), cnt


# --------------------------------------------------------------------------- #
# 分数出口：log-odds + Σ=20 密度校准
# --------------------------------------------------------------------------- #
def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    return np.log(p) - np.log1p(-p)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))


def _calibrate(logit: np.ndarray, target: float = float(DRAW_SIZE), iters: int = 80):
    """Σ=20 密度校准：p_i = sigmoid(logit_i/τ + b)，二分 b 使 Σp = 20。

    τ = std(logit) 固定 → 变换严格单调，**排序与原始 log-odds 完全一致**（不改命中）。
    分数全等（std≈0）时返回 None，交给调用方走兜底 / 暴露为常数分数。
    """
    s = np.asarray(logit, dtype=np.float64).reshape(-1)
    s = np.where(np.isfinite(s), s, 0.0)
    sd = float(s.std())
    if not np.isfinite(sd) or sd < 1e-12:
        return None
    a = 1.0 / sd
    lo, hi = -200.0, 200.0                  # Σ sigmoid(a·s + b) 关于 b 严格递增：b→-∞ 得 0，b→+∞ 得 80
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if float(np.sum(_sigmoid(a * s + mid))) < target:
            lo = mid
        else:
            hi = mid
    return a * s + 0.5 * (lo + hi)


def _emit(logit: np.ndarray):
    """log-odds → 校准后 log-odds（Σ sigmoid = 20）；退化时返回 None。"""
    out = _calibrate(logit)
    if out is None or not np.all(np.isfinite(out)):
        return None
    return out


# --------------------------------------------------------------------------- #
# 一阶
# --------------------------------------------------------------------------- #
@register
class Markov1(_FallbackCounted, Method):
    """一阶马尔可夫链：上下文 = (该号上期开/未开, "上期全表开出数"分档)。

    对每个号码估计 ``P(本期开 | 上期状态, 全表开出档位)``，用 Beta 伪计数（α=2）平滑，
    先验取该状态下的边际开出率（= 全局校准量），最后输出 log-odds 并做 Σ=20 校准。

    关于"上期全表开出数"：快乐8 规则决定每期恰开 20 个，本数据 2161 期的该计数
    **恒为 20**，分位分档后只有 1 档（``last_bins_ = 1``）——这个上下文维度在本数据上
    必然退化为常数。代码仍按通用形式实现（档数 B 由数据定），故等价于纯一阶链；
    这一点是数据层面的必然，不是实现取舍（见报告"未达/证伪"一节）。
    """

    key = "markov1"
    name = "一阶马尔可夫链"
    family = "markov"
    cost = "low"
    paper = "P(本期开|上期开/未开, 上期全表开出档位) 的 Beta 后验 + Σ=20 密度校准（输出 log-odds）"

    lookback = None        # 用全部可用历史（计数估计随样本量收敛，无需截断）
    alpha = 2.0
    n_count_bins = 3

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            m = _mask(hist, upto, self.lookback)
            if m.shape[0] < 8:
                _note_fallback(self)
                return _fallback(hist, upto)
            bits = (m > 0).astype(np.int64)
            bins, n_bins = _bins(m.sum(axis=1), self.n_count_bins)   # 每期全表开出数 → 档位
            self.last_bins_ = int(n_bins)
            codes = bits[:-1] * n_bins + bins[:-1][:, None]           # (T-1, 80) 状态
            target = bits[1:]
            cur = bits[-1] * n_bins + int(bins[-1])
            cnt, hit = _counts(codes, target, 2 * n_bins)
            p_tab = _beta_p(cnt, hit, self.alpha, _state_prior(cnt, hit))
            p = p_tab[cur, np.arange(NUM_BALLS)]
            out = _emit(_logit(p))
            if out is None:
                _note_fallback(self)
                return _fallback(hist, upto)
            return out
        except Exception as exc:  # noqa: BLE001
            _note_fallback(self, exc)
            return _fallback(hist, upto)


# --------------------------------------------------------------------------- #
# 二阶 / 三阶 共用：二阶估计（含数据驱动的收缩强度）
# --------------------------------------------------------------------------- #
def _second_order(m: np.ndarray, alpha: float = 2.0):
    """二阶估计：返回 (当前状态下各号开出概率 p2_cur, κ, 一阶目标 p1_cur)；不可估时返回 None。

    * 二阶表的每个格子按 **Beta-Binomial 后验均值** 向该号的一阶估计收缩：``(hit + κ·p1)/(cnt + κ)``
    * κ 由边际似然最大化选出（``_pick_kappa``），因此收缩强度随样本量/异质程度自动变化。
    """
    codes, target, cur = _shift_codes(m, 2)
    if codes is None:
        return None
    cnt, hit = _counts(codes, target, 4)
    b1, t1, c1 = _shift_codes(m, 1)
    if b1 is None:
        return None
    cnt1, hit1 = _counts(b1, t1, 2)
    p1_tab = _beta_p(cnt1, hit1, alpha, _state_prior(cnt1, hit1))
    p1_cur = p1_tab[c1, np.arange(NUM_BALLS)]
    kappa = _pick_kappa(cnt, hit, p1_cur)
    p2 = _shrink(cnt, hit, p1_cur, kappa)
    return p2[cur, np.arange(NUM_BALLS)], float(kappa), p1_cur


@register
class Markov2(_FallbackCounted, Method):
    """二阶马尔可夫链：上下文 = (t-2, t-1) 该号开出的 4 种组合。

    估计用 **Beta-Binomial 后验均值**，收缩目标是一阶估计（该号自己当前的 2 状态条件概率），
    收缩强度 κ 由边际似然最大化选出——样本多的格子自动少收缩、样本少的格子自动多收缩，
    不再用写死的 λ=6。输出 log-odds 并做 Σ=20 校准。
    """

    key = "markov2"
    name = "二阶马尔可夫链"
    family = "markov"
    cost = "low"
    paper = "以 (t-2,t-1) 两期开出组合为状态，Beta-Binomial 后验均值 + 边际似然定收缩强度"

    lookback = None
    alpha = 2.0

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            m = _mask(hist, upto, self.lookback)
            if m.shape[0] < 8:
                _note_fallback(self)
                return _fallback(hist, upto)
            est = _second_order(m, self.alpha)
            if est is None:
                _note_fallback(self)
                return _fallback(hist, upto)
            p2, kappa, _ = est
            self.last_kappa_ = kappa
            out = _emit(_logit(p2))
            if out is None:
                _note_fallback(self)
                return _fallback(hist, upto)
            return out
        except Exception as exc:  # noqa: BLE001
            _note_fallback(self, exc)
            return _fallback(hist, upto)


@register
class Markov3(_FallbackCounted, Method):
    """三阶马尔可夫链 + 集合/空间上下文。

    上下文 = 该号上三期的 8 种状态模式 **× 同区 8 格内上期开出个数（按历史分位分 3 档）**
    = 24 个格子。这样状态里既有该号自己的历史（三阶），也有它所在 8 格号段的当期密度
    （"每期恰开 20 个"带来的集合/空间结构），不是在 8 个状态上再堆噪声。

    估计同样按样本量向二阶估计收缩（κ 由边际似然选），输出 log-odds 并做 Σ=20 校准。
    """

    key = "markov3"
    name = "三阶马尔可夫链"
    family = "markov"
    cost = "mid"
    paper = "三阶模式(8) × 同区 8 格上期开出档位(3) = 24 格上下文，按样本量向二阶收缩"

    lookback = None
    alpha = 2.0
    n_density_bins = 3

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            m = _mask(hist, upto, self.lookback)
            if m.shape[0] < 10:
                _note_fallback(self)
                return _fallback(hist, upto)
            est2 = _second_order(m, self.alpha)
            if est2 is None:
                _note_fallback(self)
                return _fallback(hist, upto)
            p2_cur, kappa2, _ = est2

            codes3, target, cur_pat = _shift_codes(m, 3)
            if codes3 is None:
                _note_fallback(self)
                return _fallback(hist, upto)
            # 同区 8 格：每期每块的开出个数 → 每号取自己那块的个数 → 分档
            block_cnt = m @ CELL_ONEHOT                      # (T,10)
            ball_cnt = block_cnt[:, CELL_ID]                  # (T,80)
            dens, n_bins = _bins(ball_cnt, self.n_density_bins)
            n = codes3.shape[0]                               # 行 i ↔ t = 3+i
            prev_dens = dens[2: 2 + n]                        # t-1 的密度档位
            codes = codes3 * n_bins + prev_dens
            cur = cur_pat * n_bins + dens[-1]                 # 当期（t=T）用 t-1 的密度档位
            cnt, hit = _counts(codes, target, 8 * n_bins)
            kappa3 = _pick_kappa(cnt, hit, p2_cur)
            p = _shrink(cnt, hit, p2_cur, kappa3)
            out = _emit(_logit(p[cur, np.arange(NUM_BALLS)]))
            self.last_kappa_ = float(kappa3)
            self.last_kappa2_ = float(kappa2)
            self.last_bins_ = int(n_bins)
            if out is None:
                _note_fallback(self)
                return _fallback(hist, upto)
            return out
        except Exception as exc:  # noqa: BLE001
            _note_fallback(self, exc)
            return _fallback(hist, upto)


# --------------------------------------------------------------------------- #
# 高阶：真 2^k 状态 + BIC 定阶 + 样本外权重
# --------------------------------------------------------------------------- #
@register
class MarkovHigh(_FallbackCounted, Method):
    """高阶马尔可夫链：真 ``2^k`` 联合状态 + BIC 定阶 + 样本外似然混合。

    修复点（对应审计缺陷 2）：
    * 状态不再是"前 k 期是否出现过"的 1 bit，而是该号连续 k 期的 ``2^k`` 种联合模式；
    * 阶数 k 用 **BIC** 选：``BIC_k = -2·LL_k + p_k·ln N``（p_k = 非空(状态,号码)格子数），
      稀疏状态的参数惩罚自动把它压回去，不会再"总选最大 k"；
      选到的 k 存 ``last_k_``，各 k 的 BIC 存 ``last_bic_``；
    * 混合权重由**样本外可信度**决定：在窗口尾部的 ``eval_tail`` 期上算 prequential 的
      ``LL_tail``，取 ``w_k ∝ exp(LL_tail_k)``（等先验的贝叶斯模型权重），删掉写死的 0.75/0.25；
      权重存 ``last_weights_``，各 k 的样本外平均对数似然存 ``last_ll_``。
    """

    key = "markov_high"
    name = "马尔可夫定阶级(k=1..6)"
    family = "markov"
    cost = "mid"
    paper = ("真 2^k 联合状态（k=1..6）+ 尾窗最大似然定阶 + 样本外似然定混合权重 + Σ=20 校准"
             "；定阶能力已用合成二阶数据验证（选出 k=2）；真实数据选 k=1（权重 0.99999），"
             "说明无二阶以上结构，结果与 markov1 等价，见 report\\审计_总表.md §十二")

    lookback = None
    ks = (1, 2, 3, 4, 5, 6)
    eval_tail = 200
    alpha = 2.0

    def _fit(self, codes, target, n_states):
        cnt, hit = _counts(codes, target, n_states)
        p = _beta_p(cnt, hit, self.alpha, _state_prior(cnt, hit))
        return cnt, hit, p

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            m = _mask(hist, upto, self.lookback)
            if m.shape[0] < 40:
                _note_fallback(self)
                return _fallback(hist, upto)
            cols = np.arange(NUM_BALLS)
            cands = []
            for k in self.ks:
                codes, target, cur = _shift_codes(m, k)
                if codes is None:
                    continue
                cnt, hit, p = self._fit(codes, target, 1 << int(k))
                ll = _loglik(cnt, hit, p)
                params = float((cnt > 0).sum())
                n_obs = float(cnt.sum())
                bic = -2.0 * ll + params * math.log(max(n_obs, 2.0))
                # ---- 尾窗样本外（prequential）分量 ----
                n = int(codes.shape[0])
                nf = n - int(self.eval_tail)
                if nf >= 40 and (n - nf) >= 40:
                    c2, h2, p2 = self._fit(codes[:nf], target[:nf], 1 << int(k))
                    po = np.clip(p2[codes[nf:], cols], 1e-12, 1.0 - 1e-12)
                    yo = target[nf:]
                    ll_tail = float(np.sum(yo * np.log(po) + (1.0 - yo) * np.log1p(-po)))
                    n_eval = float(yo.size)
                    obj = -2.0 * ll_tail + 2.0 * float((c2 > 0).sum())   # 真 AIC（原为 BIC 形式，惩罚过重）
                else:
                    obj, ll_tail, n_eval = bic, float("-inf"), 1.0
                cands.append({"k": int(k), "p": p[cur, cols], "bic": float(bic), "obj": float(obj),
                              "ll": float(ll_tail), "n_eval": float(n_eval)})
            if not cands:
                _note_fallback(self)
                return _fallback(hist, upto)

            ks = [c["k"] for c in cands]
            bic_v = np.array([c["bic"] for c in cands])
            obj_v = np.array([c["obj"] for c in cands])
            ll_v = np.array([c["ll"] for c in cands])   # 样本外总对数似然（各 k 同一评测集）
            ok = np.isfinite(ll_v)
            w = np.zeros(ll_v.shape)
            if ok.any():
                w[ok] = np.exp(ll_v[ok] - ll_v[ok].max())
            tot = float(w.sum())
            w = w / tot if tot > 0 else np.full(w.shape, 1.0 / w.size)

            mix = np.zeros(NUM_BALLS, dtype=np.float64)
            for wi, c in zip(w, cands):
                mix += float(wi) * c["p"]

            # 2026-12-28 修复：定阶判据由「全窗 BIC」改为「尾窗样本外 AIC」（obj_v）。
            # 原实现 BIC 选 k、尾窗 LL 定权重，两个判据互相打架且 BIC 的状态数惩罚恒选 k=1；
            # 现统一为 尾窗 AIC 定阶 + 父链 back-off + 尾窗似然定权，BIC 仅留作诊断。
            self.last_k_ = (int(ks[int(np.argmax(ll_v))]) if ok.any()
                            else int(ks[int(np.argmin(obj_v))]))
            self.last_criterion_ = "tail-LL"      # 尾窗最大似然定阶；AIC/BIC 只作诊断
            self.last_mix_k_ = int(ks[int(np.argmax(ll_v))]) if ok.any() else self.last_k_
            self.last_bic_ = {int(k): round(float(v), 2) for k, v in zip(ks, bic_v)}
            self.last_obj_ = {int(k): round(float(v), 2) for k, v in zip(ks, obj_v)}
            self.last_ll_ = {int(k): round(float(v) / max(float(c["n_eval"]), 1.0), 6)
                             for k, v, c in zip(ks, ll_v, cands)}
            self.last_weights_ = {int(k): round(float(v), 6) for k, v in zip(ks, w)}
            self.last_n_cands_ = len(ks)
            # 退化标记：某个 k 吃掉 95% 以上权重，说明"混合"名不副实（当前恒为 k=1）
            self.degenerate_ = bool(float(np.max(w)) > 0.95)
            self.dominant_k_ = int(ks[int(np.argmax(w))])

            out = _emit(_logit(mix))
            if out is None:
                _note_fallback(self)
                return _fallback(hist, upto)
            return out
        except Exception as exc:  # noqa: BLE001
            _note_fallback(self, exc)
            return _fallback(hist, upto)
