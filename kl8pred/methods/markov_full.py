# -*- coding: utf-8 -*-
"""马尔可夫链族 · 完整版（对应审计报告第三节的三点补齐）。

三个方法：
1. ``markov_k``   真 k 阶：状态 = 该号 (t-k..t-1) 的 2^k 联合组合，Dirichlet 平滑 +
   逐级层次回退；k 由 **BIC 惩罚的滚动外推似然**选（不再是"似然略高就取最大 k"）。
2. ``markov_set`` 集合层：状态 = 上期集合的结构上下文（上期该号是否开出 × 邻号是否开出 ×
   同尾是否开出 × 同区开出档位，24 个上下文），估计 P(开 | 上下文)，向号码边际与全局 0.25 回退。
3. ``markov_mix`` 可验证混合：把 markov1 / markov2 / markov_k / markov_set 按**最近 L 期的
   外推对数似然**做 softmax 加权，替换 markov_high 里写死的 0.75/0.25。

三者都只读 ``hist.mask[:upto]``，与旧版同一契约。
"""
from __future__ import annotations

import numpy as np

from ..core.contract import NUM_BALLS, Method, register, sanitize
from .markov import _FallbackCounted, _codes, _current_code, _fallback, _note_fallback, _table, _window

PRIOR = 0.25                      # 快乐8 全局开出率 20/80


# --------------------------------------------------------------------------- #
# 工具：k 阶表 + 层次回退
# --------------------------------------------------------------------------- #
def _k_table(m: np.ndarray, k: int, alpha: float = 2.0):
    codes, target = _codes(m, k)
    if codes is None:
        return None, None
    return _table(codes, target, 1 << int(k), alpha)


def _backoff_cur(m: np.ndarray, kmax: int, alpha: float = 2.0, lam: float = 6.0):
    """1..kmax 逐级回退后，当前状态下各号的概率；返回 (prob, 各层样本数)。"""
    out = None
    cnts = None
    for k in range(1, int(kmax) + 1):
        p, cnt = _k_table(m, k, alpha)
        if p is None or cnt is None:
            break
        cur = _current_code(m, k)
        if cur is None:
            break
        cols = np.arange(NUM_BALLS)
        pk, ck = p[cur, cols], cnt[cur, cols]
        if out is None:
            out, cnts = pk, ck
        else:
            w = ck / (ck + lam)
            out = w * pk + (1.0 - w) * out
            cnts = np.minimum(cnts, ck)
    return out, cnts


def _loglik_table(m: np.ndarray, k: int, fit_end: int, alpha: float = 2.0) -> float:
    """用 [0, fit_end) 拟合，在 [fit_end, T) 上算平均对数似然。"""
    codes, target = _codes(m, k)
    if codes is None or fit_end <= 0 or fit_end >= codes.shape[0]:
        return -np.inf
    p, _ = _table(codes[:fit_end], target[:fit_end], 1 << int(k), alpha)
    seg_codes, seg_target = codes[fit_end:], target[fit_end:]
    ps = np.clip(p[seg_codes, np.arange(NUM_BALLS)[None, :]], 1e-9, 1.0)
    n = seg_target.size
    ll = float(np.sum(np.where(seg_target > 0, np.log(ps), np.log(1.0 - ps)))) / max(n, 1)
    return ll


def _pick_k_bic(m: np.ndarray, kmax: int = 4, eval_tail: int = 150, alpha: float = 2.0):
    """BIC 选 k：LL 用外推集算，惩罚 = 参数个数 × log(n)。"""
    T = m.shape[0]
    nf = T - int(eval_tail)
    if nf < 120:
        return 1
    best = None
    for k in range(1, int(kmax) + 1):
        n_states = 1 << int(k)
        if nf < n_states * 4:            # 每状态至少 ~4 个样本才允许进入候选
            continue
        ll = _loglik_table(m, k, nf, alpha)
        if not np.isfinite(ll):
            continue
        n_obs = (T - int(k)) * NUM_BALLS
        bic = -2.0 * ll * n_obs + n_states * NUM_BALLS * np.log(max(n_obs, 2))
        if best is None or bic < best[0]:
            best = (bic, int(k))
    return best[1] if best else 1


# --------------------------------------------------------------------------- #
# 1) 真 k 阶
# --------------------------------------------------------------------------- #
@register
class MarkovTrueK(_FallbackCounted, Method):
    """真 k 阶马尔可夫：2^k 联合状态 + Dirichlet 平滑 + 层次回退 + BIC 定阶。"""

    key = "markov_k"
    name = "k 阶马尔可夫链（真联合状态）"
    family = "markov"
    cost = "low"
    paper = "以 (t-k..t-1) 的 2^k 联合组合为状态，BIC 惩罚的滚动外推似然定阶，逐级回退平滑"

    lookback = 1000
    kmax = 4
    alpha = 2.0
    lam = 6.0

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            m = _window(hist, upto, self.lookback)
            if m.shape[0] < 120:
                _note_fallback(self)
                return _fallback(hist, upto)
            k = _pick_k_bic(m, self.kmax, 150, self.alpha)
            p, _ = _backoff_cur(m, k, self.alpha, self.lam)
            if p is None or not np.all(np.isfinite(p)):
                _note_fallback(self)
                return _fallback(hist, upto)
            self.k_chosen_ = k
            return sanitize(p)
        except Exception as exc:  # noqa: BLE001
            _note_fallback(self, exc)
            return _fallback(hist, upto)


# --------------------------------------------------------------------------- #
# 2) 集合层
# --------------------------------------------------------------------------- #
def _set_context(prev_row: np.ndarray) -> np.ndarray:
    """由上一期 0/1 行构造 80 个号的上下文编号（24 种）。"""
    opened = (prev_row > 0).astype(np.int64)
    nb = np.zeros(NUM_BALLS, dtype=np.int64)
    nb[1:] = opened[:-1]
    nb[:-1] |= opened[1:]
    # 同尾：按个位数字分组（opened 按 8×10 排出 8 个"十位段"，转置后每行 = 同一尾数的 8 个号）。
    # 旧实现把 tails 取成了"每 10 个号的和"（那是分区/段，不是尾数），并且多写了一行死代码
    #   tail_flag = tails[opened.reshape(8, 10).cumsum(axis=1).argmax(axis=1)]
    # 该行索引 0..9 去取长度 8 的 tails → IndexError → markov_set 每期都静默走兜底。
    tail_cnt = opened.reshape(8, 10).sum(axis=0)       # 每个尾数（列）在 8 个十位段里开出几个
    tail_open = np.tile((tail_cnt > 0).astype(np.int64), 8)
    zones = opened.reshape(8, 10).sum(axis=1)          # 每 10 个号一段（8 个区）的开出个数
    zone_bin = np.where(zones >= 4, 2, np.where(zones >= 2, 1, 0)).astype(np.int64)
    zone_flag = np.repeat(zone_bin, 10)
    return opened * 12 + nb * 6 + tail_open * 3 + zone_flag


def _set_ctx_all(m: np.ndarray) -> np.ndarray:
    """每一期 t 的上下文（用 t-1 期的信息），形状 (T-1, 80)。"""
    return np.stack([_set_context(m[t - 1]) for t in range(1, m.shape[0])])


@register
class MarkovSet(_FallbackCounted, Method):
    """集合层马尔可夫：上期集合结构（该号/邻号/同尾/同区）作上下文，估计条件开出率。"""

    key = "markov_set"
    name = "集合层马尔可夫链"
    family = "markov"
    cost = "low"
    paper = "以上期集合的号位结构（自身、邻号、同尾、同区档位）为上下文的条件开出率，多层回退平滑"

    lookback = 1500
    alpha = 2.0
    lam = 8.0
    n_ctx = 24

    def _fit(self, m: np.ndarray):
        ctx = _set_ctx_all(m)                 # (T-1, 80)
        tgt = m[1:]                            # (T-1, 80)
        cells = ctx * NUM_BALLS + np.arange(NUM_BALLS)[None, :]
        cnt = np.bincount(cells.ravel(), minlength=self.n_ctx * NUM_BALLS).reshape(
            self.n_ctx, NUM_BALLS).astype(np.float64)
        hit = np.bincount(cells.ravel(), weights=tgt.ravel(),
                          minlength=self.n_ctx * NUM_BALLS).reshape(
            self.n_ctx, NUM_BALLS).astype(np.float64)
        return cnt, hit

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            m = _window(hist, upto, self.lookback)
            if m.shape[0] < 60:
                _note_fallback(self)
                return _fallback(hist, upto)
            cnt, hit = self._fit(m)
            # 三级回退：上下文×号码 → 号码边际 → 全局 0.25
            p_cell = (hit + self.alpha * PRIOR) / (cnt + self.alpha)
            ball_cnt = cnt.sum(axis=0)
            ball_hit = hit.sum(axis=0)
            p_ball = (ball_hit + self.alpha * PRIOR) / (ball_cnt + self.alpha)
            w = cnt / (cnt + self.lam)
            p = w * p_cell + (1.0 - w) * p_ball[None, :]
            cur = _set_context(m[-1])
            out = p[cur, np.arange(NUM_BALLS)]
            if not np.all(np.isfinite(out)):
                _note_fallback(self)
                return _fallback(hist, upto)
            return sanitize(out)
        except Exception as exc:  # noqa: BLE001
            _note_fallback(self, exc)
            return _fallback(hist, upto)


# --------------------------------------------------------------------------- #
# 3) 似然加权混合
# --------------------------------------------------------------------------- #
def _mean_loglik(prob: np.ndarray, actual: np.ndarray) -> float:
    s = np.clip(np.asarray(prob, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    y = (np.asarray(actual).reshape(-1) > 0).astype(np.float64)
    return float(np.mean(y * np.log(s) + (1.0 - y) * np.log(1.0 - s)))


@register
class MarkovMix(_FallbackCounted, Method):
    """证据加权混合：按各链最近 L 期的外推对数似然做 softmax 权重。

    与 markov_high 写死 0.75/0.25 的区别：权重由数据给出，并在报告中输出，可被检验。
    """

    key = "markov_mix"
    name = "马尔可夫混合（似然加权）"
    family = "markov"
    cost = "mid"
    paper = "markov1 / markov2 / k 阶 / 集合层 四链按最近 L 期平均对数似然 softmax 加权"

    eval_len = 120          # 用来评估权重的最近期数
    temperature = 0.05      # 似然差 → 权重的温度
    cache_bucket = 40       # 每 40 期重算一次权重

    def __init__(self, **params):
        super().__init__(**params)
        self._cache_key = None
        self._weights = None
        self.weights_report: dict[str, float] = {}

    def _bases(self):
        from ..core.contract import REGISTRY
        keys = ["markov1", "markov2", "markov_k", "markov_set"]
        return [(k, REGISTRY[k]()) for k in keys]

    def _compute_weights(self, hist, upto: int):
        bases = self._bases()
        start = max(60, upto - self.eval_len)
        score_matrix, keys = [], []
        for key, meth in bases:
            try:
                vals = []
                for t in range(start, upto):
                    s = sanitize(meth.scores(hist, t))
                    # 概率尺度：minmax 归一化后压缩到 (0,1)，只用于排序型似然比较
                    lo, hi = float(s.min()), float(s.max())
                    pr = (s - lo) / (hi - lo) * 0.8 + 0.1 if hi - lo > 1e-12 else np.full(NUM_BALLS, 0.25)
                    vals.append(_mean_loglik(pr, hist.mask[t]))
                score_matrix.append(float(np.mean(vals)))
                keys.append(key)
            except Exception:  # noqa: BLE001
                continue
        if not score_matrix:
            return None
        arr = np.array(score_matrix)
        w = np.exp((arr - arr.max()) / max(self.temperature, 1e-6))
        w = w / w.sum()
        return keys, w

    def scores(self, hist, upto: int) -> np.ndarray:
        try:
            bucket = int(upto) // int(self.cache_bucket)
            if self._cache_key != bucket or self._weights is None:
                got = self._compute_weights(hist, upto)
                if got is None:
                    _note_fallback(self)
                    return _fallback(hist, upto)
                keys, w = got
                self._cache_key, self._weights = bucket, (keys, w)
                self.weights_report = {k: round(float(x), 3) for k, x in zip(keys, w)}
            keys, w = self._weights
            out = np.zeros(NUM_BALLS, dtype=np.float64)
            used = 0.0
            for key, wt in zip(keys, w):
                from ..core.contract import REGISTRY
                s = sanitize(REGISTRY[key]().scores(hist, upto))
                lo, hi = float(s.min()), float(s.max())
                pr = (s - lo) / (hi - lo) if hi - lo > 1e-12 else np.full(NUM_BALLS, 0.5)
                out += wt * pr
                used += wt
            if used <= 0:
                _note_fallback(self)
                return _fallback(hist, upto)
            out /= used
            if float(np.ptp(out)) < 1e-12:
                _note_fallback(self)
                return _fallback(hist, upto)
            return sanitize(out)
        except Exception as exc:  # noqa: BLE001
            _note_fallback(self, exc)
            return _fallback(hist, upto)
