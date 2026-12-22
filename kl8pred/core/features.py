# -*- coding: utf-8 -*-
"""公用特征库：所有方法共享同一套"从历史切片算特征"的确定性实现。

统一约定
--------
* 每个函数都接收 `(hist, upto, ...)`，只用 `hist.mask[:upto]` / `hist.draws[:upto]`；
  返回长度 80 的数组时，**下标 i 对应该期号码 i+1**（即 0-based 列 = 号码 - 1）。
* 全部为"越大越看好"的原始统计量，不做归一化，交给调用方决定方向。
"""
from __future__ import annotations

import numpy as np

NUM_BALLS = 80
DRAW_SIZE = 20
ZONES = 8                       # 8 个分区，每区 10 个号
PRIMES = frozenset([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
                    53, 59, 61, 67, 71, 73, 79])
IS_PRIME = np.array([(i + 1) in PRIMES for i in range(NUM_BALLS)], dtype=bool)
TAIL = np.array([(i + 1) % 10 for i in range(NUM_BALLS)])          # 尾数 0..9
MOD3 = np.array([(i + 1) % 3 for i in range(NUM_BALLS)])
MOD4 = np.array([(i + 1) % 4 for i in range(NUM_BALLS)])
MOD5 = np.array([(i + 1) % 5 for i in range(NUM_BALLS)])
ZONE_ID = np.array([(i) // 10 for i in range(NUM_BALLS)])          # 01-10 -> 0 ... 71-80 -> 7


def zone_of(n: int) -> int:
    """号码→分区（0 起）。"""
    return (int(n) - 1) // 10


def recent(hist, upto: int, k: int) -> np.ndarray:
    """最近 k 期的 0/1 矩阵 (k,80)，不足时返回可用的全部。"""
    lo = max(0, upto - int(k))
    return hist.mask[lo:upto]


def omission(hist, upto: int) -> np.ndarray:
    """当前遗漏：自上次开出以来过了多少期（从未开出 = upto）。"""
    m = hist.mask[:upto]
    if m.size == 0:
        return np.zeros(NUM_BALLS)
    out = np.full(NUM_BALLS, float(upto))
    seen = np.zeros(NUM_BALLS, dtype=bool)
    for t in range(m.shape[0] - 1, -1, -1):
        row = m[t] > 0
        newly = row & ~seen
        out[newly] = m.shape[0] - 1 - t
        seen |= row
        if seen.all():
            break
    return out


def frequency(hist, upto: int, k: int | None = None) -> np.ndarray:
    """出现频次：k=None 表示全历史，否则最近 k 期。"""
    m = hist.mask[:upto] if k is None else recent(hist, upto, k)
    if m.size == 0:
        return np.zeros(NUM_BALLS)
    return m.sum(axis=0).astype(np.float64)


def frequency_rate(hist, upto: int, k: int | None = None) -> np.ndarray:
    m = hist.mask[:upto] if k is None else recent(hist, upto, k)
    if m.size == 0:
        return np.zeros(NUM_BALLS)
    return m.mean(axis=0).astype(np.float64)


def recency_weighted(hist, upto: int, half_life: float = 20.0) -> np.ndarray:
    """指数衰减加权命中（越近权重越大）。"""
    m = hist.mask[:upto]
    if m.size == 0:
        return np.zeros(NUM_BALLS)
    age = np.arange(m.shape[0] - 1, -1, -1, dtype=np.float64)      # 0 = 最近一期
    w = np.power(0.5, age / max(half_life, 1e-6))
    return (m * w[:, None]).sum(axis=0)


def gap_mean(hist, upto: int) -> np.ndarray:
    """平均间隔：历史出现间隔均值（无记录给全局均值）。"""
    m = hist.mask[:upto]
    if m.size == 0:
        return np.full(NUM_BALLS, 80.0 / DRAW_SIZE)
    out = np.zeros(NUM_BALLS)
    for j in range(NUM_BALLS):
        idx = np.flatnonzero(m[:, j] > 0)
        if idx.size < 2:
            out[j] = 80.0 / DRAW_SIZE
        else:
            out[j] = float(np.diff(idx).mean())
    return out


def zone_counts(hist, upto: int, k: int | None = None) -> np.ndarray:
    """各分区最近 k 期出现总数（长度 8）。"""
    m = hist.mask[:upto] if k is None else recent(hist, upto, k)
    if m.size == 0:
        return np.zeros(ZONES)
    return np.array([m[:, ZONE_ID == z].sum() for z in range(ZONES)], dtype=np.float64)


def zone_density(hist, upto: int, k: int = 30) -> np.ndarray:
    """每个号码所在分区的近期热度（长度 80），用于空间分布类方法。"""
    zc = zone_counts(hist, upto, k)
    return zc[ZONE_ID]


def neighbor_exposure(hist, upto: int, k: int = 30) -> np.ndarray:
    """邻号暴露度：某号左右相邻号(±1)近 k 期的出现频次之和（连号/夹号基础）。"""
    f = frequency(hist, upto, k)
    out = np.zeros(NUM_BALLS)
    for i in range(NUM_BALLS):
        left = f[i - 1] if i > 0 else 0.0
        right = f[i + 1] if i < NUM_BALLS - 1 else 0.0
        out[i] = left + right
    return out


def clamp_scores(hist, upto: int, span: int = 3, k: int = 30) -> np.ndarray:
    """夹号：某号若被近 k 期开出过的号"夹住"(左右 span 内各有开号)，得分高。"""
    m = recent(hist, upto, k)
    if m.size == 0:
        return np.zeros(NUM_BALLS)
    touched = (m.sum(axis=0) > 0).astype(np.float64)
    out = np.zeros(NUM_BALLS)
    for i in range(NUM_BALLS):
        left = touched[max(0, i - span):i].sum() if i > 0 else 0.0
        right = touched[i + 1:min(NUM_BALLS, i + 1 + span)].sum()
        out[i] = min(left, right)                      # 两侧都有才叫夹住
    return out


def serial_pair_rate(hist, upto: int, k: int = 60) -> tuple[np.ndarray, float]:
    """连号：每个号作为"连号对一员"的出现率，以及整体连号对数均值。"""
    m = recent(hist, upto, k)
    if m.size == 0:
        return np.zeros(NUM_BALLS), 0.0
    pair_cnt = np.zeros(NUM_BALLS)
    pairs_per_draw = []
    for row in m:
        row = row > 0
        idx = np.flatnonzero(row)
        cnt = 0
        for pos in idx:
            if pos + 1 < NUM_BALLS and row[pos + 1]:
                pair_cnt[pos] += 1
                pair_cnt[pos + 1] += 1
                cnt += 1
        pairs_per_draw.append(cnt)
    return pair_cnt, float(np.mean(pairs_per_draw)) if pairs_per_draw else 0.0


def ordered_serial_rate(hist, upto: int, k: int = 100) -> np.ndarray:
    """出球顺序上的连号（相邻出球号码相差 ±1 的次数），仅用有顺序的期。"""
    out = np.zeros(NUM_BALLS)
    rows = hist.ordered[:upto][hist.order_known[:upto]]
    if rows.shape[0] == 0:
        return out
    rows = rows[-k:]
    for r in rows:
        for a, b in zip(r[:-1], r[1:]):
            if abs(int(a) - int(b)) == 1:
                out[int(a) - 1] += 1
                out[int(b) - 1] += 1
    return out


def dispersion(hist, upto: int, k: int = 30) -> float:
    """空间离散系数：近 k 期各分区占比的变异系数（越大说明越"偏区"）。"""
    occ = zone_counts(hist, upto, k)
    tot = occ.sum()
    if tot <= 0:
        return 0.0
    p = occ / tot
    mu = p.mean()
    return float(p.std() / mu) if mu > 1e-12 else 0.0


def tail_counts(hist, upto: int, k: int | None = None) -> np.ndarray:
    """尾数 0..9 的近 k 期出现次数。"""
    m = hist.mask[:upto] if k is None else recent(hist, upto, k)
    out = np.zeros(10)
    if m.size == 0:
        return out
    for d in range(10):
        out[d] = m[:, TAIL == d].sum()
    return out


def residue_counts(hist, upto: int, mod: int = 3, k: int | None = None) -> np.ndarray:
    """余数类（mod=3/4/5）各余数出现次数。"""
    m = hist.mask[:upto] if k is None else recent(hist, upto, k)
    out = np.zeros(mod)
    if m.size == 0:
        return out
    table = {3: MOD3, 4: MOD4, 5: MOD5}[mod]
    for r in range(mod):
        out[r] = m[:, table == r].sum()
    return out


def cooccurrence(hist, upto: int, lookback: int = 300) -> np.ndarray:
    """共现矩阵 (80,80)：某号开出时另一号也开出的条件频次（用于组合类）。"""
    m = hist.mask[:upto]
    if m.size == 0:
        return np.zeros((NUM_BALLS, NUM_BALLS))
    m = m[-lookback:]
    return (m.T @ m).astype(np.float64)


def markov_transition(hist, upto: int, order: int = 1, lookback: int | None = None) -> np.ndarray:
    """一阶状态转移：P(本期开出 j | 上 order 期开出 i) 的计数矩阵 (80,80)。

    order>1 时用"前 order 期任一期开出"的并集作为状态近似（高阶链的工程化降维）。
    """
    m = hist.mask[:upto]
    if lookback:
        m = m[-lookback:]
    T = np.zeros((NUM_BALLS, NUM_BALLS))
    if m.shape[0] <= order:
        return T
    for t in range(order, m.shape[0]):
        state = (m[t - order:t].sum(axis=0) > 0).astype(np.float64)
        T += np.outer(state, m[t])
    return T


def streak(hist, upto: int, max_len: int = 10) -> np.ndarray:
    """连出/断档长度：该号当前连续开出（正）或连续未开（负）的期数。"""
    m = hist.mask[:upto]
    out = np.zeros(NUM_BALLS)
    if m.size == 0:
        return out
    for j in range(NUM_BALLS):
        col = m[:, j] > 0
        if not col.any():
            out[j] = -min(m.shape[0], max_len)
            continue
        last = m.shape[0] - 1 - int(np.flatnonzero(col)[-1])
        if last > 0:
            out[j] = -min(last, max_len)
        else:
            run = 0
            t = m.shape[0] - 1
            while t >= 0 and m[t, j] > 0:
                run += 1
                t -= 1
            out[j] = min(run, max_len)
    return out


def hypergeometric_mean(n_expect: int = DRAW_SIZE) -> float:
    """理论期望命中数：从 80 里取 20，命中 n_expect 个选出号的期望 = n*20/80。"""
    return n_expect * DRAW_SIZE / NUM_BALLS
