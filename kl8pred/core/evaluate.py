# -*- coding: utf-8 -*-
"""走查回测：对每个方法在最近 steps 期上"只看过去、预测当期"，统计命中质量。

指标口径
--------
hits      预测 20 个号，实际命中几个（随机期望 = 20*20/80 = 5.0）
lift      hits / 5.0
precision 命中数 / 20（预测精度）
recall    命中数 / 20（因为两边都是 20 个，precision == recall）
auc       在 80 个号里，实际开出的号排位高于未开出的概率（0.5 = 无信息）
stability 相邻两期预测集合的 Jaccard，衡量方法输出是否稳定
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field

import numpy as np

from .contract import DRAW_SIZE, NUM_BALLS, Method, minmax, sanitize

RANDOM_EXPECT = DRAW_SIZE * DRAW_SIZE / NUM_BALLS   # 5.0


@dataclass
class Result:
    key: str
    name: str
    family: str
    steps: int
    hits: list[int] = field(default_factory=list)
    aucs: list[float] = field(default_factory=list)
    stability: list[float] = field(default_factory=list)
    coverage: int = 0
    elapsed: float = 0.0
    errors: list[str] = field(default_factory=list)
    last_scores: np.ndarray | None = None
    # 块相关修正：模型每 block_size 期才重训一次，相邻期不独立，
    # `se = std/sqrt(n)` 会低估真实标准误；se_block 用块均值法给出更保守的值。
    block_size: int = 1
    se_block: float = 0.0
    n_eff: float = 0.0

    @property
    def ok(self) -> bool:
        return bool(self.hits)

    def summary(self) -> dict:
        if not self.hits:
            return {"key": self.key, "name": self.name, "family": self.family,
                    "steps": 0, "error": self.errors[-1] if self.errors else "无有效结果"}
        h = np.asarray(self.hits, dtype=np.float64)
        mean = float(h.mean())
        se = float(h.std(ddof=1) / np.sqrt(max(len(h), 1))) if len(h) > 1 else 0.0
        bs, se_block, n_eff = _block_stats(h, self.block_size)
        return {
            "key": self.key,
            "name": self.name,
            "family": self.family,
            "steps": len(h),
            "mean_hits": round(mean, 4),
            "std_hits": round(float(h.std(ddof=1)) if len(h) > 1 else 0.0, 4),
            "se": round(se, 4),
            "lift": round(mean / RANDOM_EXPECT, 4),
            "min_hits": int(h.min()),
            "max_hits": int(h.max()),
            "mean_auc": round(float(np.mean(self.aucs)) if self.aucs else 0.5, 4),
            "stability": round(float(np.mean(self.stability)) if self.stability else 0.0, 4),
            "coverage": self.coverage,
            "elapsed_s": round(self.elapsed, 2),
            "errors": self.errors[:3],
            # ---- 新增（只追加，不改上面任何既有键）----
            "block_size": int(bs),
            "se_block": round(float(se_block), 4),
            "n_eff": round(float(n_eff), 4),
        }


def detect_block_size(method) -> int:
    """自动探测方法的"重训间隔"：ml.py 用 retrain_every，deep.py 用 retrain_gap。"""
    for attr in ("retrain_every", "retrain_gap", "block_size"):
        v = getattr(method, attr, None)
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv >= 1:
            return iv
    return 1


def _block_stats(hits, block_size: int):
    """块均值法：(block_size, se_block, n_eff)。

    把 hits 按 block_size 切成连续块（尾部不足一块也计入），
    se_block = std(block_means, ddof=1) / sqrt(n_blocks)。
    block_size<=1 或块数<2 时退化为原 se / len(hits)，保证字段恒有值。
    """
    h = np.asarray(hits, dtype=np.float64)
    n = int(h.size)
    bs = int(max(1, block_size))
    if bs <= 1 or n < 2:
        se = float(h.std(ddof=1) / np.sqrt(max(n, 1))) if n > 1 else 0.0
        return bs, se, float(n)
    means = np.array([h[i:i + bs].mean() for i in range(0, n, bs)], dtype=np.float64)
    n_blocks = int(means.size)
    if n_blocks < 2:
        return bs, float(h.std(ddof=1) / np.sqrt(max(n, 1))), float(n)
    se_block = float(means.std(ddof=1) / np.sqrt(n_blocks))
    return bs, se_block, float(n_blocks)


def _auc(scores: np.ndarray, actual: set[int]) -> float:
    """Mann-Whitney 形式的 AUC：正样本(开出) 得分高于负样本的概率。"""
    pos = np.array([scores[n - 1] for n in actual], dtype=np.float64)
    neg_mask = np.ones(NUM_BALLS, dtype=bool)
    neg_mask[[int(n) - 1 for n in actual]] = False   # 号码 1..80 → 下标 0..79
    neg = scores[neg_mask]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def backtest(method: Method, hist, steps: int = 200, k: int = DRAW_SIZE,
              collect_last: bool = True) -> Result:
    res = Result(key=method.key, name=method.name, family=method.family, steps=steps)
    res.block_size = detect_block_size(method)
    n = hist.n
    steps = int(max(1, min(steps, n - 60)))
    start = n - steps
    picked_union: set[int] = set()
    prev: set[int] = set()
    t0 = time.time()
    for t in range(start, n):
        try:
            s = sanitize(method.scores(hist, t))
            if float(np.ptp(s)) < 1e-12:
                # 全常数分数多半是方法内部异常被兜底吞掉，必须暴露出来
                raise ValueError("分数为常数（疑似内部异常被静默兜底）")
            order = np.argsort(-s, kind="stable")[:k]
            picks = {int(x) + 1 for x in order}
            actual = set(int(x) for x in hist.draws[t] if x > 0)
            res.hits.append(len(picks & actual))
            res.aucs.append(_auc(minmax(s), actual))
            if prev:
                res.stability.append(_jaccard(picks, prev))
            prev = picks
            picked_union |= picks
            if collect_last and t == n - 1:
                res.last_scores = s
        except Exception as exc:  # noqa: BLE001
            res.errors.append(f"t={t}: {type(exc).__name__}: {exc}")
            if len(res.errors) <= 2:
                traceback.print_exc()
    res.coverage = len(picked_union)
    res.elapsed = time.time() - t0
    return res


def backtest_many(methods: list[Method], hist, steps: int = 200, k: int = DRAW_SIZE,
                  steps_by_cost: dict[str, int] | None = None, progress=None) -> list[Result]:
    out: list[Result] = []
    for m in methods:
        st = steps
        if steps_by_cost:
            st = steps_by_cost.get(m.cost, steps)
        if progress:
            progress(f"  回测 {m.key:22s} steps={st:>4d} …")
        out.append(backtest(m, hist, steps=st, k=k))
    return out


def predict_next(method: Method, hist, k: int = DRAW_SIZE) -> dict:
    """用全部历史给出下一期推荐（不含未来，天然可用）。"""
    s = sanitize(method.scores(hist, hist.n))
    order = np.argsort(-s, kind="stable")
    picks = [int(x) + 1 for x in order[:k]]
    return {
        "key": method.key,
        "name": method.name,
        "picks": picks,
        "scores": {int(x) + 1: round(float(s[x]), 4) for x in order},
    }
