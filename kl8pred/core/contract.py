# -*- coding: utf-8 -*-
"""方法契约：所有 27 种方法都实现同一个接口，便于统一回测与汇总。

    class MyMethod(Method):
        key = "hot_cold"          # 唯一英文 key（CLI 用）
        name = "冷热号分析法"       # 中文名（报告用）
        family = "statistical"    # statistical / markov / metaheuristic / ml / deep
        paper = "可选：一句话原理"
        def scores(self, hist, upto: int) -> np.ndarray:
            '''只允许读 hist 的 [0, upto) 行；返回长度 80 的分数，越大越看好。'''

铁律：
- `scores` 必须是纯函数式读取，**不得**使用 hist[t] 及之后的数据（回测靠它保证无未来泄露）。
- 返回 np.ndarray(float64, shape=(80,))；允许 NaN 但内部应先处理，最终会做 NaN→最低分处理。
- 分数只需保序，量纲任意；统一跑分前会做 min-max。
"""
from __future__ import annotations

import numpy as np

NUM_BALLS = 80
DRAW_SIZE = 20


class Method:
    key: str = ""
    name: str = ""
    family: str = "misc"
    paper: str = ""
    needs_order: bool = False      # 是否需要出球顺序（有序档案）
    cost: str = "low"              # low / mid / high，回测调度参考

    def __init__(self, **params):
        self.params = params

    # 子类实现
    def scores(self, hist, upto: int) -> np.ndarray:  # pragma: no cover - 接口
        raise NotImplementedError

    # 便捷：直接给前 k 个号
    def top_k(self, hist, upto: int, k: int = DRAW_SIZE) -> list[int]:
        s = sanitize(self.scores(hist, upto))
        return [int(x) + 1 for x in np.argsort(-s, kind="stable")[:k]]

    def __repr__(self) -> str:
        return f"<{self.key}:{self.name}>"


REGISTRY: dict[str, type[Method]] = {}

# 已停用（2026-12-27 用户决定：实盘 8 期 3.75–4.38 的一组先踢出）。
# 仍保留注册以便追溯与回测复核，但 build_all()/研报/每日流水默认跳过。
DISABLED: set[str] = {
    "mean_reversion_v2",
    "mc_v2",
    "catboost",
    "hypergeometric_v2",
    "pso",
    "transformer_gan",
}


def active_keys() -> list[str]:
    """当前启用（未被 DISABLED 剔除）的方法 key，保持注册顺序。"""
    return [k for k in REGISTRY if k not in DISABLED]


FAMILY_ORDER = ["statistical", "markov", "metaheuristic", "ml", "deep"]
FAMILY_CN = {
    "statistical": "统计与概率",
    "markov": "马尔可夫链",
    "metaheuristic": "元启发式优化",
    "ml": "机器学习",
    "deep": "深度学习",
}


def register(cls: type[Method]) -> type[Method]:
    if not cls.key:
        raise ValueError(f"{cls.__name__} 缺少 key")
    if cls.key in REGISTRY:
        raise ValueError(f"重复的方法 key: {cls.key}")
    REGISTRY[cls.key] = cls
    return cls


def sanitize(scores, fill: float | None = None) -> np.ndarray:
    """保证形状/类型正确，NaN、inf 按最低分处理。"""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if s.shape[0] != NUM_BALLS:
        raise ValueError(f"scores 长度应为 {NUM_BALLS}，实际 {s.shape[0]}")
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    if fill is not None:
        s = np.where(np.isfinite(s), s, fill)
    return s


def minmax(scores) -> np.ndarray:
    s = sanitize(scores)
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-12:
        return np.full(NUM_BALLS, 0.5)
    return (s - lo) / (hi - lo)


def softmax(scores, temperature: float = 1.0) -> np.ndarray:
    s = sanitize(scores) / max(temperature, 1e-6)
    s = s - s.max()
    e = np.exp(s)
    return e / e.sum()


def build_all(keys: list[str] | None = None, **params) -> list[Method]:
    """实例化方法；keys=None 表示全部。"""
    from . import methods_loader  # noqa: F401  (触发全部 methods 模块 import)
    if not REGISTRY:
        methods_loader.load_all()
    sel = list(REGISTRY) if not keys or keys == ["all"] else keys
    if keys and keys != ["all"]:
        off = [k for k in sel if k in DISABLED]
        if off:
            raise KeyError(f"已停用的方法：{off}（见 contract.DISABLED）")
    sel = [k for k in sel if k not in DISABLED]
    missing = [k for k in sel if k not in REGISTRY]
    if missing:
        raise KeyError(f"未知方法：{missing}；可用：{sorted(REGISTRY)}")
    return [REGISTRY[k](**params.get(k, {})) for k in sel]
