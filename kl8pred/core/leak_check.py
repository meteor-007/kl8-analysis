# -*- coding: utf-8 -*-
"""无未来泄露自检：截断检验 + 篡改检验（两层）。

第一层 截断检验（原有）
------------------------
若 `scores(hist, t)` 真的只读了 [0,t)，那么 `scores(hist.slice_until(t), t)` 与
`scores(hist, t)` 必然相等（同随机种子时；有随机性的方法允许极小误差）。

它的盲区：如果"特征构造"阶段就用了 t 之后的数据、或用了全样本统计量
（全历史均值/分位数/最大最小值），两次调用会**同时**看到未来，
截断检验永远通过，看不出来。

第二层 篡改检验（新增）
------------------------
把 `hist.mask[t:]`、`hist.draws[t:]`（以及 `hist.ordered[t:]`）用确定性随机值整体替换，
得到 `hist_tampered`；`[0,t)` 一个字节都不动。于是对任何"只读过去"的实现，
`max|scores(hist, t) - scores(hist_tampered, t)| == 0`；
任何读到 t 及之后的实现（无论建模还是特征层）都会变分。

对带模型缓存的方法（ml 的 `_cache["model"]`、deep 的 `_cache` 元组），两次打分前都
清缓存 + 重置随机种子，保证两边都是"独立重训"，否则缓存命中会把篡改掩盖掉。

返回字段：既有 `key` / `name` / `max_abs_diff` / `issues` / `ok` 全部保留
（`max_abs_diff` 仍是截断检验的值，语义不变），新增字段一律追加：
`truncate_max_abs_delta` / `tamper_max_abs_delta` / `tamper_ok` / `checked_t` /
`tamper_checked_t` / `top20_overlap`。
"""
from __future__ import annotations

import sys

import numpy as np

from .contract import DRAW_SIZE, NUM_BALLS, sanitize
from .data import History

TAMPER_SEED = 20261221
EPS = 1e-6          # 浮点噪声容忍；与原有 ok 判据 max(tol, 1e-6) 一致


# ------------------------------------------------------------------ 工具
def _seed_all(seed: int) -> None:
    """重置 numpy / torch 的全局 RNG，让"两次独立重训"可比。"""
    try:
        np.random.seed(int(seed) % (2 ** 32 - 1))
    except Exception:                                    # noqa: BLE001
        pass
    torch = sys.modules.get("torch")                     # 不主动 import torch（很重）
    if torch is not None:
        try:
            torch.manual_seed(int(seed))
        except Exception:                                # noqa: BLE001
            pass


def _reset_model_cache(method) -> bool:
    """清掉方法自带的模型缓存，强制下一次 scores() 重训。"""
    cache = getattr(method, "_cache", None)
    if isinstance(cache, dict):
        if "model" in cache:
            cache["model"] = None
            cache["train_upto"] = -1
            return True
        return False
    if cache is not None:
        try:
            method._cache = None
            return True
        except Exception:                                # noqa: BLE001
            return False
    return False


def tampered_history(hist, t: int, seed: int = TAMPER_SEED):
    """把 t 及之后的 mask/draws/ordered 换成确定性随机值，[0,t) 保持不变。"""
    n = hist.n
    t = int(max(0, min(int(t), n)))
    mask = np.array(hist.mask, copy=True)
    draws = np.array(hist.draws, copy=True)
    ordered = np.array(hist.ordered, copy=True)
    rng = np.random.default_rng(int(seed))
    for i in range(t, n):
        cols = np.sort(rng.permutation(NUM_BALLS)[:DRAW_SIZE])
        row = np.zeros(NUM_BALLS, dtype=mask.dtype)
        row[cols] = 1.0
        mask[i] = row
        nums = (cols + 1).astype(draws.dtype)
        draws[i] = nums
        ordered[i] = rng.permutation(nums) if hist.order_known[i] else -1
    return History(
        periods=hist.periods.copy(),
        dates=list(hist.dates),
        ordinals=hist.ordinals.copy(),
        draws=draws,
        ordered=ordered,
        order_known=hist.order_known.copy(),
        mask=mask,
    )


def _max_abs_delta(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    return float(np.nanmax(np.abs(a - b)))


# ------------------------------------------------------------------ 第二层：篡改
def tamper_test(method, hist, t: int | None = None, seed: int = TAMPER_SEED,
                tol: float = 1e-9) -> dict:
    """篡改 t 之后的数据，要求 scores 逐位不变。返回 {"t","max_abs_delta","ok",...}。"""
    n = hist.n
    t = int(n - 1) if t is None else int(t)
    if t <= 1 or t > n:
        return {"t": t, "max_abs_delta": 0.0, "ok": True, "skipped": "t 超出可检验范围"}
    h2 = tampered_history(hist, t, seed=seed)
    try:
        _reset_model_cache(method)
        _seed_all(seed)
        a = sanitize(method.scores(hist, t))
        _reset_model_cache(method)
        _seed_all(seed)
        b = sanitize(method.scores(h2, t))
    except Exception as exc:                             # noqa: BLE001
        return {"t": t, "max_abs_delta": float("inf"), "ok": False,
                "error": f"{type(exc).__name__}: {exc}"}
    finally:
        # 绝不把「用篡改数据训出来的模型」留在方法里给后续回测/预测复用
        _reset_model_cache(method)
    if a.shape != b.shape:
        return {"t": t, "max_abs_delta": float("inf"), "ok": False,
                "error": f"形状不一致 {a.shape} vs {b.shape}"}
    delta = _max_abs_delta(a, b)
    return {"t": t, "max_abs_delta": delta, "ok": bool(delta <= max(tol, EPS))}


# ------------------------------------------------------------------ 第一层：截断
def truncate_test(method, hist, t: int, tol: float = 1e-9) -> dict:
    try:
        a = sanitize(method.scores(hist, t))
        b = sanitize(method.scores(hist.slice_until(t), t))
    except Exception as exc:                             # noqa: BLE001
        return {"t": t, "max_abs_delta": float("inf"), "top20_overlap": -1,
                "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if a.shape != b.shape:
        return {"t": t, "max_abs_delta": float("inf"), "top20_overlap": -1,
                "ok": False, "error": f"形状不一致 {a.shape} vs {b.shape}"}
    ra = np.argsort(-a, kind="stable")
    rb = np.argsort(-b, kind="stable")
    overlap = len(set(ra[:20].tolist()) & set(rb[:20].tolist()))
    delta = _max_abs_delta(a, b)
    ok = bool(overlap >= 15 and delta <= max(tol, EPS) and overlap == 20)
    return {"t": t, "max_abs_delta": delta, "top20_overlap": overlap, "ok": ok}


# ------------------------------------------------------------------ 合并
def check(method, hist, points: list[int] | None = None, tol: float = 1e-9,
          tamper: bool = True, tamper_points: list[int] | None = None,
          seed: int = TAMPER_SEED, max_tamper_points: int = 1) -> dict:
    """截断 + 篡改两层检验合并入口。ok = 两层都过。"""
    n = hist.n
    if not points:
        points = [max(80, n - 1), max(60, n - 20), max(40, n - 100)]

    worst = 0.0
    min_overlap = 20
    bad: list[str] = []
    checked: list[int] = []

    for t in points:
        t = int(t)
        if t <= 1 or t > n:
            continue
        r = truncate_test(method, hist, t, tol=tol)
        checked.append(t)
        if "error" in r:
            bad.append(f"t={t}: {r['error']}")
            continue
        worst = max(worst, r["max_abs_delta"])
        min_overlap = min(min_overlap, r["top20_overlap"])
        if r["top20_overlap"] < 15:
            bad.append(f"t={t}: 截断前后 top20 仅重合 {r['top20_overlap']}/20（疑似读到未来数据）")
        elif not r["ok"]:
            bad.append(f"t={t}: 截断前后 max|Δ|={r['max_abs_delta']:.3e}（疑似读到未来数据）")

    tamper_delta = 0.0
    tamper_ok = True
    tamper_checked: list[int] = []
    skipped: list[str] = []
    if tamper:
        if tamper_points is None:
            tamper_points = [max(checked)] if checked else [n - 1]
        use = [int(t) for t in tamper_points if 2 <= int(t) <= n][:max(1, max_tamper_points)]
        for t in use:
            r = tamper_test(method, hist, t=t, seed=seed, tol=tol)
            tamper_checked.append(t)
            if r.get("skipped"):
                skipped.append(f"t={t}: {r['skipped']}")
                continue
            tamper_delta = max(tamper_delta, r["max_abs_delta"])
            if not r["ok"]:
                tamper_ok = False
                bad.append(f"t={t}: 篡改 t 之后数据后 max|Δ|={r['max_abs_delta']:.3e}"
                           f"（特征层/模型层读到未来数据）")

    return {
        "key": method.key,
        "name": method.name,
        # ---- 既有字段（语义不变）----
        "max_abs_diff": worst,
        "issues": bad,
        "ok": bool(not bad and worst <= max(tol, EPS) and tamper_ok),
        # ---- 新增字段（只追加）----
        "truncate_max_abs_delta": worst,
        "tamper_max_abs_delta": tamper_delta,
        "tamper_ok": bool(tamper_ok),
        "checked_t": checked,
        "tamper_checked_t": tamper_checked,
        "top20_overlap": int(min_overlap),
        "tamper_skipped": skipped,
    }


def check_all(methods, hist, points=None, **kw) -> list[dict]:
    return [check(m, hist, points, **kw) for m in methods]
