# -*- coding: utf-8 -*-
"""审计工具箱：所有审计 agent 共用，避免重复造轮子。

用法（在项目根 C:\\D-pan\\Dpanqianyi\\数据分析清单 下）：

    from audit_kit import hist, run, leak, band, random_band, dump, md_table

    H = hist()                            # 加载 2161 期
    rows = run(["lstm", "dbn"], steps=200)  # 统一回测，返回 dict
    leak(["lstm"])                        # 无泄露自检
    b = band("lstm", window=30, n=13)     # 滚动 30 期窗口分布（判断"单窗运气"）
    q = random_band(400, 200)             # 随机对照 200 期均值区间 (q025, q975)
    print(md_table(rows))                 # 直接贴进 Markdown
    dump("work/audit/_audit_x.json", rows)   # 原始数字落盘

命令行：

    python scripts\\audit_kit.py --keys lstm,dbn --steps 200 --out report\\_audit_x.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kl8pred.core import contract, methods_loader  # noqa: E402
from kl8pred.core.data import load_history  # noqa: E402
from kl8pred.core.evaluate import backtest  # noqa: E402
from kl8pred.core.leak_check import check  # noqa: E402

_HIST = None
_LOADED = False


def _ensure() -> None:
    global _LOADED
    if not _LOADED:
        methods_loader.load_all(force=True)
        _LOADED = True


def hist():
    """加载全量历史（2161 期），带缓存。"""
    global _HIST
    _ensure()
    if _HIST is None:
        _HIST = load_history()
    return _HIST


def method(key):
    _ensure()
    if key not in contract.REGISTRY:
        raise KeyError(f"未注册的方法 key：{key}（现有 {len(contract.REGISTRY)} 个）")
    return contract.REGISTRY[key]()


def run(keys, steps: int = 200, k: int = 20) -> dict:
    """对若干 key 跑统一口径回测，返回 {key: {...}}。"""
    H = hist()
    out = {}
    for key in keys:
        t0 = time.time()
        try:
            r = backtest(method(key), H, steps=steps, k=k)
            s = r.summary()
            if "error" in s:
                out[key] = {"error": s["error"]}
                continue
            out[key] = {
                "name": s["name"],
                "family": s["family"],
                "mean_hits": s["mean_hits"],
                "std_hits": s["std_hits"],
                "se": s["se"],
                "lift": s["lift"],
                "auc": s["mean_auc"],
                "min_hits": s["min_hits"],
                "max_hits": s["max_hits"],
                "stability": s["stability"],
                "coverage": s["coverage"],
                "periods": s["steps"],
                "block_size": s["block_size"],
                "se_block": s["se_block"],
                "errors": s["errors"],
                "seconds": round(time.time() - t0, 2),
            }
        except Exception as exc:  # noqa: BLE001
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


def leak(keys) -> dict:
    H = hist()
    out = {}
    for key in keys:
        r = check(method(key), H)
        out[key] = {
            "ok": bool(r["ok"]),
            "max_abs_diff": float(f"{r['max_abs_diff']:.3e}"),
            "issues": r["issues"],
        }
    return out


def band(key, window: int = 30, n: int = 13, k: int = 20) -> dict:
    """滚动窗口分布：从最近往前取 n 个 window 期窗口，各自回测。"""
    H = hist()
    m = method(key)
    vals = []
    for i in range(n):
        t = H.n - i * window
        if t - window < 400:
            break
        r = backtest(m, H.slice_until(t), steps=window, k=k)
        s = r.summary()
        if "error" in s:
            continue
        vals.append(round(float(s["mean_hits"]), 4))
    arr = np.array(vals, dtype=float)
    return {
        "key": key,
        "windows": vals,
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)), 4) if arr.size > 1 else None,
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "n": int(arr.size),
    }


def random_band(sims: int = 400, steps: int = 200, seed: int = 0) -> tuple:
    """随机对照：模拟 sims 次「每次 steps 期随机选 20 号」的均值分布，返回 (q025, q975)。"""
    rng = np.random.default_rng(seed)
    gaps = rng.hypergeometric(20, 60, 20, size=(sims, steps)).mean(axis=1)
    return float(np.quantile(gaps, 0.025)), float(np.quantile(gaps, 0.975))


def md_table(rows: dict) -> str:
    head = "| key | 方法 | 家族 | 命中 | lift | AUC | std | min/max | 耗时s | 错误 |\n|---|---|---|---|---|---|---|---|---|---|"
    body = []
    for key, r in rows.items():
        if "error" in r:
            body.append(f"| {key} | - | - | - | - | - | - | - | - | {r['error']} |")
            continue
        body.append(
            f"| {key} | {r['name']} | {r['family']} | {r['mean_hits']} | {r['lift']} | {r['auc']} | "
            f"{r['std_hits']} | {r['min_hits']}/{r['max_hits']} | {r['seconds']} | {r['errors']} |"
        )
    return head + "\n" + "\n".join(body)


def dump(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    print(f"已写入 {path}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", required=True, help="逗号分隔的 key，或 all")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    _ensure()
    keys = sorted(contract.REGISTRY) if args.keys == "all" else [k.strip() for k in args.keys.split(",") if k.strip()]
    rows = run(keys, steps=args.steps)
    print(md_table(rows))
    print("随机对照 200 期 95% 区间:", random_band())
    if args.out:
        dump(args.out, rows)
