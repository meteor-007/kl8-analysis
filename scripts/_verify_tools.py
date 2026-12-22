# -*- coding: utf-8 -*-
"""工具链验收：对 8 个代表方法跑 leak_check.check() 的两层检验（截断 + 篡改）。

用法（项目根执行）：
    python scripts\\_verify_tools.py
    python scripts\\_verify_tools.py --methods markov_k,lstm --t 2150 --timeout 200

输出：
    report\\_verify_tools.json  （每方法 truncate/tamper 的 max|Δ|、ok、耗时、是否超时）
    控制台一张表。

说明：ml/deep 方法每次打分都要重训模型，篡改检验会「清缓存 + 重置种子」后各训一次，
所以单方法耗时约为普通回测的 2 倍；超过 --timeout 的方法记为「未测（超时）」，不编数字。
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_METHODS = ["markov_k", "hot_cold_v2", "spatial_v2", "mean_reversion_v2",
                   "mc_v2", "clamp_number_v2", "random_forest", "lstm"]
REPORTS = ROOT / "report"


# ---------------------------------------------------------------- 正控：故意泄露
class _GlobalStatMethod:
    """正控 1：用**全样本**统计量（旧截断检验的盲区）。截断前后都一样，篡改后会变。"""

    key = "__ctl_global_stat"
    name = "正控：全样本统计量（特征层泄露）"
    family = "ctl"

    def scores(self, hist, upto):
        import numpy as np

        from kl8pred.core.contract import NUM_BALLS

        base = hist.mask.mean(axis=0).astype("float64")      # 全历史，含未来
        return base + 1e-6 * np.arange(NUM_BALLS)


class _FutureRowMethod:
    """正控 2：直接读第 upto 期的开奖（模型层泄露）。两种检验都该抓到。"""

    key = "__ctl_future_row"
    name = "正控：直接读当期开奖（模型层泄露）"
    family = "ctl"

    def scores(self, hist, upto):
        import numpy as np

        from kl8pred.core.contract import NUM_BALLS

        row = hist.mask[min(int(upto), hist.n - 1)]
        return row.astype("float64") + 1e-6 * np.arange(NUM_BALLS)


class _CachedGlobalMethod:
    """正控 3：像 ml/deep 一样**缓存**全样本统计量（真实的截断盲区）。

    第一次调用用全量 hist 算一次均值存进 `_cache`，之后（含被截断的调用）直接复用
    ——截断检验两次拿到同一个缓存值，**永远通过**（这就是原缺陷 A）；
    篡改检验会清 `_cache` 强制重算，于是能从"篡改后的未来数据"算出不同的分。
    """

    key = "__ctl_cached_global"
    name = "正控：缓存全样本统计量（截断盲区）"
    family = "ctl"

    def __init__(self):
        self._cache = {"model": None, "train_upto": -1}

    def scores(self, hist, upto):
        import numpy as np

        from kl8pred.core.contract import NUM_BALLS

        c = self._cache
        if c["model"] is None:                    # 只在"重训"时算特征
            c["model"] = hist.mask.mean(axis=0).astype("float64")
            c["train_upto"] = int(upto)
        return c["model"] + 1e-6 * np.arange(NUM_BALLS)


def positive_control(hist, t: int, seed: int) -> list[dict]:
    """跑两个已知泄露的假方法，证明 tamper 检验不是"永远通过"。"""
    from kl8pred.core.leak_check import check

    out = []
    for m in (_GlobalStatMethod(), _FutureRowMethod(), _CachedGlobalMethod()):
        r = check(m, hist, points=[t], tamper_points=[t], seed=seed)
        out.append({"key": m.key, "name": m.name, "t": t,
                    "truncate_max_abs_delta": r["truncate_max_abs_delta"],
                    "tamper_max_abs_delta": r["tamper_max_abs_delta"],
                    "ok": r["ok"], "issues": r["issues"]})
    return out


def _utf8() -> None:
    """控制台按 UTF-8 输出（否则中文在 cp936 管道里是乱码）。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                     # noqa: BLE001
            pass


def _worker(key: str, t: int | None, seed: int, q) -> None:  # pragma: no cover - 子进程
    try:
        _utf8()
        from kl8pred.core import methods_loader
        from kl8pred.core.contract import build_all
        from kl8pred.core.data import load
        from kl8pred.core.leak_check import check

        errs = methods_loader.load_all()          # 不调用它 REGISTRY 是空的
        hist = load()
        tt = int(hist.n - 5) if t is None else int(t)
        m = build_all([key])[0]
        t0 = time.time()
        r = check(m, hist, points=[tt], tamper_points=[tt], seed=seed)
        r["elapsed_s"] = round(time.time() - t0, 2)
        r["t"] = tt
        r["status"] = "ok"
    except Exception as exc:                       # noqa: BLE001
        r = {"key": key, "status": "error", "error": f"{type(exc).__name__}: {exc}"}
    q.put(r)


def run_one(key: str, t: int | None, seed: int, timeout: float) -> dict:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(key, t, seed, q), daemon=True)
    t0 = time.time()
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join(5)
        return {"key": key, "status": "timeout", "elapsed_s": round(time.time() - t0, 1),
                "note": f"未测：超过 {timeout:.0f}s 未完成（ml/deep 需重训两次）"}
    try:
        r = q.get_nowait()
    except Exception:                              # noqa: BLE001
        r = {"key": key, "status": "error", "error": "子进程无返回（可能崩溃）"}
    r.setdefault("elapsed_s", round(time.time() - t0, 1))
    return r


def main() -> int:
    _utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    ap.add_argument("--t", type=int, default=None, help="检验点，默认 n-5")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--timeout", type=float, default=300.0, help="单方法超时秒数（默认 300）")
    ap.add_argument("--out", default=str(REPORTS / "_verify_tools.json"))
    args = ap.parse_args()

    keys = [k.strip() for k in args.methods.split(",") if k.strip()]

    from kl8pred.core.data import load

    hist = load()
    tt = int(hist.n - 5) if args.t is None else int(args.t)
    args.t = tt

    # ---- 正控：先证明这套检验能抓到泄露，再谈"方法通过" ----
    ctl = positive_control(hist, tt, args.seed)
    print(f"正控（故意泄露的假方法，t={tt}）：")
    print(f"{'正控':34s}{'truncate|Δ|':>14s}{'tamper|Δ|':>14s}{'判定':>8s}")
    for c in ctl:
        print(f"{c['name'][:32]:34s}{c['truncate_max_abs_delta']:>14.3e}"
              f"{c['tamper_max_abs_delta']:>14.3e}{('抓到' if not c['ok'] else '漏过'):>8s}")
    print()

    rows: list[dict] = []
    print(f"leak_check 双层检验：{len(keys)} 个方法，t={args.t or 'n-5'}，单方法超时 {args.timeout:.0f}s")
    print(f"{'方法':22s}{'t':>6s}{'truncate|Δ|':>14s}{'tamper|Δ|':>14s}{'ok':>5s}{'秒':>8s}")
    for k in keys:
        r = run_one(k, args.t, args.seed, args.timeout)
        rows.append(r)
        if r.get("status") in ("timeout", "error"):
            msg = r.get("note") or r.get("error") or r["status"]
            print(f"{k:22s}{'-':>6s}{'-':>14s}{'-':>14s}{'--':>5s}{r.get('elapsed_s', 0):>8.1f}  {msg}")
            continue
        print(f"{k:22s}{r.get('t', 0):>6d}{r.get('truncate_max_abs_delta', 0.0):>14.3e}"
              f"{r.get('tamper_max_abs_delta', 0.0):>14.3e}"
              f"{('OK' if r.get('ok') else 'FAIL'):>5s}{r.get('elapsed_s', 0):>8.1f}")
        for issue in r.get("issues") or []:
            print(f"    ← {issue}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": args.seed,
        "timeout_s": args.timeout,
        "positive_control": ctl,
        "methods": rows,
    }
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for r in rows if r.get("ok"))
    tested = sum(1 for r in rows if r.get("status") == "ok")
    print(f"\n通过 {ok}/{tested}（未测/出错 {len(rows) - tested}）；明细写入 {args.out}")
    return 0 if ok == tested and tested == len(rows) else 3


if __name__ == "__main__":                          # pragma: no cover
    mp.freeze_support()
    raise SystemExit(main())
