# -*- coding: utf-8 -*-
"""命令行入口：列出方法、回测、给出下期推荐、生成报告。

    python -m kl8pred.run list
    python -m kl8pred.run backtest --methods all --steps 200
    python -m kl8pred.run predict --methods all
    python -m kl8pred.run report                       # 用最近一次回测结果出报告
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "report"
RANDOM_EXPECT = 5.0

# 按方法成本分配回测步数（CPU 预算）：深度 60 期、元启发式/树模型 100 期、纯统计 200 期
STEPS_BY_COST = {"high": 60, "mid": 100, "low": 200}


def _utf8() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


def _load():
    from kl8pred.core import data, methods_loader  # noqa: F401
    from kl8pred.core.contract import REGISTRY
    errs = methods_loader.load_all()
    hist = data.load()
    return hist, REGISTRY, errs


def _fmt_se_blk(v):
    """se_block → 3 位小数；字段缺失/非法时打印 '-'（兼容旧 json）。"""
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "-"


def _fmt_n_eff(v):
    """n_eff → 整数（若为整数值）或 1 位小数；字段缺失/非法时打印 '-'。"""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    return f"{int(round(f)):d}" if abs(f - round(f)) < 1e-6 else f"{f:.1f}"


def _tamper_text(r: dict) -> str:
    """leak 结果里的篡改检测摘要；字段不存在则返回空串（不报错）。"""
    if not isinstance(r, dict):
        return ""
    has_delta = "tamper_max_abs_delta" in r
    has_ok = "tamper_ok" in r
    if not (has_delta or has_ok):
        return ""
    if r.get("tamper_skipped"):
        return "  tamper=跳过"
    delta = r.get("tamper_max_abs_delta")
    if delta is None:
        return ""
    ok = r.get("tamper_ok")
    tag = "OK" if ok else ("FAIL" if has_ok else "?")
    try:
        return f"  tamper={tag}({float(delta):.2e})"
    except (TypeError, ValueError):
        return f"  tamper={tag}"


def cmd_list(args) -> int:
    from kl8pred.core.contract import DISABLED, FAMILY_CN, FAMILY_ORDER
    hist, reg, errs = _load()
    print(f"数据：{hist.n} 期（{hist.periods[0]} ~ {hist.periods[-1]}），有出球顺序 {int(hist.order_known.sum())} 期")
    active = {k: c for k, c in reg.items() if k not in DISABLED}
    print(f"启用方法 {len(active)} 个（已停用 {len(reg) - len(active)} 个：{', '.join(sorted(DISABLED & set(reg)))}）：")
    for fam in FAMILY_ORDER:
        keys = [k for k, c in active.items() if c.family == fam]
        if not keys:
            continue
        print(f"\n[{FAMILY_CN.get(fam, fam)}] {len(keys)} 个")
        for k in sorted(keys):
            c = reg[k]
            print(f"  {k:26s} {c.name:28s} cost={c.cost:<4s} {c.paper}")
    if errs:
        print("\n装载失败：")
        for m, e in errs.items():
            print(f"  {m}: {e}")
    return 0


def cmd_backtest(args) -> int:
    from kl8pred.core.contract import build_all
    from kl8pred.core.evaluate import backtest, backtest_many

    hist, reg, errs = _load()
    methods = build_all(args.methods)
    steps = args.steps
    if steps == 0:
        plan = "、".join(f"{k}={v}期" for k, v in STEPS_BY_COST.items())
        print(f"回测 {len(methods)} 个方法（按成本分配步数：{plan}；随机期望命中 {RANDOM_EXPECT}/20）……")
    else:
        print(f"回测 {len(methods)} 个方法 × 最近 {steps} 期（随机期望命中 {RANDOM_EXPECT}/20）……")
    t0 = time.time()
    if steps == 0:      # 按 cost 自动分配
        results = [backtest(m, hist, steps=STEPS_BY_COST.get(m.cost, 200)) for m in methods]
    else:
        results = backtest_many(methods, hist, steps=steps)
    rows = [r.summary() for r in results]
    rows.sort(key=lambda d: d.get("mean_hits", -1), reverse=True)

    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": {"periods": int(hist.n), "latest": int(hist.periods[-1]),
                 "ordered_periods": int(hist.order_known.sum())},
        "random_expect": RANDOM_EXPECT,
        "load_errors": errs,
        "results": rows,
    }
    out = Path(args.out) if args.out else REPORTS / "backtest.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'':4s}{'方法':28s}{'命中':>8s}{'lift':>8s}{'AUC':>8s}{'稳定':>8s}"
          f"{'se_blk':>9s}{'n_eff':>7s}{'覆盖':>6s}{'秒':>7s}")
    for i, r in enumerate(rows, 1):
        if "error" in r:
            print(f"{i:<4d}{r['name'][:26]:28s}   ERROR  {r['error'][:40]}")
            continue
        print(f"{i:<4d}{r['name'][:26]:28s}{r['mean_hits']:>8.2f}{r['lift']:>8.3f}"
              f"{r['mean_auc']:>8.3f}{r['stability']:>8.2f}"
              f"{_fmt_se_blk(r.get('se_block')):>9s}{_fmt_n_eff(r.get('n_eff')):>7s}"
              f"{r['coverage']:>6d}{r['elapsed_s']:>7.1f}")
    print(f"\n共耗时 {time.time() - t0:.1f}s，结果写入 {out}")
    if errs:
        print("注意：以下模块装载失败，相关方法未参与回测：")
        for m, e in errs.items():
            print(f"  {m}: {e}")
    (REPORTS / "last_backtest_path.txt").write_text(str(out), encoding="utf-8")
    return 0


def cmd_predict(args) -> int:
    from kl8pred.core.contract import build_all, minmax, sanitize
    from kl8pred.core.evaluate import predict_next

    hist, reg, errs = _load()
    methods = build_all(args.methods)
    per = []
    agg = np.zeros(80)
    ok = 0
    for m in methods:
        try:
            r = predict_next(m, hist)
            per.append({"key": r["key"], "name": r["name"], "picks": r["picks"]})
            agg += minmax(sanitize(m.scores(hist, hist.n)))
            ok += 1
        except Exception as exc:  # noqa: BLE001
            per.append({"key": m.key, "name": m.name, "error": f"{type(exc).__name__}: {exc}"})
    agg /= max(ok, 1)
    order = np.argsort(-agg, kind="stable")
    consensus = [int(x) + 1 for x in order[:20]]
    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "latest_period": int(hist.periods[-1]),
        "consensus_top20": consensus,
        "consensus_scores": {int(x) + 1: round(float(agg[x]), 4) for x in order},
        "per_method": per,
        "load_errors": errs,
    }
    out = Path(args.out) if args.out else REPORTS / "next_prediction.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"基于全部 {hist.n} 期（最新 {hist.periods[-1]}）的下一期共识推荐：")
    print("  " + " ".join(f"{n:02d}" for n in consensus))
    print(f"\n参与方法 {ok}/{len(methods)}；明细写入 {out}")
    return 0


def cmd_report(args) -> int:
    from kl8pred.report import build_report
    return build_report(Path(args.backtest) if args.backtest else None)


def cmd_leak(args) -> int:
    from kl8pred.core.contract import build_all
    from kl8pred.core.leak_check import check

    hist, reg, errs = _load()
    methods = build_all(args.methods)
    print(f"无泄露自检：{len(methods)} 个方法（截断历史后分数应保持一致）……")
    bad = 0
    rows = []
    for m in methods:
        r = check(m, hist)
        flag = "OK " if r["ok"] else "FAIL"
        if not r["ok"]:
            bad += 1
        rows.append({"key": m.key, "name": m.name, "ok": bool(r["ok"]),
                     "max_abs_diff": float(r["max_abs_diff"]),
                     "top20_overlap": int(r.get("top20_overlap", -1)),
                     "tamper_ok": r.get("tamper_ok"),
                     "tamper_max_abs_delta": r.get("tamper_max_abs_delta"),
                     "tamper_skipped": list(r.get("tamper_skipped") or []),
                     "issues": list(r.get("issues") or [])})
        print(f"  [{flag}] {m.key:24s} max|Δ|={r['max_abs_diff']:.2e}"
              + _tamper_text(r)
              + ("" if r["ok"] else "  ← " + "; ".join(r["issues"][:2])))
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "leak_check.json").write_text(json.dumps({
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "periods": int(hist.n), "total": len(methods), "passed": len(methods) - bad,
        "methods": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n通过 {len(methods) - bad}/{len(methods)}")
    return 0 if bad == 0 else 3


def main(argv: list[str] | None = None) -> int:
    _utf8()
    ap = argparse.ArgumentParser(description="快乐8 预测分析系统")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="列出全部方法")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("backtest", help="走查回测")
    p.add_argument("--methods", nargs="+", default=["all"])
    p.add_argument("--steps", type=int, default=200, help="回测期数；0=按方法成本自动")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("predict", help="下一期推荐")
    p.add_argument("--methods", nargs="+", default=["all"])
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("report", help="生成 Markdown/图表报告")
    p.add_argument("--backtest", default=None)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("leak", help="无未来泄露自检")
    p.add_argument("--methods", nargs="+", default=["all"])
    p.set_defaults(func=cmd_leak)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
