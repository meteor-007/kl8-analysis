# -*- coding: utf-8 -*-
"""批量明细报告：一次算多个方法的下期预测 + 最近 N 期命中 + 长窗口引用。

用法：
    python scripts\method_batch.py hot_cold naive_bayes mean_reversion
    python scripts\method_batch.py --recent 20 --title 统计族 hot_cold ...

产物：report\方法明细_批量_<标题>.md 与同名 .txt
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kl8pred.core.methods_loader as loader  # noqa: E402
from kl8pred.core.contract import REGISTRY  # noqa: E402
from kl8pred.core.data import load_history  # noqa: E402


def fmt(nums) -> str:
    return " ".join(f"{int(x) + 1:02d}" for x in nums)


def top20(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    return np.argsort(-s, kind="stable")[:20]


def zone_counts(nums) -> list[int]:
    n = np.asarray(nums, dtype=int)
    return [int(((n >= lo) & (n <= hi)).sum())
            for lo, hi in ((1, 10), (11, 20), (21, 30), (31, 40), (41, 50),
                           (51, 60), (61, 70), (71, 80))]


def load_bt() -> dict[str, dict]:
    p = ROOT / "report" / "backtest.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d.get("results") if isinstance(d, dict) else d
    return {str(r.get("key")): r for r in (rows or [])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="+")
    ap.add_argument("--recent", type=int, default=20)
    ap.add_argument("--title", default="批量")
    args = ap.parse_args()

    loader.load_all()
    h = load_history()
    N = h.n
    periods, dates, mask = h.periods, h.dates, h.mask
    k = max(1, min(args.recent, N - 30))
    bt = load_bt()
    ranked = sorted(bt.values(), key=lambda r: -float(r.get("mean_hits") or 0))
    rank = {str(r.get("key")): i + 1 for i, r in enumerate(ranked)}

    unknown = [x for x in args.keys if x not in REGISTRY]
    if unknown:
        print(f"未知方法：{unknown}")
        return 2

    # 预计算：每个方法的下期预测 + 最近 k 期命中
    calc = {}
    for key in args.keys:
        m = REGISTRY[key]()
        s_next = np.asarray(m.scores(h, N), dtype=float)
        pred = top20(s_next)
        hits = []
        for t in range(N - k, N):
            pr = top20(m.scores(h, t))
            hits.append(len(np.intersect1d(pr, np.flatnonzero(mask[t] > 0))))
        arr = np.asarray(hits, float)
        mean = float(arr.mean())
        sd = float(arr.std(ddof=1)) if k > 1 else 0.0
        se = sd / np.sqrt(k) if k > 1 else 0.0
        calc[key] = dict(m=m, pred=pred, s_next=s_next, hits=hits, mean=mean, sd=sd,
                         se=se, z=(mean - 5.0) / se if se > 0 else float("nan"))

    lines: list[str] = []
    add = lines.append
    add(f"# 方法明细批量报告 · {args.title}（{len(args.keys)} 法）")
    add("")
    add(f"> 生成 {dt.datetime.now():%Y-%m-%d %H:%M}｜数据 {N} 期，最新 {int(periods[-1])}（{dates[-1]}）"
        f"｜下期 {int(periods[-1]) + 1}｜回看 {k} 期")
    add("> 随机期望 5.00/期，单期 sd≈1.94；30 期 se≈0.35，200 期 se≈0.137。"
        "**任何 <0.5 的 lift、或 |z|<2 的窗口差异都按噪声处理。**")
    add("")

    add("## 总览")
    add("")
    add("| 方法 | 家族 | 下期前 6 号（按分数） | 和值 | 最大单区 | {k}期均值 | z | 200期均值 | 全库排名 |".replace("{k}", str(k)))
    add("|---|---|---|---|---|---|---|---|---|")
    for key in args.keys:
        c = calc[key]
        zc = zone_counts(c["pred"] + 1)
        add(f"| `{key}` {c['m'].name} | {c['m'].family} | {fmt(c['pred'][:6])} | "
            f"{int(np.sum(c['pred'] + 1))} | {max(zc)}/20 | **{c['mean']:.3f}** | {c['z']:+.2f} | "
            f"{float(bt.get(key, {}).get('mean_hits') or float('nan')):.3f} | "
            f"{rank.get(key, 0)}/{len(bt)} |")
    add("")

    for key in args.keys:
        c = calc[key]
        m = c["m"]
        srt = np.sort(c["s_next"])[::-1]
        add(f"## `{key}` · {m.name}")
        add("")
        add(f"- 家族 `{m.family}`｜成本 `{m.cost}`｜{m.paper}")
        add(f"- **下期 20 号**：`{' '.join(f'{p + 1:02d}' for p in sorted(c['pred']))}`")
        add(f"- 按分数排序：{fmt(c['pred'])}｜和值 {int(np.sum(c['pred'] + 1))}｜"
            f"奇偶 {int(((c['pred'] + 1) % 2 == 1).sum())}:{20 - int(((c['pred'] + 1) % 2 == 1).sum())}")
        zc = zone_counts(c["pred"] + 1)
        add(f"- 分区 8×10：{'-'.join(map(str, zc))}｜最大单区 {max(zc)}/20｜"
            f"和值偏离 {int(np.sum(c['pred'] + 1)) - 810:+d}（随机期望 810）")
        if max(zc) >= 8:
            add(f"- ⚠ **子集高度集中**：单区占据 {max(zc)}/20，实际每区只开 2.5 个（20/8），"
                f"这类名单的命中方差会明显放大，均值不一定低但单期波动极大")
        add(f"- 分数区间 {srt[0]:.4f} → {srt[19]:.4f}（第20）→ {srt[20]:.4f}（第21）"
            f"｜分差 {srt[19] - srt[20]:.4f}｜不同分值 {len(np.unique(np.round(c['s_next'], 12)))} 档")
        tie = np.flatnonzero(np.abs(c["s_next"] - srt[19]) < 1e-12)
        take = int((c["s_next"] > srt[19]).sum())
        if len(tie) > max(0, 20 - take):
            add(f"- ⚠ 边缘并列 {len(tie)} 个号同分，只取得走 {20 - take} 个（名单边缘任意）")
        add("")
        add(f"| 期号 | 日期 | 命中 | 命中号 |")
        add("|---|---|---|---|")
        for i, t in enumerate(range(N - k, N)):
            pr = top20(m.scores(h, t))
            inter = np.intersect1d(pr, np.flatnonzero(mask[t] > 0))
            add(f"| {int(periods[t])} | {dates[t]} | **{len(inter)}** | {fmt(inter) if len(inter) else '—'} |")
        add("")
        add(f"- {k} 期均值 **{c['mean']:.3f}**，sd {c['sd']:.3f}，z = **{c['z']:+.2f}**，"
            f"区间 {int(min(c['hits']))}–{int(max(c['hits']))}，≥7 的 {sum(1 for x in c['hits'] if x >= 7)} 期")
        r = bt.get(key)
        if r:
            add(f"- 200 期：均值 **{float(r['mean_hits']):.3f}**（se {float(r['se']):.3f}，"
                f"sd {float(r['std_hits']):.3f}，AUC {float(r['mean_auc']):.4f}，"
                f"稳定性 {float(r.get('stability') or 0):.3f}），全库第 {rank.get(key)}/{len(bt)}")
        add("")

    add("## 结论纪律")
    add("")
    add("- 上表「下期 20 号」只是方法排序取前 20，不代表有效；有效性只看 200 期均值与滚动窗口分布。")
    add("- 30 期内 z 在 ±2 内的波动全部按噪声处理，不要据此挑方法。")
    add("- 命中号与落选号可在 `方法明细_<key>.md`（单方法版）里逐期核对。")

    out = ROOT / "report" / f"方法明细_批量_{args.title}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".txt").write_text(text, encoding="utf-8")
    print(text[:1200])
    print(f"[已写入] {out}（{len(text)} 字符）与同名 .txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
