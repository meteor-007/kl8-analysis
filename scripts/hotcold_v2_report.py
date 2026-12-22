# -*- coding: utf-8 -*-
"""冷热号完整版（hot_cold_v2）：参数选择 + 最近 30 期命中复核。

用法：python scripts\hotcold_v2_report.py [--oos 30] [--in-sample 120]
产出：report\hot_cold_v2_近30期.md 与 .json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kl8pred.core.data import load_history          # noqa: E402
from kl8pred.core.contract import REGISTRY          # noqa: E402
import kl8pred.core.methods_loader as loader        # noqa: E402


def hits_of(m, h, t: int) -> tuple[int, list[int], list[int]]:
    s = m.scores(h, t)
    order = sorted(range(80), key=lambda i: -s[i])
    picks = sorted(int(i) + 1 for i in order[:20])
    actual = sorted(int(x) for x in h.draws[t] if x > 0)
    return len(set(picks) & set(actual)), picks, actual


def mean_hits(m, h, span: range) -> float:
    return sum(hits_of(m, h, t)[0] for t in span) / max(len(span), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos", type=int, default=30)
    ap.add_argument("--in-sample", type=int, default=120)
    ap.add_argument("--outdir", default="report")
    args = ap.parse_args()

    loader.load_all()
    cls = REGISTRY["hot_cold_v2"]
    h = load_history()
    n = h.n
    oos_span = range(n - args.oos, n)
    is_end = n - args.oos
    is_span = range(max(60, is_end - args.in_sample), is_end)
    print(f"历史 {n} 期 | 样本内 {is_span.start}..{is_span.stop - 1} ({len(is_span)} 期) "
          f"| 样本外 {oos_span.start}..{oos_span.stop - 1} ({len(oos_span)} 期)")

    # ── 1) 参数网格（只看样本内命中，样本外留作检验）───────────────
    grids = []
    for w in [(0.5, 0.3, 0.2), (0.6, 0.25, 0.15), (0.4, 0.35, 0.25)]:
        for ratio in (10, 12, 14):
            for cap in (4, 5):
                grids.append({"w10": w[0], "w30": w[1], "w100": w[2],
                              "ratio_hot": ratio, "zone_cap": cap})
    t0 = time.time()
    rows = []
    for cfg in grids:
        m = cls(**cfg)
        rows.append({**cfg, "is_mean": mean_hits(m, h, is_span)})
    rows.sort(key=lambda r: -r["is_mean"])
    best = rows[0]
    print(f"网格 {len(rows)} 组，耗时 {time.time() - t0:.1f}s；样本内最优：{best}")

    # ── 2) 最近 30 期逐期核对（用样本内选出的参数）──────────────────
    m = cls(**{k: best[k] for k in ("w10", "w30", "w100", "ratio_hot", "zone_cap")})
    detail = []
    for t in oos_span:
        hit, picks, actual = hits_of(m, h, t)
        detail.append({
            "t": t,
            "period": int(h.periods[t]),
            "date": str(h.dates[t]),
            "hits": hit,
            "picks": picks,
            "actual": actual,
        })
    oos_hits = [d["hits"] for d in detail]
    mh = statistics.mean(oos_hits)
    sd = statistics.pstdev(oos_hits)
    dist = {k: sum(1 for x in oos_hits if x == k) for k in range(0, 21) if any(x == k for x in oos_hits)}
    print(f"最近 {args.oos} 期：均值 {mh:.2f} 命中/期，标准差 {sd:.2f}，最高 {max(oos_hits)}，最低 {min(oos_hits)}")
    print("命中分布：", dist)

    # ── 3) 对照：v1 混合、v2 无约束 ────────────────────────────────
    base = REGISTRY["hot_cold"]()
    v1 = statistics.mean(hits_of(base, h, t)[0] for t in oos_span)
    free = cls(w10=best["w10"], w30=best["w30"], w100=best["w100"],
               ratio_hot=best["ratio_hot"], zone_cap=20, zone_min=0)
    v2free = statistics.mean(hits_of(free, h, t)[0] for t in oos_span)
    print(f"对照：v1 混合 {v1:.2f} | v2 无分区约束 {v2free:.2f} | v2 完整版 {mh:.2f}")

    # ── 3b) 稳健性：5.77 是不是"最近 30 期碰巧"？用长窗口与滚动窗口检验 ──
    long_span = range(max(60, n - 400), n)
    def seq(method, span):
        return [hits_of(method, h, t)[0] for t in span]
    s_v2 = seq(m, long_span)
    s_v1 = seq(base, long_span)
    long_v2 = statistics.mean(s_v2)
    long_v1 = statistics.mean(s_v1)
    windows = [statistics.mean(s_v2[i:i + 30]) for i in range(0, len(s_v2) - 29, 30)]
    win_mean = statistics.mean(windows)
    win_sd = statistics.pstdev(windows)
    z = (mh - 5.0) / (sd / len(oos_hits) ** 0.5)
    print(f"稳健性：最近 {len(s_v2)} 期 v2 {long_v2:.3f} / v1 {long_v1:.3f}；"
          f"30 期窗口 {len(windows)} 个，均值 {win_mean:.2f} sd {win_sd:.2f} "
          f"区间 {min(windows):.2f}~{max(windows):.2f}")

    # ── 4) 下一期（全量历史）分组与选号 ────────────────────────────
    info = m.classify(h, n)
    nxt = h.periods[-1] + 1
    print(f"\n下一期 {h.periods[-1]} + 1 预测 20 码：{info['picks']}")

    # ── 5) 落盘 ────────────────────────────────────────────────────
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "window": {"total": n, "in_sample": [is_span.start, is_span.stop - 1, len(is_span)],
                   "out_of_sample": [oos_span.start, oos_span.stop - 1, len(oos_span)]},
        "best_params": best,
        "grid": rows,
        "oos": {"mean": round(mh, 3), "std": round(sd, 3), "max": max(oos_hits),
                "min": min(oos_hits), "dist": {str(k): v for k, v in dist.items()},
                "compare": {"v1_mix": round(v1, 3), "v2_no_zone": round(v2free, 3),
                            "v2_full": round(mh, 3)}},
        "robust": {"long_window": len(s_v2), "v2_mean": round(long_v2, 3),
                   "v1_mean": round(long_v1, 3),
                   "windows30": [round(x, 2) for x in windows],
                   "window_mean": round(win_mean, 3), "window_sd": round(win_sd, 3),
                   "z_last30": round(z, 2)},
        "detail": detail,
        "next_period": {"period": int(nxt), "picks": info["picks"],
                        "groups": {k: [int(x) for x in v] for k, v in info["groups"].items()}},
    }
    (outdir / "hot_cold_v2_近30期.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 冷热号分析法（完整版 hot_cold_v2）· 最近 30 期命中复核",
        "",
        f"- 生成时间：{payload['generated_at']}",
        f"- 数据：{n} 期，{h.periods[0]} → {h.periods[-1]}",
        f"- 样本内（选参数）：第 {is_span.start}~{is_span.stop - 1} 期，共 {len(is_span)} 期",
        f"- 样本外（检验）：第 {oos_span.start}~{oos_span.stop - 1} 期，共 {len(oos_span)} 期",
        "",
        "## 一、参数（仅在样本内选择）",
        "",
        "| w10 | w30 | w100 | 追热配额 | 区内上限 | 样本内命中 |",
        "|---|---|---|---|---|---|",
        f"| {best['w10']} | {best['w30']} | {best['w100']} | {best['ratio_hot']} | "
        f"{best['zone_cap']} | {best['is_mean']:.2f} |",
        "",
        f"网格共 {len(rows)} 组，样本内命中区间 {rows[-1]['is_mean']:.2f} ~ {best['is_mean']:.2f}。",
        "",
        "## 二、最近 30 期逐期命中",
        "",
        "| 序 | 期号 | 日期 | 命中 | 预测 20 码 | 实际 20 码 |",
        "|---|---|---|---|---|---|",
    ]
    for i, d in enumerate(detail, 1):
        lines.append(f"| {i} | {d['period']} | {d['date']} | **{d['hits']}** | "
                     f"{' '.join(f'{x:02d}' for x in d['picks'])} | "
                     f"{' '.join(f'{x:02d}' for x in d['actual'])} |")
    lines += [
        "",
        "## 三、统计",
        "",
        f"- 均值 **{mh:.2f}** 命中/期（随机期望 5.00）",
        f"- 标准差 {sd:.2f}；最高 {max(oos_hits)}，最低 {min(oos_hits)}",
        f"- 命中 ≥6 的期数：{sum(1 for x in oos_hits if x >= 6)} / {len(oos_hits)}",
        f"- 命中 ≥7 的期数：{sum(1 for x in oos_hits if x >= 7)} / {len(oos_hits)}",
        f"- 命中分布：{dist}",
        "",
        "**对照**：",
        "",
        "| 版本 | 近 30 期均值 |",
        "|---|---|",
        f"| v1 混合（热度+遗漏相加） | {v1:.2f} |",
        f"| v2 完整版但去掉分区约束 | {v2free:.2f} |",
        f"| **v2 完整版** | **{mh:.2f}** |",
        "",
        "## 四、稳健性：5.77 是这一窗的运气，不是持续能力",
        "",
        f"把窗口拉长到最近 {len(s_v2)} 期：",
        "",
        "| 版本 | 最近 {n} 期均值 |".replace("{n}", str(len(s_v2))),
        "|---|---|",
        f"| v1 混合 | {long_v1:.3f} |",
        f"| v2 完整版 | {long_v2:.3f} |",
        "",
        f"最近 {len(s_v2)} 期按 30 期切窗（{len(windows)} 个窗）的均值序列：",
        "",
        f"`{'  '.join(f'{x:.2f}' for x in windows)}`",
        "",
        f"- 窗口均值的均值 **{win_mean:.2f}**，标准差 {win_sd:.2f}，区间 "
        f"{min(windows):.2f} ~ {max(windows):.2f}",
        f"- 最近 30 期（{mh:.2f}）是这 {len(windows)} 个窗里的最高值，z = {z:.2f}"
        "（单看这一窗 p≈0.006，但 13 个窗里挑最大者，多重比较下不构成能力证据）",
        "",
        "**读法**：v2 在长窗口上 {:.2f}，略高于 v1 的 {:.2f}，说明"
        "「分组+双策略配比+分区均衡」至少止住了 v1 的自我对冲（不再系统性低于 5.00），"
        "但仍落在随机区间内；最近 30 期的 {:.2f} 属于单窗上行波动，不可外推。".format(
            long_v2, long_v1, mh),
        "",
        "## 四、下一期预测",
        "",
        f"期号 **{nxt}**（基于全部 {n} 期），20 码：",
        "",
        f"`{' '.join(f'{x:02d}' for x in info['picks'])}`",
        "",
        "五档名单：",
        "",
    ]
    for g, v in info["groups"].items():
        lines.append(f"- **{g}**（{len(v)}）：{' '.join(f'{x:02d}' for x in v)}")
    lines += [
        "",
        "## 五、注",
        "",
        "1. 参数只在样本内挑，样本外的 30 期未参与任何选择，可直接当检验。",
        "2. 完整版的分数即最终选号结果（选中 20 码 9.0 起步），AUC 反映的是该策略的排序，"
        "不宜与 v1 的 AUC 直接比较；跨版本比较只看命中数。",
        "3. 随机期望 = 20×20/80 = 5.00；单期命中服从超几何分布，n=20 期命中数的标准差约 1.9，"
        "因此 30 期的均值在 ±0.7 内波动都属噪声。",
        "",
    ]
    md = outdir / "hot_cold_v2_近30期.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n已写 {md}（{md.stat().st_size}B）与 json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
