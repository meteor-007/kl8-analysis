# -*- coding: utf-8 -*-
"""报告生成：把回测 JSON 变成人类可读的 Markdown + 图表 + Excel。

口径提醒（报告里也必须写）：
随机选 20 个号的期望命中 = 5.0；命中数的波动来自超几何分布，
标准差 ≈ sqrt(20 * 0.25 * 0.75 * (60/79)) ≈ 1.69，所以单期 8 命中也完全可能是运气。
判断"有没有信息"要看的是 mean_hits 的置信区间是否整体高于 5.0，以及 AUC 是否稳定 > 0.5。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "report"


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """比例的 Wilson 区间（用于命中率）。"""
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def make_chart(rows: list[dict], out: Path) -> Path | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except Exception:  # noqa: BLE001
        return None

    # 中文字体：Windows 自带 微软雅黑 / 黑体
    for name in ("Microsoft YaHei", "SimHei", "DengXian"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [name]
            break
        except Exception:  # noqa: BLE001
            continue
    plt.rcParams["axes.unicode_minus"] = False

    ok = [r for r in rows if "mean_hits" in r]
    ok.sort(key=lambda d: d["mean_hits"])
    labels = [r["name"] for r in ok]
    hits = [r["mean_hits"] for r in ok]
    aucs = [r["mean_auc"] for r in ok]

    fig, axes = plt.subplots(1, 2, figsize=(13, max(5.0, 0.26 * len(ok) + 1.5)))
    ax = axes[0]
    colors = ["#c0392b" if h > 5.15 else "#7f8c8d" if h >= 4.85 else "#2c3e50" for h in hits]
    ax.barh(labels, hits, color=colors)
    ax.axvline(5.0, color="#27ae60", linestyle="--", linewidth=1.2, label="随机期望 5.0")
    ax.axvspan(4.93, 5.07, color="#27ae60", alpha=0.10, linewidth=0)
    ax.set_xlabel("平均命中数（每期选 20 个）")
    ax.set_title(f"{len(ok)} 个方法：平均命中数")
    ax.set_xlim(4.2, max(5.4, max(hits) + 0.1))
    ax.legend(loc="lower right", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)

    ax = axes[1]
    ax.barh(labels, aucs, color="#2980b9")
    ax.axvline(0.5, color="#27ae60", linestyle="--", linewidth=1.2, label="无信息 0.5")
    ax.set_xlim(0.46, 0.54)
    ax.set_xlabel("AUC（开出号排位高于未开号）")
    ax.set_title("区分度：AUC")
    ax.legend(loc="lower right", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def build_report(path: Path | None = None) -> int:
    paths = [p for p in ([path] if path else []) if p and p.exists()]
    if not paths:
        last = REPORTS / "last_backtest_path.txt"
        cand = Path(last.read_text(encoding="utf-8").strip()) if last.exists() else REPORTS / "backtest.json"
        if not cand.exists():
            print("没有回测结果，先跑 python -m kl8pred.run backtest")
            return 1
        paths = [cand]
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    rows = payload.get("results", [])
    data_info = payload.get("data", {})
    ok = [r for r in rows if "mean_hits" in r]
    fail = [r for r in rows if "mean_hits" not in r]
    # 防呆：单法回测（--methods <key>）会把指针指向只有 1 条结果的 json，
    # 直接生成报告会得到"1 类方法"的伪报告，且 图表/结论全部失真。这里显式告警。
    if len(ok) < 10:
        src = paths[0]
        print(f"[警告] 本次报告只有 {len(ok)} 个方法（来源 {src.name}）。"
              f"若你刚跑过单法回测，请把 report\\last_backtest_path.txt 指回 report\\backtest.json，"
              f"或执行 `python -m kl8pred.run report --backtest report\\backtest.json` 生成全量报告。")
    ok.sort(key=lambda d: d["mean_hits"], reverse=True)

    chart = make_chart(rows, REPORTS / "chart_compare.png")

    fam_cn = {"statistical": "统计与概率", "markov": "马尔可夫链",
              "metaheuristic": "元启发式优化", "ml": "机器学习", "deep": "深度学习"}
    fam_stats = {}
    for r in ok:
        fam_stats.setdefault(r["family"], []).append(r["mean_hits"])

    lines: list[str] = []
    a = lines.append
    a(f"# 快乐8 预测分析：{len(ok)} 类方法走查回测报告")
    a("")
    a(f"- 生成时间：{payload.get('generated_at', '-')}")
    a(f"- 数据：{data_info.get('periods', '-')} 期（截至 {data_info.get('latest', '-')} 期），"
      f"其中有出球顺序 {data_info.get('ordered_periods', '-')} 期")
    a(f"- 随机基线：每期选 20 个号，**期望命中 5.0 个**（超几何分布，标准差 ≈ 1.69）")
    a(f"- 有效方法：{len(ok)} 个；失败/跳过：{len(fail)} 个")
    a("")
    a("## 一、总排名（按平均命中数）")
    a("")
    a("| # | 方法 | 族 | 回测期数 | 平均命中 | lift | 95% 区间 | AUC | 稳定性 | 耗时(s) |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(ok, 1):
        lo, hi = r["mean_hits"] - 1.96 * r["se"], r["mean_hits"] + 1.96 * r["se"]
        a(f"| {i} | {r['name']} | {fam_cn.get(r['family'], r['family'])} | {r['steps']} | "
          f"**{r['mean_hits']:.2f}** | {r['lift']:.2f}× | {lo:.2f} ~ {hi:.2f} | "
          f"{r['mean_auc']:.3f} | {r['stability']:.2f} | {r['elapsed_s']:.1f} |")
    a("")
    if fail:
        a("未产出结果的方法：")
        for r in fail:
            a(f"- {r['name']}（{r['key']}）：{r.get('error', '未知')}")
        a("")

    a("## 二、按方法族汇总")
    a("")
    a("| 族 | 方法数 | 平均命中 | 平均 lift |")
    a("|---|---|---|---|")
    for fam, vals in sorted(fam_stats.items(), key=lambda kv: -np.mean(kv[1])):
        a(f"| {fam_cn.get(fam, fam)} | {len(vals)} | {np.mean(vals):.2f} | {np.mean(vals) / 5.0:.2f}× |")
    a("")

    a("## 三、结论（先看这段）")
    a("")
    best = ok[0] if ok else None
    if best:
        lo, hi = best["mean_hits"] - 1.96 * best["se"], best["mean_hits"] + 1.96 * best["se"]
        better = [r for r in ok if r["mean_hits"] - 1.96 * r["se"] > 5.0]
        a(f"1. 最好的是 **{best['name']}**：{best['mean_hits']:.2f} 命中/期（lift {best['lift']:.2f}×，"
          f"95% 区间 {lo:.2f}~{hi:.2f}）。")
        a(f"2. 95% 置信区间**整体高于 5.0** 的方法共 {len(better)} 个"
          + ("：" + "、".join(r["name"] for r in better[:8]) + "。" if better else " —— 即没有一个方法的优势超出随机波动。"))
        a(f"3. AUC 中位数 {np.median([r['mean_auc'] for r in ok]):.3f}（0.5 = 完全没有区分度）；"
          f"AUC > 0.52 的方法：{sum(1 for r in ok if r['mean_auc'] > 0.52)} 个。")
        a("4. 命中数服从超几何分布，单期高出 2~3 个常见；判断方法优劣必须看**多期均值 + 置信区间 + AUC 三者是否同时成立**。")
        a("5. 回测期数按方法成本分配（深度 60 / 元启发式与树模型 100 / 纯统计 200），"
          "步数不同的方法区间宽窄不同，跨族比较请看 lift、AUC 和区间是否整体越线，不要只看排名先后。")
    a("")
    a("> 说明：快乐8 每期独立随机，理论上任何方法的期望命中都是 5.0（20×20/80）。"
      "本报告的价值在于**用同一口径证伪/证实**：若某方法置信区间稳定高于 5.0，"
      "要么是数据里真存在可利用的结构，要么（更常见）是无泄露检查没做干净的算法偏差。")
    a("")

    if chart:
        a("## 四、图表")
        a("")
        a(f"![方法对比]({chart.name})")
        a("")

    leak = REPORTS / "leak_check.json"
    if leak.exists():
        try:
            lk = json.loads(leak.read_text(encoding="utf-8"))
            a("## 五、无泄露自检")
            a("")
            a(f"- 检查时间：{lk.get('checked_at', '-')}；通过 **{lk.get('passed')}/{lk.get('total')}**")
            a("- 做法：把历史截断到 t 前后各建一次实例，同一期分数必须完全一致（max|Δ| 应为 0）；"
              "实际最大偏差 "
              + f"{max((m['max_abs_diff'] for m in lk.get('methods', [])), default=0.0):.1e}。")
            a("- 全部通过说明方法没有偷看未来数据；若某些方法区间仍高于 5.0，才需要怀疑实现里的隐性偏差。")
            a("")
        except Exception:  # noqa: BLE001
            pass

    a("## 六、复现")
    a("")
    a("```bat")
    a("python -m kl8pred.run backtest --methods all --steps 0   # 0 = 按成本自动分配步数")
    a("python -m kl8pred.run leak     --methods all             # 无泄露自检")
    a("python -m kl8pred.run report                             # 本报告 + 图表 + Excel")
    a("```")
    a("")
    a("指标定义见 `kl8pred/core/evaluate.py`；方法实现见 `kl8pred/methods/`。")

    md = REPORTS / "报告.md"
    md.write_text("\n".join(lines), encoding="utf-8")

    # Excel
    try:
        from openpyxl import Workbook
        wb = Workbook()
        ws = wb.active
        ws.title = "总排名"
        head = ["排名", "方法", "key", "族", "回测期数", "平均命中", "lift", "区间下限", "区间上限",
                "AUC", "稳定性", "覆盖号数", "耗时(s)"]
        ws.append(head)
        for i, r in enumerate(ok, 1):
            lo, hi = r["mean_hits"] - 1.96 * r["se"], r["mean_hits"] + 1.96 * r["se"]
            ws.append([i, r["name"], r["key"], fam_cn.get(r["family"], r["family"]), r["steps"],
                       r["mean_hits"], r["lift"], round(lo, 3), round(hi, 3),
                       r["mean_auc"], r["stability"], r["coverage"], r["elapsed_s"]])
        ws2 = wb.create_sheet("方法族汇总")
        ws2.append(["族", "方法数", "平均命中", "平均lift"])
        for fam, vals in sorted(fam_stats.items(), key=lambda kv: -np.mean(kv[1])):
            ws2.append([fam_cn.get(fam, fam), len(vals), round(float(np.mean(vals)), 3),
                        round(float(np.mean(vals)) / 5.0, 3)])
        xlsx = REPORTS / "回测报告.xlsx"
        wb.save(xlsx)
    except Exception as exc:  # noqa: BLE001
        print(f"[report] Excel 生成失败：{exc}")
        xlsx = None

    print(f"报告已生成：{md}")
    if xlsx:
        print(f"Excel：{xlsx}")
    if chart:
        print(f"图表：{chart}")
    if ok:
        print(f"最优：{ok[0]['name']}  {ok[0]['mean_hits']:.2f} 命中/期（随机 5.0）")
    return 0
