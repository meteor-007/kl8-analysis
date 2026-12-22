# -*- coding: utf-8 -*-
"""单方法明细报告：出「今天（下一期）预测 + 最近 N 期逐期命中」。

用法：
    python scripts\method_detail.py hypergeometric
    python scripts\method_detail.py hypergeometric --recent 30 --also hypergeometric_v2

产物：report\方法明细_<key>.md（同时打印一份到终端）。
口径：预测 = 该期 scores 排序取前 20；命中 = 与当期实际开出的交集个数；
      随机期望 5.00/期，单期 sd≈1.94，k 期均值的 se≈1.94/√k。
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

try:  # 控制台是 GBK 时不因特殊符号崩掉
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kl8pred.core.methods_loader as loader  # noqa: E402
from kl8pred.core.contract import REGISTRY  # noqa: E402
from kl8pred.core.data import load_history  # noqa: E402

EPS = 1e-12
LABELS = {}


def top20(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    return np.argsort(-s, kind="stable")[:20]


def fmt(nums) -> str:
    """内部是 0..79 的列号，展示统一 +1 成 01..80。"""
    return " ".join(f"{int(x) + 1:02d}" for x in nums)


def ball_traits(nums: np.ndarray) -> str:
    n = np.asarray(nums)
    odd = int((n % 2 == 1).sum())
    zones = [int(((n >= lo) & (n <= hi)).sum()) for lo, hi in
             ((1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70), (71, 80))]
    return f"和值 {int(n.sum())}｜奇偶 {odd}:{20 - odd}｜分区 {'-'.join(map(str, zones))}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--recent", type=int, default=30, help="回看期数，默认 30")
    ap.add_argument("--also", default="", help="附加对照方法 key（逗号分隔，可空）")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    loader.load_all()
    h = load_history()
    N = h.n
    periods, dates, mask = h.periods, h.dates, h.mask

    keys = [args.key] + [k.strip() for k in args.also.split(",") if k.strip()]
    methods = {}
    for k in keys:
        if k not in REGISTRY:
            print(f"未知方法：{k}（可用：见 python -m kl8pred.run list）")
            return 2
        methods[k] = REGISTRY[k]()

    main_key = args.key
    me = methods[main_key]
    last_period = int(periods[-1])
    last_date = dates[-1]
    next_period = last_period + 1

    lines: list[str] = []
    add = lines.append

    add(f"# {me.name}（`{main_key}`）明细报告")
    add("")
    add(f"> 生成：{dt.datetime.now():%Y-%m-%d %H:%M}　|　数据：{N} 期，"
        f"最新 {last_period}（{last_date}）")
    add(f"> 家族 `{me.family}`　|　成本 `{me.cost}`　|　依据：{me.paper}")
    add("")
    add("## 一、下一期预测")
    add("")
    s_next = me.scores(h, N)
    pred = top20(s_next)
    srt = np.sort(s_next)[::-1]
    add(f"下一期 **{next_period}**（{dt.date.today():%Y-%m-%d} 开奖，数据里还没有）的 20 个号：")
    add("")
    add("```")
    add("  ".join(f"{p + 1:02d}" for p in sorted(pred)))
    add("```")
    add("")
    add(f"- 按分数排序：{fmt(pred)}")
    add(f"- 号码特征：{ball_traits(pred + 1)}")
    add(f"- 分数区间：{srt[0]:.4f}（第 1）→ {srt[19]:.4f}（第 20）→ {srt[20]:.4f}（第 21，落选）")
    margin = float(srt[19] - srt[20])
    add(f"- 第 20/21 名分差：{margin:.4f}（分差越小，名单边缘越不稳）")
    tie = np.flatnonzero(np.abs(s_next - srt[19]) < 1e-12)
    take = int((s_next > srt[19]).sum())
    if len(tie) > max(0, 20 - take):
        add(f"- ⚠ 边缘并列：分数 {srt[19]:.4f} 上有 {len(tie)} 个号同分，"
            f"第 20 位只取得走其中 {20 - take} 个 → 名单在边缘是**任意截断**的；"
            f"同分号：{fmt(sorted(tie))}")
    add(f"- 分数分辨率：本期 80 个号只有 {len(np.unique(np.round(s_next, 12)))} 个不同分值，"
        f"排名是粗分档，边缘几档内的顺序不代表强弱")
    add("")

    # 最近 N 期逐期命中
    k = max(1, min(int(args.recent), N - 30))
    add(f"## 二、最近 {k} 期逐期命中")
    add("")
    add("| # | 期号 | 日期 | 命中 | 命中号码 | 该期预测 20 号 | 落选但开出 |")
    add("|---|---|---|---|---|---|---|")
    hits_all: list[int] = []
    for i, t in enumerate(range(N - k, N)):
        s = me.scores(h, t)
        pr = top20(s)
        actual = np.flatnonzero(mask[t] > 0)
        inter = np.intersect1d(pr, actual)
        miss = np.setdiff1d(actual, pr)
        hits_all.append(len(inter))
        add(f"| {i + 1} | {int(periods[t])} | {dates[t]} | **{len(inter)}** | "
            f"{fmt(inter) if len(inter) else '—'} | "
            f"{fmt(sorted(pr))} | "
            f"{fmt(miss) if len(miss) else '—'} |")
    arr = np.asarray(hits_all, dtype=float)
    mean, sd = float(arr.mean()), float(arr.std(ddof=1)) if k > 1 else 0.0
    se = sd / np.sqrt(k) if k > 1 else 0.0
    z = (mean - 5.0) / se if se > EPS else float("nan")
    add("")
    add(f"## 三、统计（{k} 期）")
    add("")
    add(f"- 平均命中 **{mean:.3f}** / 期（随机期望 5.000）")
    add(f"- 标准差 {sd:.3f}（随机理论 1.94）")
    add(f"- 区间 {int(arr.min())} – {int(arr.max())}；≥7 的期数 {int((arr >= 7).sum())}，≤3 的期数 {int((arr <= 3).sum())}")
    add(f"- z = ({mean:.3f} − 5.000) / {se:.3f} = **{z:+.2f}**"
        f"（|z|<1.96 即在噪声内；本方法 200 期长期值见 `审计_总表.md`）")
    add("")

    if len(keys) > 1:
        add("## 四、与对照方法比较（同一窗口）")
        add("")
        head = "| 方法 | " + " | ".join(str(int(periods[t])) for t in range(N - k, N)) + " | 均值 |"
        add(head)
        add("|---" * (k + 2) + "|")
        for kk, mm in methods.items():
            row = [f"| `{kk}` "]
            vals = []
            for t in range(N - k, N):
                pr = top20(mm.scores(h, t))
                actual = np.flatnonzero(mask[t] > 0)
                hit = len(np.intersect1d(pr, actual))
                vals.append(hit)
                row.append(f"| {hit} ")
            row.append(f"| {np.mean(vals):.3f} |")
            add("".join(row))
        add("")

    add("## 五、口径说明")
    add("")
    add("- 命中 = 预测前 20 与当期实际开出的交集；随机期望 5.00/期（20×20/80），单期 sd≈1.94。")
    add("- 单期高低全是噪声：30 期的 se≈0.35，要看有效性请用 200 期以上的 backtest 与滚动窗口分布。")
    add("- 预测只读 `hist.mask[:upto]`，不含 `upto` 及之后（泄露自检 `run leak` 的 max|Δ|=0）。")

    # 长窗口（200 期）引用，来自全库回测
    bt = ROOT / "report" / "backtest.json"
    if bt.exists():
        import json
        try:
            data = json.loads(bt.read_text(encoding="utf-8"))
            rows = data.get("results") or data.get("methods") or data
            rows = rows if isinstance(rows, list) else list(rows.values())
            add("")
            add("## 六、200 期长窗口（`report\\backtest.json`，全库同一口径）")
            add("")
            ranked = sorted(rows, key=lambda x: -float(x.get("mean_hits") or 0))
            rank = {str(x.get("key")): i + 1 for i, x in enumerate(ranked)}
            add("| 方法 | 200 期均命中 | 标准差 | se | AUC | 全库排名 |")
            add("|---|---|---|---|---|---|")
            for kk in keys:
                r = next((x for x in rows if str(x.get("key", x.get("method", ""))) == kk), None)
                if not r:
                    continue
                hit = float(r.get("mean_hits") or 0)
                sd = float(r.get("std_hits") or 0)
                se = float(r.get("se") or 0)
                auc = float(r.get("mean_auc") or 0)
                add(f"| `{kk}` | {hit:.3f} | {sd:.3f} | {se:.3f} | {auc:.4f} | "
                    f"{rank.get(kk, 0)}/{len(rows)} |")
            add("")
            add("> 200 期的 se≈1.94/√200≈0.137：命中差 0.5 才勉强 3.6σ，且未做多重校正；"
                "低于 5.5 一律按噪声处理。")
        except Exception as exc:  # 回测文件格式变了不影响主报告
            add(f"- （长窗口数据读取失败：{exc}）")

    out = Path(args.out) if args.out else ROOT / "report" / f"方法明细_{main_key}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[已写入] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
