"""27 项分析方法 · 今日预测整合研报生成器

用途：把 docs/27法对照表.md 里的 29 个 key（27 项需求，马尔可夫拆 1/2/3 阶）在**下一期**的
预测结果，连同 200 期回测证据（命中 / se_block / n_eff / 家族）合成一份人读 md 研报。

输出：report/研报_<目标期>_27法整合_<日期>.md   （正式产物，report 根只放正式文件）
用法：
    python scripts/prediction_research.py                # 重算预测再出研报
    python scripts/prediction_research.py --reuse        # 复用 report/next_prediction.json（快）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REPORT = ROOT / "report"


def parse_table() -> list[tuple[str, str, str]]:
    """docs/27法对照表.md → [(编号, 需求名, key), ...]，保持文件顺序；跳过 DISABLED。"""
    from kl8pred.core.contract import DISABLED
    txt = (ROOT / "docs" / "27法对照表.md").read_text(encoding="utf-8")
    out = []
    for ln in txt.split("\n"):
        m = re.match(r"\|\s*(\d+[a-c]?)\s*\|\s*([^|]+?)\s*\|\s*`([^`]+)`\s*\|", ln)
        if m and m.group(3) not in DISABLED:
            out.append((m.group(1), m.group(2), m.group(3)))
    return out


def fmt_nums(nums) -> str:
    return " ".join(f"{int(n):02d}" for n in nums)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="复用 report/next_prediction.json")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    from kl8pred.core.contract import DISABLED, build_all, minmax, sanitize
    from kl8pred.core.evaluate import predict_next
    from kl8pred.run import _load

    items = parse_table()
    keys = [k for _, _, k in items]
    hist, reg, errs = _load()
    latest = int(hist.periods[-1])
    target = latest + 1

    # ---- 预测：逐法 top20 + 归一化分数聚合 ----
    picks: dict[str, list[int]] = {}
    names: dict[str, str] = {}
    agg = np.zeros(80)
    ok = 0
    errors: list[str] = []
    reuse_path = REPORT / "next_prediction.json"
    if args.reuse and reuse_path.exists():
        d = json.loads(reuse_path.read_text(encoding="utf-8"))
        for r in d.get("per_method", []):
            if "picks" in r:
                picks[r["key"]] = [int(x) for x in r["picks"]]
                names[r["key"]] = r["name"]
            else:
                errors.append(f"{r.get('key')}: {r.get('error')}")
        for k in keys:
            m = build_all([k])[0]
            agg += minmax(sanitize(m.scores(hist, hist.n)))
            ok += 1
        src = f"复用 {reuse_path.name}（{d.get('generated_at')}）"
    else:
        for m in build_all(keys):
            try:
                r = predict_next(m, hist)
                picks[m.key] = [int(x) for x in r["picks"]]
                names[m.key] = m.name
                agg += minmax(sanitize(m.scores(hist, hist.n)))
                ok += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{m.key}: {type(exc).__name__}: {exc}")
        src = "本次现算"

    agg /= max(ok, 1)
    votes: dict[int, int] = {}
    for k in keys:
        for n in picks.get(k, []):
            votes[n] = votes.get(n, 0) + 1
    # 共识口径与微信桶/得票统计一致：先按得票降序，票数相同再按归一化分数平均降序
    order = sorted(range(80), key=lambda j: (-votes.get(j + 1, 0), -float(agg[j]), j))
    consensus = [int(x) + 1 for x in order[: args.top]]

    # ---- 号码画像：近 30 期出现次数 / 当前遗漏 / 上期是否开出 ----
    mask = hist.mask
    n_all = mask.shape[0]
    last30 = mask[-30:].sum(axis=0)
    gaps = []
    for j in range(80):
        col = mask[:, j]
        idx = np.flatnonzero(col)
        gaps.append(int(n_all - 1 - idx[-1]) if idx.size else n_all)
    last_draw = {int(x) for x in np.flatnonzero(mask[-1]) + 1}
    last_period_nums = fmt_nums(sorted(last_draw))

    # ---- 回测证据 ----
    bt = {}
    p = REPORT / "backtest.json"
    if p.exists():
        for r in json.loads(p.read_text(encoding="utf-8")).get("results", []):
            bt[r["key"]] = r

    def fnum(x, nd=3, dash="-"):
        return dash if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))

    lines: list[str] = []
    a = lines.append
    stamp = time.strftime("%Y-%m-%d %H:%M")
    n_need = len({re.sub(r"[a-c]$", "", n) for n, _, _ in items})
    a(f"# 快乐8 · {n_need} 项分析方法整合研报（{target} 期预测）")
    a("")
    a(f"- 生成时间：**{stamp}**（预测来源：{src}）")
    a(f"- 数据截止：**{latest} 期**（{hist.dates[-1] if hasattr(hist, 'dates') else '—'}），共 **{n_all} 期**；"
      f"目标期：**{target}**")
    a(f"- 覆盖：**{n_need} 项需求 / {len(keys)} 个注册 key**（马尔可夫拆 1/2/3 阶）；"
      f"成功出预测 **{ok}** 个；异常 **{len(errors)}** 个")
    a(f"- 上一期开奖号码：`{last_period_nums}`")
    a("")
    a("> **免责与口径（必读）**：快乐8 每期独立，任选 20 码命中数服从超几何分布，期望 **5.00**、"
      "单期 sd≈**1.69**。本项目 45 个独立方法的 200 期回测全部落在 **4.795–5.280**，"
      "无一项达到 lift≥0.5（需 ≥5.50）。因此本研报是**方法覆盖度与可复现性记录**，"
      "不构成任何投注建议；单一方法的“高分号”不具备统计优势。")
    a("")
    a(f"## 一、共识号码（{len(keys)} 法得票优先，票数相同按归一化分数平均）")
    a("")
    a("| 排名 | 号码 | 得票(共{}) | 平均分 | 近30期出现 | 当前遗漏 | 上期开出 |".format(len(keys)))
    a("|---|---|---|---|---|---|---|")
    for i, n in enumerate(consensus, 1):
        a(f"| {i} | **{n:02d}** | {votes.get(n, 0)}/{len(keys)} | {agg[n - 1]:.4f} | "
          f"{int(last30[n - 1])}/30 | {gaps[n - 1]} | {'是' if n in last_draw else '否'} |")
    a("")
    a("## 二、家族命中对比（200 期走查，来源 report/backtest.json）")
    a("")
    fam: dict[str, list[float]] = {}
    for _, _, k in items:
        r = bt.get(k) or {}
        if isinstance(r.get("mean_hits"), (int, float)):
            fam.setdefault(r.get("family", "?"), []).append(r["mean_hits"])
    a("| 家族 | 方法数 | 200期均值 | 最高 | 最低 |")
    a("|---|---|---|---|---|")
    for f, v in sorted(fam.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        a(f"| {f} | {len(v)} | {sum(v) / len(v):.3f} | {max(v):.3f} | {min(v):.3f} |")
    a("")
    a("## 三、逐法预测明细（29 key）")
    a("")
    a("| # | 需求项 | key | 家族 | 200期命中 | se_block | n_eff | 前 20 码 | 与上期重合 |")
    a("|---|---|---|---|---|---|---|---|---|")
    for num, need, k in items:
        r = bt.get(k) or {}
        pk = picks.get(k, [])
        ov = len(set(pk) & last_draw) if pk else 0
        a(f"| {num} | {need} | `{k}` | {r.get('family', '-')} | {fnum(r.get('mean_hits'))} | "
          f"{fnum(r.get('se_block'), 4)} | {r.get('n_eff', '-')} | `{fmt_nums(pk) if pk else '（异常）'}` | {ov}/20 |")
    a("")
    # ---- 上期命中前五法：本期单独预测 + 五法交集 / 并集 ----
    top5: list[str] = []
    hits_top: dict[str, int] = {}
    try:
        srows = [json.loads(l) for l in (REPORT.parent / "work/ledger/settled.jsonl").open(encoding="utf-8") if l.strip()]
        if srows:
            last_settled = max(r["period"] for r in srows)
            hits_top = {r["key"]: int(r["hits"]) for r in srows
                        if r["period"] == last_settled and r["key"] not in DISABLED}
            top5 = sorted(hits_top, key=lambda k: (-hits_top[k], k))[:5]
    except Exception as ex:  # noqa: BLE001
        errors.append(f"top5: {type(ex).__name__}: {ex}")
    a("## 四、上期命中前五法·本期单独预测（含五法交集 / 并集）")
    a("")
    if top5:
        a("| 方法 | 上期命中 | 本期 20 码 |")
        a("|---|---|---|")
        tp: dict[str, list[int]] = {}
        for k in top5:
            try:
                pk5 = [int(x) for x in predict_next(build_all([k])[0], hist)["picks"]]
            except Exception as ex:  # noqa: BLE001
                pk5 = []
                errors.append(f"top5 {k}: {type(ex).__name__}: {ex}")
            tp[k] = pk5
            a(f"| `{k}` | {hits_top[k]}/20 | `{fmt_nums(pk5) if pk5 else '（异常）'}` |")
        a("")
        sets = [set(v) for v in tp.values() if v]
        cnt5: dict[int, int] = {}
        for s in sets:
            for n in s:
                cnt5[n] = cnt5.get(n, 0) + 1
        if len(sets) == 5:
            inter5 = sorted(set.intersection(*sets))
            union5 = sorted(set.union(*sets))
            if inter5:
                a(f"- **五法交集（{len(inter5)} 码）**：`{fmt_nums(inter5)}`")
            else:
                a("- **五法交集（0 码）**：五法无共同号码，按得票从高到低：")
                for c in (4, 3, 2, 1):
                    ns = sorted(n for n, v in cnt5.items() if v == c)
                    if ns:
                        a(f"  - {c}票（{len(ns)} 码）：`{fmt_nums(ns)}`")
            a(f"- **五法并集（{len(union5)} 码）**：`{fmt_nums(union5)}`")
            sel3 = sorted(n for n, v in cnt5.items() if v >= 3)
            a(f"- **五法≥3票（{len(sel3)} 码）**：`{fmt_nums(sel3)}`")
            if len(inter5) >= 15:
                a("- 注意：五法高度同源（同家族），交集退化为大集合，本次交集不具区分力。")
        a("")
        a(f"**前 {len(top5)} 法（上期命中排序：{', '.join(top5)}）本期出现次数统计**：")
        for c in range(len(top5), 2, -1):
            ns = sorted(n for n, v in cnt5.items() if v == c)
            if ns:
                a(f"- {c}/{len(top5)}（{len(ns)} 码）：`{fmt_nums(ns)}`")
    else:
        a("（台账未结算到上期，暂无法计算前五法）")
    a("")
    a(f"## 五、号码热度速览（80 码，按 {len(keys)} 法平均分降序）")
    a("")
    a("| 分段 | 号码（分数） |")
    a("|---|---|")
    for lo in range(0, 80, 20):
        seg = ", ".join(f"{int(order[i]) + 1:02d}({agg[order[i]]:.3f})" for i in range(lo, lo + 20))
        a(f"| {lo + 1}–{lo + 20} | {seg} |")
    a("")
    a(f"## 六、号码得票统计（80 码全量，按 {len(keys)} 法得票降序）")
    a("")
    dist: dict[int, int] = {}
    for j in range(1, 81):
        c = votes.get(j, 0)
        dist[c] = dist.get(c, 0) + 1
    a("得票分布：" + "，".join(f"{k}票×{dist[k]}号" for k in sorted(dist)))
    a("")
    a("| 排名 | 号码 | 得票 | 得票率 | 近30期出现 | 当前遗漏 | 上期开出 | 进共识20 |")
    a("|---|---|---|---|---|---|---|---|")
    cons_set = set(consensus)
    for i, n in enumerate(sorted(range(1, 81), key=lambda x: (-votes.get(x, 0), x)), 1):
        v = votes.get(n, 0)
        a(f"| {i} | {n:02d} | {v}/{len(keys)} | {v / len(keys) * 100:.0f}% | "
          f"{int(last30[n - 1])}/30 | {gaps[n - 1]} | {'是' if n in last_draw else '否'} | "
          f"{'✓' if n in cons_set else ''} |")
    a("")
    a("## 七、已知语义降级（读表时必须打折的 4 项）")
    a("")
    a("| key | 实际情况 |")
    a("|---|---|")
    a("| `catboost` | `one_hot_max_size=16` 使 tail/zone 直接 one-hot，ordered CTR 未触发（降级但更快） |")
    a("| `dcgan` / `transformer_gan` | 判别器**不参与**排序打分，仅作对抗正则；`dcgan_v2` 才是 D 进排序的版本 |")
    a("| `multi_task` | `aux_w=0` → 辅助头未建（721 参数），实际等于单任务回归 |")
    a("| `markov_high` | BIC 在 k=1..6 恒选 k=1，与 `markov1` 等价（maxdiff=5.7e-05），46 key 实为 45 个独立模型 |")
    a("")
    if errors:
        a("## 八、异常")
        a("")
        for e in errors:
            a(f"- {e}")
        a("")
    a("## 九、复现")
    a("")
    a("```powershell")
    a("cd /d C:\\D-pan\\Dpanqianyi\\数据分析清单")
    a("python -m kl8pred.run list")
    a("python scripts\\prediction_research.py          # 重算预测 + 出本研报")
    a("python -m kl8pred.run backtest --methods all    # 200 期走查（约 10 分钟，后台跑）")
    a("python -m kl8pred.run leak                      # 无泄露自检 46 法")
    a("```")
    a("")

    out = REPORT / f"研报_{target}期_27法整合_{time.strftime('%Y%m%d')}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"研报已生成：{out}")
    print(f"目标期 {target} | 方法 {ok}/{len(keys)} | 异常 {len(errors)} | 共识前5 "
          f"{fmt_nums(consensus[:5])} | 与上期重合 {len(set(consensus) & last_draw)}/20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
