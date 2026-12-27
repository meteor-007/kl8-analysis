# -*- coding: utf-8 -*-
"""29 法逐法图：按号码着色（每个号码一个固定颜色），直观看哪些号被多法同时选中。
用法：python scripts\_viz29_color.py --period 2026343
"""
import argparse, json, re, sys, colorsys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 每个号码一个颜色：色相按 37 步置换铺满 80 个号，相邻号颜色差异大
def num_color(n: int):
    h = ((n * 37) % 80) / 80.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.62, 0.96)
    return (r, g, b)

def lum(c):
    r, g, b = c
    return 0.299 * r + 0.587 * g + 0.114 * b

def order_keys():
    sys.path.insert(0, str(ROOT / "scripts"))
    from prediction_research import parse_table
    return [k for _, _, k in parse_table()]

def load_actual(period: int) -> set[int]:
    """从无序数据里取该期实际开出的 20 个号（没有则返回空集）。"""
    p = ROOT / "data" / "kl8_history_unordered.txt"
    for line in p.read_text(encoding="utf-8").splitlines():
        if f"period:{period}," in line:
            m = re.search(r"numbers:([0-9,\-\s]+)", line)
            if m:
                return {int(x) for x in re.split(r"[-,\s]+", m.group(1).strip()) if x}
    return set()

def render(period: int, actual=None) -> Path:
    """生成某期 29 法逐法选号着色图，返回图片路径。

    actual 给定时在图上标命中：绿框+右上角 ✓，行标签附「命中数/20」。
    """
    hit = set(actual or [])
    recs = [json.loads(l) for l in (ROOT / "work" / "ledger" / "forecasts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    last = [r for r in recs if r["period"] == period][-1]
    methods = last["methods"]
    keys = [k for k in order_keys() if k in methods]
    votes = {}
    for k in keys:
        for n in methods[k]["top20"]:
            votes[int(n)] = votes.get(int(n), 0) + 1

    fig = plt.figure(figsize=(14.0, 15.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[max(len(keys), 1), 10.5], hspace=0.16)
    ax = fig.add_subplot(gs[0]); lax = fig.add_subplot(gs[1])
    nr, nc = len(keys), 20
    total_hit = 0
    for i, k in enumerate(keys):
        y = nr - 1 - i
        hs = 0
        for j, n in enumerate(methods[k]["top20"]):
            n = int(n); c = num_color(n)
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=c, edgecolor="white", lw=1.0))
            ax.text(j + .5, y + .5, f"{n:02d}", ha="center", va="center",
                    fontsize=9.5, fontweight="bold",
                    color="white" if lum(c) < 0.55 else "#1a1a1a")
            if n in hit:
                hs += 1
                ax.add_patch(Rectangle((j + .05, y + .05), .9, .9, fill=False,
                                       edgecolor="#0b6b2e", lw=2.6))
                ax.text(j + .93, y + .07, "√", ha="right", va="bottom",
                        fontsize=8, color="#0b6b2e", fontweight="bold")
        total_hit += hs
        label = k if not hit else f"{k}  {hs}/20"
        ax.text(-0.15, y + .5, label, ha="right", va="center",
                fontsize=9, color="#0b6b2e" if (hit and hs >= 7) else "black",
                fontweight="bold" if (hit and hs >= 7) else "normal")
    ax.set_xlim(0, nc); ax.set_ylim(0, nr)
    ax.set_xticks(np.arange(nc) + .5); ax.set_xticklabels([f"第{i+1}位" for i in range(nc)], fontsize=8)
    ax.set_yticks([]); ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    sub = (f"绿框 = 该期实际开出；29 法合计命中 {total_hit}/{nr * 20}，"
           f"绿色行标签 = 单法命中 ≥7") if hit else "颜色出现次数 = 该号被多少种方法选中；右侧候选按得票排序"
    ax.set_title(f"快乐8 {period} 期 · {nr} 种方法逐法选号（每号一色，同色=同一号码）\n{sub}",
                 fontsize=14, pad=10)

    # 底部图例：80 码按得票降序，色块内标 号码 + 票数
    order = sorted(range(1, 81), key=lambda n: (-votes.get(n, 0), n))
    for idx, n in enumerate(order):
        r, cix = divmod(idx, 10)
        x, y = cix, 7 - r
        col = num_color(n)
        lax.add_patch(Rectangle((x + .04, y + .05), .92, .9,
                                facecolor=col, edgecolor="white", lw=1.2))
        if n in hit:
            lax.add_patch(Rectangle((x + .02, y + .03), .96, .94, fill=False,
                                    edgecolor="#0b6b2e", lw=2.4))
        tc = "white" if lum(col) < 0.55 else "#1a1a1a"
        lax.text(x + .5, y + .72, f"{n:02d}", ha="center", va="center",
                 fontsize=7.6, fontweight="bold", color=tc)
        lax.text(x + .5, y + .30, f"{votes.get(n,0)}票", ha="center", va="center",
                 fontsize=6.6, color=tc)
    lax.set_xlim(0, 10); lax.set_ylim(0, 8); lax.axis("off")
    lax.set_title("80 码图例（按得票降序；绿框 = 实际开出）", fontsize=10, loc="left")
    suffix = "_命中" if hit else ""
    out = ROOT / "report" / f"chart_29法_{period}_号码着色{suffix}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out.name, f"| 命中={total_hit}/{nr * 20}" if hit else "",
          "| votes top:", [(n, votes.get(n, 0)) for n in order[:8]])
    return out

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, required=True)
    ap.add_argument("--actual", action="store_true", help="叠加该期实际开奖命中标记")
    a = ap.parse_args()
    render(a.period, load_actual(a.period) if a.actual else None)
    return 0

if __name__ == "__main__":
    sys.exit(main())
