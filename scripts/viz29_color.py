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

def render(period: int) -> Path:
    """生成某期 29 法逐法选号着色图，返回图片路径。"""
    recs = [json.loads(l) for l in (ROOT / "work" / "ledger" / "forecasts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    last = [r for r in recs if r["period"] == period][-1]
    methods = last["methods"]
    keys = [k for k in order_keys() if k in methods]
    votes = {}
    for k in keys:
        for n in methods[k]["top20"]:
            votes[int(n)] = votes.get(int(n), 0) + 1

    fig = plt.figure(figsize=(14.0, 15.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[29, 10.5], hspace=0.16)
    ax = fig.add_subplot(gs[0]); lax = fig.add_subplot(gs[1])
    nr, nc = len(keys), 20
    for i, k in enumerate(keys):
        y = nr - 1 - i
        for j, n in enumerate(methods[k]["top20"]):
            n = int(n); c = num_color(n)
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=c, edgecolor="white", lw=1.0))
            ax.text(j + .5, y + .5, f"{n:02d}", ha="center", va="center",
                    fontsize=9.5, fontweight="bold",
                    color="white" if lum(c) < 0.55 else "#1a1a1a")
        ax.text(-0.15, y + .5, k, ha="right", va="center", fontsize=9)
    ax.set_xlim(0, nc); ax.set_ylim(0, nr)
    ax.set_xticks(np.arange(nc) + .5); ax.set_xticklabels([f"第{i+1}位" for i in range(nc)], fontsize=8)
    ax.set_yticks([]); ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"快乐8 {period} 期 · {nr} 种方法逐法选号（每号一色，同色=同一号码）\n"
                 f"颜色出现次数 = 该号被多少种方法选中；右侧候选按得票排序",
                 fontsize=14, pad=10)

    # 底部图例：80 码按得票降序，色块内标 号码 + 票数
    order = sorted(range(1, 81), key=lambda n: (-votes.get(n, 0), n))
    for idx, n in enumerate(order):
        r, cix = divmod(idx, 10)
        x, y = cix, 7 - r
        col = num_color(n)
        lax.add_patch(Rectangle((x + .04, y + .05), .92, .9,
                                facecolor=col, edgecolor="white", lw=1.2))
        tc = "white" if lum(col) < 0.55 else "#1a1a1a"
        lax.text(x + .5, y + .72, f"{n:02d}", ha="center", va="center",
                 fontsize=7.6, fontweight="bold", color=tc)
        lax.text(x + .5, y + .30, f"{votes.get(n,0)}票", ha="center", va="center",
                 fontsize=6.6, color=tc)
    lax.set_xlim(0, 10); lax.set_ylim(0, 8); lax.axis("off")
    lax.set_title("80 码图例（按得票降序）", fontsize=10, loc="left")
    out = ROOT / "report" / f"chart_29法_{period}_号码着色.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out.name, "| votes top:", [(n, votes.get(n, 0)) for n in order[:8]])
    return out

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", type=int, required=True)
    a = ap.parse_args()
    render(a.period)
    return 0

if __name__ == "__main__":
    sys.exit(main())
