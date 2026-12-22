"""归档 report\\ 下的每日预测产物：超过 N 天移入 report\\archive\\YYYY-MM\\。

    python scripts\\archive_report.py             # 预演（不移动）
    python scripts\\archive_report.py --apply     # 真正移动
    python scripts\\archive_report.py --days 30 --apply

只处理每日预测类产物（预测明细_*.xlsx / 微信分桶_*.txt / 研报_*.md），
审计、图表、backtest.json 等正式产物永不移动。selfloop.py 每日自动调用一次。
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
ARCH = REPORT / "archive"
PATTERNS = ("预测明细_*期.xlsx", "微信分桶_*期.txt", "研报_*期_*.md")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真正移动；缺省只预演")
    ap.add_argument("--days", type=int, default=30, help="超过多少天归档（默认 30）")
    a = ap.parse_args()
    cutoff = time.time() - a.days * 86400
    moves = []
    for pat in PATTERNS:
        for f in REPORT.glob(pat):
            st = f.stat()
            if st.st_mtime < cutoff:
                month = time.strftime("%Y-%m", time.localtime(st.st_mtime))
                moves.append((f, ARCH / month / f.name))
    moves.sort(key=lambda x: x[1].name)
    print(f"[归档] 候选 {len(moves)} 个（阈值 {a.days} 天，{'执行' if a.apply else '预演'}）")
    for src, dst in moves:
        print(f"  {src.name}  ->  {dst.relative_to(ROOT)}")
        if a.apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    if a.apply:
        print(f"[归档] 已移动 {len(moves)} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
