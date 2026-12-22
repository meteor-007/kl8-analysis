"""自进闭环一键跑：留痕(L1) → 结算(L2) → 权重与判据(L4/L3) → 产物归档。

每天出完预测后跑一次即可（约 30–60 s，46 key 现算）：
    python scripts\\selfloop.py                 # 全量 46 法
    python scripts\\selfloop.py --keys 29         # 只跑 docs/27法对照表.md 的 29 个 key
    python scripts\\selfloop.py --skip-forecast   # 只结算+评分（预测已留痕时）
每个子步骤独立退出码；任一步失败不吞异常，直接打印 stderr。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def table_keys() -> list[str]:
    txt = (ROOT / "docs" / "27法对照表.md").read_text(encoding="utf-8")
    return [m.group(1) for m in re.finditer(r"\|\s*\d+[a-c]?\s*\|[^|]+\|\s*`([^`]+)`\s*\|", txt)]


def call(script: str, *args: str) -> int:
    cmd = [sys.executable, str(SCRIPTS / script), *args]
    print(f"\n$ {' '.join([Path(script).name, *args])}")
    return subprocess.call(cmd, cwd=str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="all", help="all | 29 | 逗号分隔 key")
    ap.add_argument("--skip-forecast", action="store_true")
    ap.add_argument("--backfill", type=int, default=0)
    args = ap.parse_args()

    keys = sorted(table_keys()) if args.keys == "29" else (
        [] if args.keys == "all" else [k for k in args.keys.split(",") if k.strip()])

    rc = 0
    if not args.skip_forecast:
        r = call("forecast_ledger.py", *(("--keys", ",".join(keys)) if keys else ()))
        rc |= (r not in (0, 3))  # 3 = 同期已留痕（正常保护）
    r = call("settle_forecasts.py", *(("--backfill", str(args.backfill)) if args.backfill else ()))
    rc |= r
    r = call("method_scoreboard.py")
    rc |= (0 if r in (0, 4) else r)  # 4 = 尚无结算数据
    r = call("archive_report.py", "--apply", "--days", "30")
    rc |= r
    print(f"\n[自进闭环] 完成 rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
