# -*- coding: utf-8 -*-
"""快乐8（kl8）开奖数据抓取 —— 有序（出球顺序）+ 无序（升序）双份输出。

数据源
  ① 中国福利彩票官网接口 findDrawNotice?name=kl8
        red      升序列号（全量 2161 期都有）              -> 无序数据
        kjhyjsx  出球顺序（官方只从 2025350 期起提供）        -> 有序数据（最新 ~1 年）
  ② 本项目自有档案 data/kl8_history_ordered.txt（不是任何外部/共享文件）
         首跑时若有历史有序数据，用它给官方缺出球顺序的早期期次补齐；
         之后每次运行都以本项目自己的档案为种子，自成闭环，不依赖外部路径。
         本脚本**不读取、不写入**仓库之外的任何文件。

输出（data/ 目录，全部按 期号降序 = 最新在前）
  kl8_history_ordered.txt    有序，`date:...,period:...,numbers:` 行格式（可直接对接既有项目）
  kl8_history_unordered.txt  无序，同上
  kl8_ordered.csv            有序，period,date,n1..n20,order_source
  kl8_unordered.csv          无序，period,date,n1..n20
  kl8_raw.json               官方接口原始记录留档
  kl8_meta.json              抓取元信息 + 校验报告
  kl8_有序.xlsx / kl8_无序.xlsx   可选（装了 openpyxl 才生成）

用法
  python scripts/fetch_kl8.py                 # 全量抓取 + 本项目档案补齐
  python scripts/fetch_kl8.py --incremental   # 增量：只抓新期
  python scripts/fetch_kl8.py --no-backfill   # 只用官方数据（有序仅最近约 342 期）
  python scripts/fetch_kl8.py --seed X.txt    # 指定种子档案（可一次性导入，之后走本项目档案）
  python scripts/fetch_kl8.py --no-xlsx       # 不生成 Excel
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

API = "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
HEADERS = {
    "User-Agent": UA,
    "Referer": "https://www.cwl.gov.cn/ygkj/kjgs/kl8/index.shtml",
    "Accept": "application/json, text/javascript, */*; q=0.01",
}
NUM_BALLS = 80
DRAW_SIZE = 20
SEED_LINE = re.compile(r"^date:(\S+?),period:(\d+),numbers:(\S+)$")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _utf8_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass


# ── 抓取 ────────────────────────────────────────────────────────────────

def fetch_page(page_no: int, page_size: int = 100, retries: int = 4) -> dict:
    qs = urllib.parse.urlencode({
        "name": "kl8", "issueCount": 5000,
        "pageNo": page_no, "pageSize": page_size, "systemType": "PC",
    })
    url = f"{API}?{qs}"
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.2 * (i + 1))
    raise RuntimeError(f"抓取失败 pageNo={page_no}: {last}")


def parse_numbers(raw: str) -> list[int] | None:
    toks = [t.strip() for t in re.split(r"[,，\- ]+", str(raw or "")) if t.strip()]
    nums: list[int] = []
    for t in toks:
        if not t.isdigit():
            continue
        v = int(t)
        if 1 <= v <= NUM_BALLS and v not in nums:
            nums.append(v)
    return nums if len(nums) == DRAW_SIZE else None


def parse_date(raw: str) -> str | None:
    txt = str(raw or "").split("(")[0].split(" ")[0].strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y%m%d"):
        try:
            return datetime.strptime(txt, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def normalize(item: dict) -> dict | None:
    """官方一条记录 → 统一结构。无出球顺序时 ordered=None（不丢期）。"""
    code = str(item.get("code") or "").strip()
    if not code.isdigit():
        return None
    sorted_ = parse_numbers(item.get("red") or "")
    day = parse_date(item.get("date") or "")
    if sorted_ is None or day is None:
        return None
    ordered = parse_numbers(item.get("kjhyjsx") or "")
    if ordered is not None and sorted(ordered) != sorted(sorted_):
        ordered = None                      # 两组号码对不上，按无顺序处理
    return {
        "period": int(code),
        "date": day,
        "sorted": sorted_,
        "ordered": ordered,
        "official_ordered": ordered,   # 官方是否真的给了出球顺序（区分来源用，跨次运行保持）
        "sales": item.get("sales") or "",
        "poolmoney": item.get("poolmoney") or "",
        "detailsLink": item.get("detailsLink") or "",
    }


def fetch_all(page_size: int = 100) -> list[dict]:
    rows: dict[int, dict] = {}
    page, no_order = 1, 0
    while True:
        payload = fetch_page(page, page_size)
        result = payload.get("result") or []
        if not result:
            break
        for item in result:
            rec = normalize(item)
            if rec is None:
                continue
            if rec["ordered"] is None:
                no_order += 1
            rows[rec["period"]] = rec
        print(f"  第 {page:>2} 页：{len(result):>3} 条，累计 {len(rows):>4} 期"
              f"（其中无出球顺序 {no_order} 期）")
        if len(result) < page_size:
            break
        page += 1
        time.sleep(0.35)          # 轻限速
    return [rows[k] for k in sorted(rows, reverse=True)]


def fetch_incremental(existing: list[dict], page_size: int = 100) -> list[dict]:
    """从最新页往回抓，连续 5 期已在本地即视为追平。"""
    known = {r["period"] for r in existing}
    rows = {r["period"]: r for r in existing}
    page, overlap, added = 1, 0, 0
    while page <= 60:
        payload = fetch_page(page, page_size)
        result = payload.get("result") or []
        if not result:
            break
        for item in result:
            rec = normalize(item)
            if rec is None:
                continue
            if rec["period"] in known:
                overlap += 1
                continue
            rows[rec["period"]] = rec
            added += 1
        print(f"  第 {page:>2} 页：新增 {added} 期（已重合 {overlap} 期）")
        if overlap >= 5 or len(result) < page_size:
            break
        page += 1
        time.sleep(0.35)
    return [rows[k] for k in sorted(rows, reverse=True)]


# ── 本项目档案补齐 ──────────────────────────────────────────────────────

def load_seed(path: Path) -> dict[int, dict]:
    """读本项目自有档案（date/period/numbers，numbers 为出球顺序）。"""
    if not path.exists():
        return {}
    out: dict[int, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = SEED_LINE.match(line.strip())
        if not m:
            continue
        nums = [int(t) for t in m.group(3).split("-") if t.strip().isdigit()]
        out[int(m.group(2))] = {"date": m.group(1), "numbers": nums}
    return out


def backfill(rows: list[dict], seed: dict[int, dict], seed_file: Path) -> dict:
    """官方缺出球顺序的期次用本项目档案补；官方优先。返回核对报告。"""
    fixed = overlap_bad = 0
    discrepancies: list[dict] = []
    coverage = {"official": 0, "local": 0, "missing": 0}
    for rec in rows:
        p = rec["period"]
        old = seed.get(p)
        off = rec.get("official_ordered")
        if off is not None:
            rec["ordered"] = off
            rec["order_source"] = "cwl"
            coverage["official"] += 1
            if old is not None and old["numbers"] and old["numbers"] != off:
                overlap_bad += 1
                if len(discrepancies) < 20:
                    discrepancies.append({
                        "period": p, "date": rec["date"],
                        "official_ordered": off,
                        "local_numbers": old["numbers"],
                        "local_equals_sorted": old["numbers"] == rec["sorted"],
                    })
            continue
        if old is not None and len(old["numbers"]) == DRAW_SIZE and sorted(old["numbers"]) == rec["sorted"]:
            rec["ordered"] = old["numbers"]
            rec["order_source"] = "local"
            coverage["local"] += 1
            fixed += 1
        else:
            rec["order_source"] = "missing"
            coverage["missing"] += 1
    return {
        "seed_file": str(seed_file),
        "seed_periods": len(seed),
        "backfilled_from_local": fixed,
        "coverage": coverage,
        "overlap_checked": coverage["official"],
        "overlap_disagreements": overlap_bad,
        "disagreements": discrepancies,
    }


# ── 输出 ────────────────────────────────────────────────────────────────

def fmt_line(rec: dict, ordered: bool) -> str:
    nums = rec["ordered"] if ordered else rec["sorted"]
    if not nums:                                  # 既有档案格式无空位概念，整行跳过
        return ""
    body = "-".join("--" if n is None else f"{n:02d}" for n in nums)
    return f"date:{rec['date']},period:{rec['period']},numbers:{body}"


def write_text(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows: list[dict], ordered: bool) -> None:
    head = "period,date," + ",".join(f"n{i}" for i in range(1, DRAW_SIZE + 1))
    if ordered:
        head += ",order_source"
    out = [head]
    for rec in rows:
        nums = rec["ordered"] if ordered else rec["sorted"]
        if not nums:
            nums = [None] * DRAW_SIZE
        cells = [rec["period"], rec["date"]] + ["" if n is None else f"{n:02d}" for n in nums]
        if ordered:
            cells.append(rec.get("order_source", ""))
        out.append(",".join(str(c) for c in cells))
    path.write_text("\n".join(out) + "\n", encoding="utf-8-sig", newline="\n")


def write_xlsx(path: Path, rows: list[dict], ordered: bool, title: str) -> bool:
    try:
        from openpyxl import Workbook
    except Exception:  # noqa: BLE001
        return False
    wb = Workbook()
    ws = wb.active
    ws.title = title
    head = ["期号", "开奖日期"] + [f"第{i}位" if ordered else f"号{i}" for i in range(1, DRAW_SIZE + 1)]
    ws.append(list(head) + (["顺序来源"] if ordered else []))
    for rec in reversed(rows):                      # Excel 里旧在上、新在下
        nums = rec["ordered"] if ordered else rec["sorted"]
        if not nums:
            nums = [None] * DRAW_SIZE
        ws.append([rec["period"], rec["date"]] + nums + ([rec.get("order_source", "")] if ordered else []))
    ws.freeze_panes = "C2"
    wb.save(path)
    return True


# ── 校验 ────────────────────────────────────────────────────────────────

def validate(rows: list[dict]) -> dict:
    periods = [r["period"] for r in rows]
    report: dict = {
        "issues": len(rows),
        "latest": f"{rows[0]['period']} ({rows[0]['date']})" if rows else None,
        "oldest": f"{rows[-1]['period']} ({rows[-1]['date']})" if rows else None,
        "duplicate_periods": len(periods) - len(set(periods)),
        "bad_draw_size": 0,
        "bad_number_range": 0,
        "duplicate_in_draw": 0,
        "set_mismatch": 0,
        "ordered_missing": 0,
        "order_identical_to_sorted": 0,
        "date_anomalies": [],
    }
    prev = None
    for rec in sorted(rows, key=lambda r: r["period"]):
        s = rec["sorted"]
        o = rec["ordered"]
        if len(s) != DRAW_SIZE or (o is not None and len(o) != DRAW_SIZE):
            report["bad_draw_size"] += 1
        if any(not (1 <= n <= NUM_BALLS) for n in s + (o or [])):
            report["bad_number_range"] += 1
        if len(set(s)) != DRAW_SIZE or (o is not None and len(set(o)) != DRAW_SIZE):
            report["duplicate_in_draw"] += 1
        if o is None:
            report["ordered_missing"] += 1
        else:
            if sorted(o) != sorted(s):
                report["set_mismatch"] += 1
            if o == s:
                report["order_identical_to_sorted"] += 1
        d = datetime.strptime(rec["date"], "%Y-%m-%d").date()
        if prev is not None and (d - prev).days != 1:
            report["date_anomalies"].append(f"{rec['period']}:{rec['date']} 距上一期 {(d - prev).days} 天")
        prev = d
    return report


# ── 主流程 ──────────────────────────────────────────────────────────────

def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description="快乐8 开奖数据抓取（有序 + 无序）")
    ap.add_argument("--incremental", action="store_true", help="增量抓取（默认全量）")
    ap.add_argument("--no-backfill", action="store_true", help="不读本项目已有档案补齐（有序仅官方约 342 期）")
    ap.add_argument("--seed", default=None, help="一次性种子档案路径（默认用本项目 data/kl8_history_ordered.txt）")
    ap.add_argument("--no-xlsx", action="store_true", help="不生成 Excel")
    ap.add_argument("--outdir", default=str(DATA), help="输出目录")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    raw_path = outdir / "kl8_raw.json"
    seed_path = Path(args.seed) if args.seed else (outdir / "kl8_history_ordered.txt")

    existing: list[dict] = []
    if args.incremental and raw_path.exists():
        try:
            existing = json.loads(raw_path.read_text(encoding="utf-8"))
            print(f"[增量] 本地已有 {len(existing)} 期")
        except Exception as exc:  # noqa: BLE001
            print(f"[增量] 本地原始档不可读，改全量：{exc}")
            existing = []

    print("[1/4] 抓取官方接口……")
    rows = fetch_incremental(existing) if existing else fetch_all()
    if not rows:
        print("!! 没有抓到任何数据", file=sys.stderr)
        return 2
    print(f"      共 {len(rows)} 期：{rows[-1]['period']} ~ {rows[0]['period']}")

    print("[2/4] 有序数据补齐 + 校验……")
    back = {"seed_periods": 0, "backfilled_from_local": 0,
            "coverage": {"official": 0, "local": 0, "missing": 0},
            "overlap_checked": 0, "overlap_disagreements": 0, "disagreements": []}
    if not args.no_backfill:
        seed = load_seed(seed_path)
        back = backfill(rows, seed, seed_path)
        print(f"      种子：{seed_path}（{back['seed_periods']} 期）")
        print(f"      有序覆盖：官方 {back['coverage']['official']} 期 / 本项目档案补 {back['coverage']['local']} 期"
              f" / 缺失 {back['coverage']['missing']} 期")
        print(f"      官方∩档案 核对 {back['overlap_checked']} 期，分歧 {back['overlap_disagreements']} 期")
    else:
        for rec in rows:
            off = rec.get("official_ordered")
            rec["ordered"] = off
            rec["order_source"] = "cwl" if off is not None else "missing"
            back["coverage"]["official" if off is not None else "missing"] += 1

    report = validate(rows)
    for k, v in report.items():
        print(f"      {k}: {v}")

    print("[3/4] 写文件……")
    write_text(outdir / "kl8_history_ordered.txt",
               [ln for ln in (fmt_line(r, True) for r in rows) if ln])
    write_text(outdir / "kl8_history_unordered.txt", [fmt_line(r, False) for r in rows])
    write_csv(outdir / "kl8_ordered.csv", rows, True)
    write_csv(outdir / "kl8_unordered.csv", rows, False)
    raw_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    xlsx_ok = False
    if not args.no_xlsx:
        xlsx_ok = write_xlsx(outdir / "kl8_有序.xlsx", rows, True, "有序")
        xlsx_ok = write_xlsx(outdir / "kl8_无序.xlsx", rows, False, "无序") or xlsx_ok

    print("[4/4] 元信息……")
    meta = {
        "source": API + "?name=kl8",
        "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "field_map": {"ordered 有序": "kjhyjsx（出球顺序）",
                      "unordered 无序": "red（升序）"},
        "row_order": "期号降序（最新在前）",
        "self_contained": "只读本项目 data/ 目录，不依赖任何外部/共享文件",
        "backfill": back,
        "validation": report,
        "excel_generated": xlsx_ok,
    }
    (outdir / "kl8_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n最新 3 期（有序 / 无序）：")
    for rec in rows[:3]:
        o = "-".join(f"{n:02d}" for n in rec["ordered"]) if rec["ordered"] else "-"
        s = "-".join(f"{n:02d}" for n in rec["sorted"])
        print(f"  {rec['period']} {rec['date']}  有序 {o}")
        print(f"  {'':11s}        无序 {s}")
    print(f"\n输出目录：{outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
