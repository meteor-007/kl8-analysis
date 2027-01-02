"""L2 到期结算：把 work/ledger/forecasts.jsonl 的预测与真实开奖对齐，写 settled.jsonl。

输出每(期,方法)：命中数 / AUC / 与上期重合 / 与全体平均分共识重合，并累计 30/100/200/500
期滚动窗口。只追加 settled 行（同一 period+revision+key 不重复写）。

用法：
    python scripts\\settle_forecasts.py                 # 结算所有已开奖的留痕
    python scripts\\settle_forecasts.py --backfill 5     # 用最近 5 期"重放"预测再立即结算（立即拿到证据）
    python scripts\\settle_forecasts.py --summary        # 只打印滚动窗口汇总

验收：--backfill 3 后，settled.jsonl 每法 3 行，hits 与
`len(set(top20) & set(实际开奖))` 手算一致。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEDGER = ROOT / "work" / "ledger"
FORECASTS = LEDGER / "forecasts.jsonl"
SETTLED = LEDGER / "settled.jsonl"
ROLLING = LEDGER / "rolling.json"
WINDOWS = (30, 100, 200, 500)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_lines(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    before = path.read_bytes() if path.exists() else b""
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    after = path.read_bytes()
    if not after.startswith(before):
        raise RuntimeError("settled 追加破坏了历史字节")


def index_of(hist, period: int) -> int | None:
    idx = np.flatnonzero(hist.periods == period)
    return int(idx[0]) if idx.size else None


def resolve_index(hist, period: int, data_upto=None) -> tuple[int | None, int]:
    """返回 (数据行号, 实际期号)；跨年改号时回退到「截止期之后的第一期」。"""
    idx = index_of(hist, period)
    if idx is not None:
        return idx, period
    if data_upto is None:
        return None, period
    after = [int(p) for p in hist.periods if int(p) > int(data_upto)]
    if not after:
        return None, period
    cand = min(after)
    idx = index_of(hist, cand)
    return (idx, cand) if idx is not None else (None, period)


def auc(scores: list[float], actual: set[int]) -> float:
    s = np.asarray(scores, dtype=np.float64)
    pos = np.array([s[n - 1] for n in actual])
    m = np.ones(80, dtype=bool)
    m[[n - 1 for n in actual]] = False
    neg = s[m]
    if not pos.size:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def settle_entry(hist, entry: dict) -> list[dict]:
    period = int(entry["period"])
    idx, actual_period = resolve_index(hist, period, entry.get("data_upto_period"))
    if idx is None:
        return []
    actual = {int(x) for x in np.flatnonzero(hist.mask[idx]) + 1}
    prev = {int(x) for x in np.flatnonzero(hist.mask[idx - 1]) + 1} if idx > 0 else set()
    ms = entry["methods"]
    agg = np.zeros(80)
    for v in ms.values():
        s = np.asarray(v["scores"], dtype=np.float64)
        sd = s.std()
        agg += (s - s.mean()) / sd if sd > 1e-12 else np.zeros(80)
    consensus = {int(x) + 1 for x in np.argsort(-agg, kind="stable")[:20]}
    rows = []
    for key, v in ms.items():
        pk = {int(x) for x in v["top20"]}
        rows.append({
            "period": period, "revision": int(entry.get("revision", 1)), "mode": entry.get("mode", "live"),
            "key": key, "family": v.get("family", ""),
            "hits": len(pk & actual), "auc": round(auc(v["scores"], actual), 6),
            "prev_overlap": len(pk & prev), "consensus_overlap": len(pk & consensus),
            "actual_period": actual_period,
            "score_hash": v.get("score_hash"), "settled_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
    return rows


def rolling_rows(settled: list[dict]) -> dict:
    by_key: dict[str, list[dict]] = {}
    for r in settled:
        by_key.setdefault(r["key"], []).append(r)
    out: dict[str, dict] = {}
    for key, rows in by_key.items():
        rows.sort(key=lambda r: (r["period"], r["revision"]))
        # 同期多 revision 只取最后一次
        dedup: dict[int, dict] = {}
        for r in rows:
            dedup[int(r["period"])] = r
        seq = [dedup[p] for p in sorted(dedup)]
        hits = np.array([r["hits"] for r in seq], dtype=float)
        item = {"n_total": len(seq), "mean_all": round(float(hits.mean()), 4) if seq else None}
        for w in WINDOWS:
            if len(hits) >= w:   # 窗口必须真的有 w 期，不足不填，避免把 3 期均值当"30 期窗口"
                tail = hits[-w:]
                item[f"mean_{w}"] = round(float(tail.mean()), 4)
                item[f"sd_{w}"] = round(float(tail.std(ddof=1)), 4) if tail.size > 1 else None
        out[key] = item
    return out


def do_backfill(hist, n: int) -> int:
    from kl8pred.core.contract import DISABLED, build_all, sanitize
    from kl8pred.core.evaluate import predict_next
    from kl8pred.run import _load

    hist, reg, _ = _load()
    keys = [k for k in sorted(reg) if k not in DISABLED]
    start = max(1, hist.n - n)
    existing = {(int(e["period"]), int(e.get("revision", 1))) for e in read_jsonl(FORECASTS)}
    added = 0
    for idx in range(start, hist.n):
        period = int(hist.periods[idx])
        if (period, 1) in existing:
            continue
        sub = hist.slice_until(idx)
        if sub.n < 60:
            continue
        methods = {}
        for m in build_all(keys):
            try:
                s = sanitize(m.scores(sub, sub.n))
                r = predict_next(m, sub)
                methods[m.key] = {"name": m.name, "family": getattr(m, "family", ""),
                                  "top20": [int(x) for x in r["picks"]],
                                  "scores": [round(float(x), 4) for x in s],
                                  "score_hash": ""}
            except Exception:  # noqa: BLE001
                continue
        entry = {"period": period, "revision": 1, "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "mode": "backfill", "data_upto_period": int(hist.periods[idx - 1]),
                 "rows": int(sub.n), "keys": len(methods), "errors": [],
                 "code_md5": {}, "methods": methods}
        append_lines(FORECASTS, [entry])
        added += 1
        print(f"[重放] {period} 期 方法 {len(methods)}")
    return added


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", type=int, default=0, help="重放最近 N 期预测并结算")
    ap.add_argument("--summary", action="store_true", help="只打印滚动窗口")
    args = ap.parse_args()

    from kl8pred.run import _load
    hist, _, _ = _load()

    if args.backfill:
        do_backfill(hist, args.backfill)

    entries = read_jsonl(FORECASTS)
    settled = read_jsonl(SETTLED)
    done = {(int(r["period"]), int(r["revision"]), r["key"]) for r in settled}
    new_rows: list[dict] = []
    for e in entries:
        for r in settle_entry(hist, e):
            if (r["period"], r["revision"], r["key"]) not in done:
                new_rows.append(r)
    append_lines(SETTLED, new_rows)

    allrows = settled + new_rows
    roll = rolling_rows(allrows)
    ROLLING.parent.mkdir(parents=True, exist_ok=True)
    ROLLING.write_text(json.dumps({"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   "settled_rows": len(allrows), "methods": roll},
                                  ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[结算] 留痕 {len(entries)} 期 → 新增 {len(new_rows)} 行，累计 {len(allrows)} 行；汇总 {ROLLING.name}")
    if roll:
        top = sorted(((k, v["mean_all"]) for k, v in roll.items() if v["mean_all"] is not None),
                     key=lambda kv: -kv[1])[:5]
        print("[结算] 均值前5：" + "，".join(f"{k}={m:.3f}" for k, m in top))
        for w in (30, 100, 200):
            n_ok = sum(1 for v in roll.values() if v.get(f"mean_{w}") is not None)
            print(f"[结算] {w} 期窗口可用方法 {n_ok}/{len(roll)}")
    else:
        print("[结算] 尚无可用结算数据：先跑 python scripts\\forecast_ledger.py（或 --backfill 5）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
