"""L1 冻结留痕：把每期预测写进 work/ledger/forecasts.jsonl（只追加，绝不改历史）。

为什么需要：next_prediction.json / 方法明细_*.md 每次都被覆盖，导致"昨天谁预测了什么"
无法回溯、无法结算、无法做样本外检验。本脚本把 {期号, 生成时间, 每法 top20 与 80 维分数,
分数哈希, 代码 md5 清单} 追加成不可变证据行，供 L2 结算 / L3 配对检验 / L4 权重学习使用。

用法：
    python scripts\\forecast_ledger.py                # 为下一期留痕（默认全部 46 key）
    python scripts\\forecast_ledger.py --keys markov1,pso   # 只留部分
    python scripts\\forecast_ledger.py --force        # 同期已有留痕时追加 revision=N（不删除旧行）

验收（两条命令即可）：
    python scripts\\forecast_ledger.py ; python scripts\\forecast_ledger.py
    → 第二次 exit=3、输出 [拒绝]、forecasts.jsonl 行数不变
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEDGER = ROOT / "work" / "ledger"
FORECASTS = LEDGER / "forecasts.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            out.append(json.loads(ln))
    return out


def append_line(path: Path, obj: dict) -> tuple[str, str]:
    """追加一行，返回 (追加前 sha256, 追加后前部校验 sha256)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    before = path.read_bytes() if path.exists() else b""
    h_before = hashlib.sha256(before).hexdigest()
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")
    after = path.read_bytes()
    h_prefix = hashlib.sha256(after[: len(before)]).hexdigest()
    if h_prefix != h_before:
        raise RuntimeError("追加破坏了历史字节：写入后前部哈希与原文件不一致")
    return h_before, h_prefix


def code_fingerprint() -> dict[str, str]:
    out = {}
    for p in sorted((ROOT / "kl8pred").rglob("*.py")):
        out[p.relative_to(ROOT).as_posix()] = hashlib.md5(p.read_bytes()).hexdigest()
    for p in sorted((ROOT / "scripts").glob("forecast_ledger.py")):
        out[p.relative_to(ROOT).as_posix()] = hashlib.md5(p.read_bytes()).hexdigest()
    return out


def score_hash(scores: np.ndarray) -> str:
    return hashlib.sha256(np.round(np.asarray(scores, dtype=np.float64), 6).tobytes()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", default="", help="逗号分隔；默认全部注册 key")
    ap.add_argument("--force", action="store_true", help="同期已有留痕时追加 revision")
    args = ap.parse_args()

    from kl8pred.core.contract import DISABLED, build_all, sanitize
    from kl8pred.core.evaluate import predict_next
    from kl8pred.run import _load

    hist, reg, load_errs = _load()
    keys = [k.strip() for k in args.keys.split(",") if k.strip()] or sorted(reg)
    keys = [k for k in keys if k not in DISABLED]
    latest = int(hist.periods[-1])
    target = latest + 1

    existing = read_jsonl(FORECASTS)
    rev = 1 + sum(1 for e in existing if int(e.get("period", -1)) == target)
    if rev > 1 and not args.force:
        print(f"[拒绝] {target} 期已有 {rev - 1} 份留痕（不可变证据，禁止覆盖）。"
              f"确需重录请加 --force，会追加 revision={rev} 而不删除旧行。")
        return 3

    methods: dict[str, dict] = {}
    errors: list[str] = []
    for m in build_all(keys):
        try:
            s = sanitize(m.scores(hist, hist.n))
            r = predict_next(m, hist)
            methods[m.key] = {
                "name": m.name,
                "family": getattr(m, "family", ""),
                "top20": [int(x) for x in r["picks"]],
                "scores": [round(float(x), 4) for x in s],
                "score_hash": score_hash(s),
            }
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{m.key}: {type(exc).__name__}: {exc}")

    row = {
        "period": target,
        "revision": rev,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "mode": "live",
        "data_upto_period": latest,
        "rows": int(hist.n),
        "keys": len(methods),
        "errors": errors,
        "load_errors": load_errs,
        "code_md5": code_fingerprint(),
        "methods": methods,
    }
    h_before, h_prefix = append_line(FORECASTS, row)
    print(f"[留痕] 期号 {target} revision={rev} 方法 {len(methods)}/{len(keys)} 异常 {len(errors)}")
    print(f"[留痕] 文件 {FORECASTS.relative_to(ROOT)} 行数 {len(existing) + 1}")
    print(f"[留痕] 追加前 sha256={h_before[:16]} 追加后前部校验={h_prefix[:16]} "
          f"{'一致' if h_before == h_prefix else '不一致!!'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
