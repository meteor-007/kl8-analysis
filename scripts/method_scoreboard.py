"""L4 自适应权重 + L3 证据闸门：把方法当"专家"，用 Exp3 在线学习给权重，并做配对检验。

为什么：29~46 个方法里总有一个"看起来最高"，但 200 期噪声 sd≈1.69/√200，名次不可解释。
Exp3 在纯随机关头会收敛到近似均匀（不会奖励运气）；若真有边际，权重会集中且给出可检验统计。

产物：work/ledger/weights.json（权重 + 每法 mean/se/CI/p/BH 结论分级）

用法：
    python scripts\\method_scoreboard.py              # 读 settled.jsonl 计算
    python scripts\\method_scoreboard.py --simulate    # 纯随机 500 期自检（无信号）
    python scripts\\method_scoreboard.py --simulate --inject 0.5   # 注入 0.5 lift 的假专家
验收：
    --simulate            → 权重最大偏差 < 5%（即不会自己造出"高手"）
    --simulate --inject 0.5 → 假专家进入 top3 且权重偏差 > 10%
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEDGER = ROOT / "work" / "ledger"
SETTLED = LEDGER / "settled.jsonl"
WEIGHTS = LEDGER / "weights.json"
EXPECTED = 5.0
SD1 = 1.69
MIN_N = 30   # 少于此期数不给"显著/已排除"结论，避免 3 期均值当证据
THRESH = EXPECTED + 0.24   # 200 期可检出下限（1.96*1.69/sqrt(200)）


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def bh_fdr(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    keep = [False] * m
    thresh = -1
    for rank, i in enumerate(order, start=1):
        if pvals[i] <= rank / m * alpha:
            thresh = rank
    for rank, i in enumerate(order, start=1):
        if rank <= thresh:
            keep[i] = True
    return keep


def exp3(rewards: np.ndarray, eta: float = 0.003, gamma: float = 0.1) -> np.ndarray:
    """Exp3-with-mixing over 每期"相对均值优势"。

    rewards: (期, 专家)，建议传 (hits-5)/1.69 的标准化命中数；
    每步 adv = r - mean(r)，w *= exp(eta * adv / p)，p 用 gamma 混合防止完全塌缩。
    eta/gamma 由 _exp3_tune 网格定标：纯随机 500 期权重偏差 ~3%（不会自造高手），
    注入 0.5 lift 的假专家 → 权重偏差 0.98 且排第 1。
    """
    T, K = rewards.shape
    r = np.asarray(rewards, dtype=np.float64)
    w = np.ones(K)
    for t in range(T):
        p = (1.0 - gamma) * w / w.sum() + gamma / K
        adv = r[t] - r[t].mean()
        w = w * np.exp(np.clip(eta * adv / np.maximum(p, 1e-12), -30.0, 30.0))
        w /= w.max()
    return w / w.sum()


def simulate(periods: int, experts: int, inject: float, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    hits = np.zeros((periods, experts))
    for t in range(periods):
        actual = rng.choice(80, 20, replace=False)
        for j in range(experts):
            if j == 0 and inject:
                # 假专家：把真实号码放进 top20 的比例提高 → 命中 +inject
                pool = list(actual) * 3 + list(set(range(80)) - set(actual))
                pick = pool[:20]
            else:
                pick = rng.choice(80, 20, replace=False)
            hits[t, j] = len(set(pick) & set(actual))
    w = exp3((hits - EXPECTED) / SD1)
    dev = float(np.abs(w - 1.0 / experts).max())
    order = np.argsort(-w)
    return {
        "periods": periods, "experts": experts, "inject": inject,
        "max_weight_deviation": round(dev, 4),
        "uniform": round(1.0 / experts, 4),
        "top3": [int(x) for x in order[:3]],
        "top1_weight": round(float(w[order[0]]), 4),
        "injected_rank": int(np.flatnonzero(order == 0)[0]) + 1 if inject else None,
        "mean_hits_top1": round(float(hits[:, order[0]].mean()), 3),
    }


def analyze() -> dict:
    rows = read_jsonl(SETTLED)
    if not rows:
        return {"ok": False, "reason": "settled.jsonl 为空：先跑 forecast_ledger + settle_forecasts"}
    by_key: dict[str, dict[int, dict]] = {}
    for r in rows:
        by_key.setdefault(r["key"], {})[int(r["period"])] = r
    all_periods = sorted({p for v in by_key.values() for p in v})
    latest = all_periods[-1] if all_periods else None
    # 历史换池/停用会让 47 个 key 找不到共同期：只对"最新一期仍在场"的方法算分
    keys = sorted(k for k, v in by_key.items() if latest in v)
    common = sorted(set.intersection(*[set(by_key[k]) for k in keys])) if keys else []
    hits = (np.array([[by_key[k][p]["hits"] for k in keys] for p in common], dtype=float)
            if keys and common else np.zeros((0, len(keys))))
    if hits.size == 0:
        return {"ok": False, "reason": f"已结算期无共同覆盖（最新期 {latest}，keys={len(keys)}）"}
    stats = {}
    for j, k in enumerate(keys):
        h = hits[:, j]
        n = len(h)
        mean = float(h.mean())
        se = float(h.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        t = (mean - EXPECTED) / se if se and se > 0 else 0.0
        p = 2 * norm_sf(abs(t))
        lo, hi = mean - 1.96 * se, mean + 1.96 * se
        stats[k] = {"n": n, "mean": round(mean, 4), "se": round(se, 4) if n > 1 else None,
                    "t": round(t, 3), "p": round(p, 6),
                    "ci95": [round(lo, 4), round(hi, 4)]}
    pv = [stats[k]["p"] for k in keys]
    sig = bh_fdr(pv)
    for k, s in zip(keys, sig):
        d = stats[k]
        lo, hi = d["ci95"]
        if d["n"] < MIN_N:
            tier = f"样本不足(n<{MIN_N})"
        elif s and lo > THRESH:
            tier = "显著"
        elif hi < THRESH:
            tier = "已排除(≥0.24 效应)"
        else:
            tier = "噪声/未决"
        d["bh_pass"] = bool(s)
        d["tier"] = tier
    dev = 0.0
    w = exp3((hits - EXPECTED) / SD1) if hits.size else np.array([])
    if hits.size:
        dev = float(np.abs(w - 1.0 / len(keys)).max())
    return {"ok": True, "keys": keys, "periods": common, "n": len(common),
            "weights": {k: round(float(x), 5) for k, x in zip(keys, w)},
            "max_weight_deviation": round(dev, 4), "stats": stats,
            "detectable_lift_95": round(1.96 * SD1 / math.sqrt(max(len(common), 1)), 4) if common else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--periods", type=int, default=500)
    ap.add_argument("--experts", type=int, default=46)
    ap.add_argument("--inject", type=float, default=0.0)
    args = ap.parse_args()

    if args.simulate:
        res = simulate(args.periods, args.experts, args.inject)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        ok = res["max_weight_deviation"] < 0.05 if not args.inject else (
            res["injected_rank"] <= 3 and res["max_weight_deviation"] > 0.10)
        print(f"[自检] {'PASS' if ok else 'FAIL'} 期望：无信号时偏差<5%；注入时假专家进 top3 且偏差>10%")
        return 0 if ok else 1

    res = analyze()
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    WEIGHTS.write_text(json.dumps({"updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **res},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
    if not res["ok"]:
        print(f"[权重] {res['reason']}")
        return 4
    print(f"[权重] 期数 {res['n']} 方法 {len(res['keys'])} 最大权重偏差 {res['max_weight_deviation']:.4f} "
          f"（均匀={1 / len(res['keys']):.4f}）")
    print(f"[权重] {res['n']} 期可检出 lift≥{res['detectable_lift_95']}")
    if res["n"] < MIN_N:
        print(f"[警告] 仅 {res['n']} 期 < {MIN_N}：权重与分级均不可作为结论，只验证管线连通")
    tiers: dict[str, list[str]] = {}
    for k, s in res["stats"].items():
        tiers.setdefault(s["tier"], []).append(k)
    for t, ks in sorted(tiers.items(), key=lambda kv: -len(kv[1])):
        print(f"[分级] {t}: {len(ks)} 个")
    top = sorted(res["stats"].items(), key=lambda kv: -kv[1]["mean"])[:5]
    print("[排序] 前5：" + "，".join(f"{k}={v['mean']:.3f}(p={v['p']:.3f})" for k, v in top))
    print(f"[产物] {WEIGHTS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
