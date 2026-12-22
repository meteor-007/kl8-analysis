# -*- coding: utf-8 -*-
"""元启发式族 + 蒙特卡洛审计脚本（临时，跑完即删）。

输出：work/audit/_audit_meta.json + 控制台表格。所有结论数字都由本脚本现算。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kl8pred.core.data import load                                  # noqa: E402
from kl8pred.core.evaluate import backtest, RANDOM_EXPECT           # noqa: E402
from kl8pred.core.features import frequency_rate                    # noqa: E402
from kl8pred.methods.audit_meta_full import (                       # noqa: E402
    MetaRegularized, MonteCarloConditional, _batch_eval)
from kl8pred.methods.metaheuristic import (                         # noqa: E402
    FEATURE_NAMES, GeneticAlgorithm, ParticleSwarm, SimulatedAnnealing, _build_stack)
from kl8pred.methods.statistical import MonteCarlo                   # noqa: E402

OLD = {
    "pso": ParticleSwarm,
    "sa": SimulatedAnnealing,
    "ga": GeneticAlgorithm,
    "monte_carlo": MonteCarlo,
}
NEW = {
    "mc_v2": MonteCarloConditional,
    "meta_regularized": MetaRegularized,
}
OUT = {}


def hits_auc(w: np.ndarray, F: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    S = np.einsum("k,kto->to", np.asarray(w, dtype=np.float64), F)
    top = np.argpartition(-S, 20, axis=1)[:, :20]
    hits = np.take_along_axis(Y, top, axis=1).sum(axis=1)
    aucs = []
    for r in range(S.shape[0]):
        row = S[r]
        pos = row[Y[r] > 0]
        neg = row[Y[r] <= 0]
        aucs.append(float((pos[:, None] > neg[None, :]).mean()
                          + 0.5 * (pos[:, None] == neg[None, :]).mean()))
    return float(hits.mean()), float(np.mean(aucs))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(a @ b / (na * nb))


def main() -> None:
    t_start = time.time()
    hist = load()
    n = hist.n
    print(f"期数={n} 最新={hist.latest_period()}", flush=True)
    OUT["n"] = n

    # ---------- A. 三个优化器最终权重向量 ----------
    weights, w_at = {}, {}
    for key, cls in [("pso", ParticleSwarm), ("sa", SimulatedAnnealing), ("ga", GeneticAlgorithm)]:
        m = cls()
        m.scores(hist, n)
        w = np.array([m.last_weights_[k] for k in FEATURE_NAMES], dtype=np.float64)
        weights[key] = w
        w_at[key] = {str(t): None for t in ()}
        # 三个时间点各取一次，看是否稳定
        series = {}
        for t in (n - 400, n - 200, n):
            mm = cls()
            mm.scores(hist, t)
            series[str(t)] = [float(mm.last_weights_[k]) for k in FEATURE_NAMES]
        w_at[key] = series
        print(f"{key:4s} w@{n}={np.round(w, 3).tolist()} neg={int((w < 0).sum())}/5", flush=True)

    keys3 = ["pso", "sa", "ga"]
    cos_mat = {a: {b: round(cosine(weights[a], weights[b]), 4) for b in keys3} for a in keys3}
    print("cosine:", json.dumps(cos_mat, ensure_ascii=False), flush=True)
    OUT["weights"] = {k: [round(float(x), 4) for x in v] for k, v in weights.items()}
    OUT["weights_series"] = w_at
    OUT["cosine"] = cos_mat
    OUT["neg_count"] = {k: int((v < 0).sum()) for k, v in weights.items()}

    # ---------- B. 样本内最优 -> 样本外 ----------
    T_BIG = 640
    tr_rows, oos_rows = 240, 400
    F, Y, _ = _build_stack(hist, n, T_BIG)
    Ftr, Ytr = F[:, :tr_rows], Y[:tr_rows]
    Fo, Yo = F[:, tr_rows:tr_rows + oos_rows], Y[tr_rows:tr_rows + oos_rows]
    print(f"stack rows={F.shape[1]} in={tr_rows} oos={Fo.shape[1]}", flush=True)

    overfit = {}
    for key, cls in [("pso", ParticleSwarm), ("sa", SimulatedAnnealing), ("ga", GeneticAlgorithm)]:
        w = cls().search(Ftr, Ytr)
        hi, ai = hits_auc(w, Ftr, Ytr)
        ho, ao = hits_auc(w, Fo, Yo)
        overfit[key] = {"in_hits": round(hi, 4), "in_auc": round(ai, 4),
                        "oos_hits": round(ho, 4), "oos_auc": round(ao, 4),
                        "gap": round(hi - ho, 4), "w": [round(float(x), 3) for x in w]}
        print(f"{key:4s} in={hi:.3f} oos={ho:.3f} gap={hi-ho:+.3f} auc_in={ai:.3f} auc_oos={ao:.3f}", flush=True)

    w = MetaRegularized()._fit(Ftr, Ytr)
    hi, ai = hits_auc(w, Ftr, Ytr)
    ho, ao = hits_auc(w, Fo, Yo)
    overfit["meta_regularized"] = {"in_hits": round(hi, 4), "in_auc": round(ai, 4),
                                   "oos_hits": round(ho, 4), "oos_auc": round(ao, 4),
                                   "gap": round(hi - ho, 4), "w": [round(float(x), 3) for x in w]}
    print(f"meta_regularized in={hi:.3f} oos={ho:.3f} gap={hi-ho:+.3f}", flush=True)
    OUT["overfit"] = overfit

    # ---------- B2. 600 次随机评估的选择偏差 ----------
    reps, batch = 10, 600
    best_in, best_oos, mean_in = [], [], []
    for r in range(reps):
        rng = np.random.default_rng(1000 + r)
        W = rng.uniform(-1.5, 1.5, (batch, 5))
        hin = _batch_eval(W, Ftr, Ytr)[1]
        hoo = _batch_eval(W, Fo, Yo)[1]
        k = int(np.argmax(hin))
        best_in.append(float(hin[k]))
        best_oos.append(float(hoo[k]))
        mean_in.append(float(hin.mean()))
    OUT["random600"] = {"reps": reps, "batch": batch,
                        "mean_in": round(float(np.mean(mean_in)), 4),
                        "best_in": round(float(np.mean(best_in)), 4),
                        "best_oos": round(float(np.mean(best_oos)), 4),
                        "max_in": round(float(np.max(best_in)), 4),
                        "min_oos": round(float(np.min(best_oos)), 4)}
    print("random600:", json.dumps(OUT["random600"], ensure_ascii=False), flush=True)

    # ---------- C. monte_carlo 是否等价于频率排序 ----------
    from scipy.stats import spearmanr
    mc_check = {}
    for t in (n - 200, n - 60, n):
        s = MonteCarlo().scores(hist, t)
        f = np.asarray(frequency_rate(hist, t, 300), dtype=np.float64)
        rho = float(spearmanr(s, f).statistic)
        top_s = set(np.argsort(-s, kind="stable")[:20].tolist())
        top_f = set(np.argsort(-f, kind="stable")[:20].tolist())
        # 用同一 seed 再跑一次，看模拟噪声会不会改变 top20
        s2 = MonteCarlo().scores(hist, t)
        same = int(np.array_equal(s, s2))
        mc_check[str(t)] = {"spearman": round(rho, 4), "top20_overlap": len(top_s & top_f),
                            "deterministic": same}
        print(f"mc t={t} rho={rho:.4f} top20={len(top_s & top_f)}/20", flush=True)
    OUT["mc_equiv"] = mc_check

    # ---------- D. 200 期对照回测 ----------
    table = {}
    for key, cls in list(OLD.items()) + list(NEW.items()):
        t0 = time.time()
        res = backtest(cls(), hist, steps=200, k=20)
        s = res.summary()
        s["elapsed_s"] = round(time.time() - t0, 2)
        table[key] = s
        print(f"BT {key:17s} hits={s.get('mean_hits')} se={s.get('se')} "
              f"auc={s.get('mean_auc')} err={len(res.errors)} {s['elapsed_s']}s", flush=True)
    OUT["backtest"] = table

    # ---------- E. 泄露自检 ----------
    leaks = {}
    for key, cls in NEW.items():
        worst = 0.0
        for t in (n - 120, n - 40, n - 5, n):
            a = cls().scores(hist, t)
            b = cls().scores(hist.slice_until(t), t)
            worst = max(worst, float(np.max(np.abs(a - b))))
        leaks[key] = round(worst, 10)
        print(f"leak {key}: max|Δ|={worst:.3e}", flush=True)
    OUT["leak"] = leaks

    OUT["elapsed_total_s"] = round(time.time() - t_start, 1)
    (ROOT / "report" / "_audit_meta.json").write_text(
        json.dumps(OUT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TOTAL {OUT['elapsed_total_s']}s", flush=True)


if __name__ == "__main__":
    main()
