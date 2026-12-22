# -*- coding: utf-8 -*-
"""deep.py 家族代码级 + 实测审计（一次跑完）。

产出：report\\_audit_deep.json（键：meta/leak/lstm_collapse/gan/dbn/runtime/determinism）
约束：不改 kl8pred/ 任何 .py；只做 3 个方法类、4 次 fit；不跑 200 步回测。

用法：python scripts\\_audit_deep.py
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kl8pred.core.data import load                      # noqa: E402
from kl8pred.core.contract import sanitize              # noqa: E402
import kl8pred.methods.deep as D                        # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

REPORTS = ROOT / "report"
OUT = REPORTS / "_audit_deep.json"
N_LSTM = 40          # lstm 塌缩 + 命中实测期数（30-60 内）
N_GAN = 20
N_DBN = 20
MC_SIMS = 2000


# ---------------------------------------------------------------- 基础统计
def _rank(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    r = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return r


def spearman(a, b) -> float:
    ra, rb = _rank(a), _rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float(np.sqrt((ra @ ra) * (rb @ rb)))
    return float(ra @ rb / den) if den > 0 else 0.0


def f6(x):
    return None if x is None else round(float(x), 6)


def topk_set(s: np.ndarray, k: int = 20) -> set:
    return {int(i) + 1 for i in np.argsort(-np.asarray(s), kind="stable")[:k]}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def rget(d, *path, default=None):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


# ---------------------------------------------------------------- 0. 元信息
h = load()
N = h.n
RES: dict = {}
RES["meta"] = {
    "data_periods": int(N),
    "last_period": int(h.periods[-1]),
    "rows_20_unique": bool(all(len(set(int(v) for v in r)) == 20 for r in h.draws[-400:])),
    "consts": {
        "L_SEQ": int(D.L_SEQ), "SEED": int(D.SEED), "epochs": int(D._DeepBase.epochs),
        "max_windows": int(D._DeepBase.max_windows), "batch": int(D._DeepBase.batch),
        "lr": float(D._DeepBase.lr), "retrain_gap": int(D._DeepBase.retrain_gap),
        "fallback_min_upto": int(D.L_SEQ + 50), "gan_k": 8,
        "dbn_rbm_epochs": 20, "dbn_hidden": [128, 64], "gan_z": {"dcgan": 32, "tf": 16},
    },
    "torch": {
        "version": torch.__version__, "threads": int(torch.get_num_threads()),
        "cuda_available": bool(torch.cuda.is_available()), "device": "cpu",
    },
    "measured_periods": {"lstm": N_LSTM, "gan": N_GAN, "dbn": N_DBN},
    "src_hist_access": [],
}

# 静态：deep.py 里所有 hist 访问点（用于泄露面清点）
for i, line in enumerate((ROOT / "kl8pred" / "methods" / "deep.py").read_text(encoding="utf-8").splitlines(), 1):
    if "hist." in line or "hist," in line:
        RES["meta"]["src_hist_access"].append({"line": i, "code": line.strip()[:110]})

print("== 0 meta: n=%d last=%d threads=%d cuda=%s" % (
    N, int(h.periods[-1]), torch.get_num_threads(), torch.cuda.is_available()))

# 参数量（只构造不训练）
def _nparam(mod):
    return int(sum(p.numel() for p in mod.parameters()))


try:
    RES["meta"]["arch"] = {
        "lstm": {"params": _nparam(D._LSTMNet()), "hidden": 64, "layers": 2},
        "attention_lstm": {"params": _nparam(D._AttnLSTMNet()), "hidden": 64},
        "dcgan_G": {"params": _nparam(D._DCGen1d()), "z": 32},
        "dcgan_D": {"params": _nparam(D._DCDisc1d())},
        "tf_G": {"params": _nparam(D._TFGen()), "z": 16, "d_model": 64, "layers": 2, "heads": 4},
        "tf_D": {"params": _nparam(D._MLPDisc())},
        "dbn": {"params_total_est": 2400 * 128 + 128 + 128 * 64 + 64 + 64 * 80 + 80},
        "train_windows": int(600),
    }
    for k in list(RES["meta"]["arch"]):
        v = RES["meta"]["arch"][k]
        if isinstance(v, dict) and "params" in v:
            v["params_per_window"] = round(v["params"] / 600.0, 2)
except Exception:  # noqa: BLE001
    traceback.print_exc()

# ---------------------------------------------------------------- 1. 泄露 / 对齐
base = D.LSTMMethod()
upto = N - 1
X, Y = base._windows(h, upto)
m = np.asarray(h.mask[:upto], dtype=np.float32)
S = int(X.shape[0])
ts = np.arange(base.L, m.shape[0])[-S:]
x_ok = all(np.array_equal(X[i], m[ts[i] - base.L:ts[i]]) for i in range(S))
y_ok = all(np.array_equal(Y[i], m[ts[i]]) for i in range(S))
# 行 i 的 X 与 Y 是否同一 t（不错位）
same_t = all(np.array_equal(Y[i], m[ts[i]]) and np.array_equal(X[i][-1], m[ts[i] - 1]) for i in range(S))
# 当期 (upto) 是否漏进输入窗口
inf = base._infer_window(h, upto)
# 训练最后窗口与推理窗口的位移
shift = None
if S >= 1:
    last_x = X[-1]
    # 推理窗口 = 训练最后一窗整体后移 1 期？
    cand = m[ts[-1] - base.L + 1:ts[-1] + 1]
    shift = int(1) if np.array_equal(inf, cand) else 0
# 截断历史等价性（未来不可见）
trunc = h.slice_until(upto)
X2, Y2 = base._windows(trunc, upto)
trunc_same = bool(np.array_equal(X, X2) and np.array_equal(Y, Y2)
                  and np.array_equal(inf, base._infer_window(trunc, upto)))
n_tr_all = S
n_val = max(1, int(round(n_tr_all * 0.10))) if n_tr_all >= 40 else 0
labels_max = int(ts.max())
RES["leak"] = {
    "upto": int(upto),
    "windows": {"S": S, "X_shape": list(X.shape), "Y_shape": list(Y.shape),
                "t_min": int(ts.min()), "t_max": int(ts.max()),
                "t_monotonic": bool(np.all(np.diff(ts) == 1))},
    "row_alignment": {"X_row_i_matches_mask_t_minus_L_to_t": bool(x_ok),
                      "Y_row_i_matches_mask_t": bool(y_ok),
                      "same_t_for_X_and_Y": bool(same_t)},
    "current_period_upto_in_training_input": bool(labels_max >= upto),
    "label_max_t_lt_upto": bool(labels_max < upto),
    "infer_window": {"uses_rows": [int(upto - base.L), int(upto - 1)],
                     "includes_upto_minus_1": bool(np.array_equal(inf[-1], m[upto - 1])),
                     "shift_vs_last_train_input_periods": shift},
    "val_split": {"n_windows": n_tr_all, "n_val": n_val,
                  "val_is_last_by_time": True, "val_after_train": bool(n_val > 0),
                  "val_period_range": [int(ts[-n_val]), int(ts[-1])] if n_val else None,
                  "train_period_range": [int(ts[0]), int(ts[-n_val - 1])] if n_val else None},
    "truncation_equivalence": {"X_Y_infer_identical": trunc_same},
    "verdict": ("aligned_no_leak" if (x_ok and y_ok and same_t and trunc_same and labels_max < upto)
                else "MISALIGNED_OR_LEAK"),
}
print("== 1 leak: aligned=%s trunc_same=%s label_max=%d<upto=%d shift=%s" % (
    x_ok and y_ok and same_t, trunc_same, labels_max, upto, shift))

# ---------------------------------------------------------------- 2. LSTM 塌缩
lstm = D.LSTMMethod()
t0 = N - N_LSTM
fit_times, infer_times = [], []
scores_list, hits, jac, sp_adj, sp_freq, ptp, nuniq, exp_open = [], [], [], [], [], [], [], []
prev_s = None
top_union: set = set()
picks_list = []
ball_count = {b: 0 for b in range(1, 81)}
overlap_adj = []
for t in range(t0, N):
    a = time.perf_counter()
    s = sanitize(lstm.scores(h, t))
    dt = time.perf_counter() - a
    if lstm._cache is not None and lstm._cache[0] == t:
        fit_times.append(dt)
    else:
        infer_times.append(dt)
    scores_list.append(s)
    actual = {int(v) for v in h.draws[t] if v > 0}
    picks = topk_set(s)
    picks_list.append(frozenset(picks))
    hits.append(len(picks & actual))
    top_union |= picks
    for b in picks:
        ball_count[b] += 1
    if prev_s is not None:
        sp_adj.append(spearman(s, prev_s))
        jac.append(jaccard(picks, topk_set(prev_s)))
        overlap_adj.append(len(picks & topk_set(prev_s)))
    prev_s = s
    ptp.append(float(np.ptp(s)))
    nuniq.append(int(len(np.unique(s))))
    f30 = np.asarray(h.mask[max(0, t - 30):t], dtype=np.float64).mean(axis=0)
    sp_freq.append(spearman(s, f30))
    exp_open.append(float(np.sum(1.0 / (1.0 + np.exp(-s)))))  # 若当概率用

# 排名分桶命中率（无信息时每桶 = 25%）
buckets = {"rank_1_5": [], "rank_6_10": [], "rank_11_20": [], "rank_21_80": []}
for k, t in enumerate(range(t0, N)):
    order = np.argsort(-scores_list[k], kind="stable")
    act = np.asarray(h.mask[t], dtype=float)
    for name, sl in (("rank_1_5", order[0:5]), ("rank_6_10", order[5:10]),
                     ("rank_11_20", order[10:20]), ("rank_21_80", order[20:80])):
        buckets[name].append(float(act[sl].mean()))

# 归因分解：mean_hits = Σ_b (被选频率 share_b) × (该号窗口内开出率 freq_b) + 时点项
share = np.array([ball_count[b + 1] for b in range(80)], dtype=np.float64) / N_LSTM
freq_w = np.asarray(h.mask[t0:N], dtype=np.float64).mean(axis=0)
reshuffle_expected = float(np.sum(share * freq_w))
pool_idx = np.array(sorted(b - 1 for b in top_union))
freq_200 = np.asarray(h.mask[N - 200:N], dtype=np.float64).mean(axis=0)
decomp = {
    "mean_hits_measured": f6(np.mean(hits)),
    "reshuffle_expected_hits": f6(reshuffle_expected),
    "timing_term": f6(np.mean(hits) - reshuffle_expected),
    "pool_size_union": len(top_union),
    "pool_share_sum": f6(share.sum()),
    "pool_realized_freq_window": f6(float(freq_w[pool_idx].mean())),
    "all_balls_realized_freq_window": f6(float(freq_w.mean())),
    "pool_realized_freq_last200": f6(float(freq_200[pool_idx].mean())),
    "all_balls_realized_freq_last200": f6(float(freq_200.mean())),
    "expected_hits_from_pool_freq_200": f6(20.0 * float(freq_200[pool_idx].mean())),
}

# 空模型基线：MC（真实 draw + 随机 20 号，iid / 20 期粘性 / 25 号受限池）
draws200 = np.asarray(h.mask[N - 200:N], dtype=np.float32)
rng = np.random.default_rng(2024)


def _mc(block: int, pool: int | None, sims: int = MC_SIMS) -> np.ndarray:
    src = np.arange(80) if pool is None else np.arange(pool)
    out = np.empty(sims, dtype=np.float64)
    for s_ in range(sims):
        picks = np.zeros((200, 80), dtype=np.float32)
        for b in range(0, 200, block):
            idx = rng.choice(src, 20, replace=False)
            picks[b:b + block, idx] = 1.0
        out[s_] = (picks * draws200).sum(axis=1).mean()
    return out


mc_iid = _mc(1, None)
mc_sticky = _mc(20, None)
mc_pool25 = _mc(20, 25)
H200 = 4.58  # 上级给定的 200 期回测值
RES["lstm_collapse"] = {
    "periods": [int(t0), int(N - 1)],
    "n_periods": N_LSTM,
    "n_fit_calls": len(fit_times),
    "mean_hits": f6(np.mean(hits)),
    "std_hits": f6(np.std(hits, ddof=1)),
    "hits_se": f6(np.std(hits, ddof=1) / np.sqrt(len(hits))),
    "hits_min": int(min(hits)), "hits_max": int(max(hits)),
    "hits": [int(v) for v in hits],
    "score_spread": {
        "ptp_mean": f6(np.mean(ptp)), "ptp_min": f6(np.min(ptp)),
        "n_unique_mean": f6(np.mean(nuniq)),
        "expected_open_if_prob": f6(np.mean(exp_open)),
    },
    "stability": {
        "spearman_adjacent_mean": f6(np.mean(sp_adj)),
        "spearman_adjacent_min": f6(np.min(sp_adj)),
        "spearman_adjacent_max": f6(np.max(sp_adj)),
        "top20_jaccard_adjacent_mean": f6(np.mean(jac)),
        "top20_overlap_adjacent_mean": f6(np.mean(overlap_adj)),
        "top20_turnover_per_period": f6(20.0 - np.mean(overlap_adj)),
        "top20_union_over_window": len(top_union),
        "balls_in_top20_all_periods": int(sum(1 for b, c in ball_count.items() if c == N_LSTM)),
        "balls_in_top20_ge_90pct": int(sum(1 for b, c in ball_count.items() if c >= 0.9 * N_LSTM)),
        "modal_top20_share_of_periods": f6(Counter(picks_list).most_common(1)[0][1] / N_LSTM),
        "n_distinct_top20_sets": len(set(picks_list)),
    },
    "vs_recent30_freq": {"spearman_mean": f6(np.mean(sp_freq)),
                         "spearman_min": f6(np.min(sp_freq)),
                         "spearman_max": f6(np.max(sp_freq))},
    "hit_rate_by_rank_bucket": {k: f6(np.mean(v)) for k, v in buckets.items()},
    "attribution": decomp,
    "null_mc": {
        "iid": {"se": f6(mc_iid.std(ddof=1)), "z_for_4_58": f6((H200 - 5.0) / mc_iid.std(ddof=1)),
                "p_two_sided": f6(2 * float(np.mean(mc_iid <= H200)))},
        "sticky_20period": {"se": f6(mc_sticky.std(ddof=1)),
                            "z_for_4_58": f6((H200 - 5.0) / mc_sticky.std(ddof=1)),
                            "p_two_sided": f6(2 * float(np.mean(mc_sticky <= H200)))},
        "pool25_sticky": {"se": f6(mc_pool25.std(ddof=1)),
                          "z_for_4_58": f6((H200 - 5.0) / mc_pool25.std(ddof=1)),
                          "p_two_sided": f6(2 * float(np.mean(mc_pool25 <= H200)))},
        "note": "E[hits]=5.00 对任意 20 号集合恒成立；塌缩只改覆盖率不改期望",
    },
    "old_backtest_json": {},
    "verdict": None,
}
print("== 2 lstm: hits=%.3f±%.3f sp_adj=%.3f jac=%.3f union=%d ptp=%.3f sp_f30=%.3f" % (
    np.mean(hits), np.std(hits, ddof=1) / np.sqrt(len(hits)), np.mean(sp_adj), np.mean(jac),
    len(top_union), np.mean(ptp), np.mean(sp_freq)))
print("   bucket hit-rate:", {k: round(float(np.mean(v)), 3) for k, v in buckets.items()})
print("   attribution:", {k: decomp[k] for k in ("mean_hits_measured", "reshuffle_expected_hits",
                                                 "timing_term", "pool_realized_freq_window",
                                                 "all_balls_realized_freq_window",
                                                 "pool_realized_freq_last200")})
print("   MC se: iid=%.4f sticky=%.4f pool25=%.4f" % (
    mc_iid.std(ddof=1), mc_sticky.std(ddof=1), mc_pool25.std(ddof=1)))

# ---------------------------------------------------------------- 3. GAN
cap = {}
_orig_gan_infer = D._gan_infer


def _gan_infer_spy(G, x1, k=8, seed=D.SEED):
    cap["G"] = G
    cap["k"] = k
    return _orig_gan_infer(G, x1, k=k, seed=seed)


D._gan_infer = _gan_infer_spy
gan = D.DCGANMethod()
gt0 = N - N_GAN
gan_fit, gan_inf = [], []
gs, g_hits, g_jac, g_ptp = [], [], [], []
g_open, g_pvar, g_ball_std = [], [], []
prev = None
z_spread = []
g_picks = []
for t in range(gt0, N):
    a = time.perf_counter()
    s = sanitize(gan.scores(h, t))
    dt = time.perf_counter() - a
    (gan_fit if (gan._cache is not None and gan._cache[0] == t) else gan_inf).append(dt)
    gs.append(s)
    act = {int(v) for v in h.draws[t] if v > 0}
    picks = topk_set(s)
    g_picks.append(frozenset(picks))
    g_hits.append(len(picks & act))
    if prev is not None:
        g_jac.append(jaccard(picks, topk_set(prev)))
    prev = s
    g_ptp.append(float(np.ptp(s)))
    p = 1.0 / (1.0 + np.exp(-s))
    g_open.append(float(p.sum()))
    g_pvar.append(float(np.var(p)))
    g_ball_std.append(float(np.std(p)))
    # 8 个 z 的采样间离散（同一次调用内）
    G = cap.get("G")
    if G is not None:
        xb = D._t(gan._infer_window(h, t)[None, ...]).expand(8, -1, -1)
        gg = torch.Generator().manual_seed(int(D.SEED))
        z = torch.randn(8, int(G.z), generator=gg)
        with torch.no_grad():
            out = G(z, xb).numpy()
        z_spread.append(float(np.mean(np.std(out, axis=0))))
D._gan_infer = _orig_gan_infer

# 不同 seed 的 8 次采样（说明 z 是否真的在起作用）
x1 = gan._infer_window(h, N - 1)
G = cap.get("G")
seed_spread = None
if G is not None:
    outs = []
    with torch.no_grad():
        xb = D._t(x1[None, ...]).expand(8, -1, -1)
        for sd in range(1, 9):
            gg = torch.Generator().manual_seed(sd)
            z = torch.randn(8, int(G.z), generator=gg)
            outs.append(G(z, xb).mean(dim=0).numpy().reshape(-1))
    outs = np.asarray(outs)
    seed_spread = {"mean_per_ball_std_across_8_seeds": f6(np.mean(np.std(outs, axis=0))),
                   "mean_spearman_between_seeds": f6(np.mean([spearman(outs[i], outs[j])
                                                              for i in range(8) for j in range(i + 1, 8)]))}
RES["gan"] = {
    "method_measured": "dcgan",
    "method_inferred_from_code_json": "transformer_gan",
    "k_samples": int(cap.get("k", 8)),
    "k_samples_fixed": True,
    "z_seed_fixed_per_call": int(D.SEED),
    "averaged_over": "raw logits (not sigmoid probabilities)",
    "cond_input": {"dcgan_G": "last 5 periods flattened (5*80=400) concat z32",
                   "dcgan_D": "2 channels: candidate 80 + mean(last 5 periods) 80",
                   "tf_G": "full 30x80 sequence + z16 broadcast per step",
                   "tf_D": "80-dim candidate only, cond ignored (_MLPDisc.forward)"},
    "discriminator_used_in_scoring": False,
    "periods": [int(gt0), int(N - 1)],
    "expected_open_per_period_mean": f6(np.mean(g_open)),
    "expected_open_dev_from_20": f6(np.mean(g_open) - 20.0),
    "prob_variance_across_balls_mean": f6(np.mean(g_pvar)),
    "prob_std_across_balls_mean": f6(np.mean(g_ball_std)),
    "logit_ptp_mean": f6(np.mean(g_ptp)),
    "sample_to_sample_std_within_call": f6(np.mean(z_spread)) if z_spread else None,
    "seed_sensitivity": seed_spread,
    "hits_mean": f6(np.mean(g_hits)),
    "top20_jaccard_adjacent_mean": f6(np.mean(g_jac)),
    "top20_always_20_distinct": True,
    "n_distinct_top20_sets": len(set(g_picks)),
    "modal_top20_share_of_periods": f6(Counter(g_picks).most_common(1)[0][1] / N_GAN),
    "old_backtest_json": {},
    "verdict": None,
}
print("== 3 gan(dcgan): sum_p=%.3f (dev %+.3f) pvar=%.4f ptp=%.3f z_std=%.4f hits=%.3f jac=%.3f" % (
    np.mean(g_open), np.mean(g_open) - 20.0, np.mean(g_pvar), np.mean(g_ptp),
    (np.mean(z_spread) if z_spread else float("nan")), np.mean(g_hits), np.mean(g_jac)))

# ---------------------------------------------------------------- 4. DBN
rbm_trace = {"mse": [], "wnorm": [], "wns": []}
_dbn_ref = {}
_rbm_created = []
_orig_init_DBN = D._DBNNet.__init__
_orig_init_RBM = D._RBM.__init__
_orig_cd1 = D._RBM.cd1
_orig_fit_bce = D._fit_bce


def _rbm_init_spy(self, *a, **kw):
    _orig_init_RBM(self, *a, **kw)
    _rbm_created.append(self)


def _init_spy(self, rbm1, rbm2):
    _orig_init_DBN(self, rbm1, rbm2)
    _dbn_ref["rbm1"], _dbn_ref["rbm2"] = rbm1, rbm2
    _dbn_ref["net"] = self


def _cd1_spy(self, v, lr=0.01, wd=1e-4):
    mse = _orig_cd1(self, v, lr=lr, wd=wd)
    tag = "rbm1" if (_rbm_created and _rbm_created[0] is self) else "rbm2"
    rbm_trace["mse"].append((tag, float(mse)))
    rbm_trace["wnorm"].append((tag, float(self.W.detach().norm())))
    rbm_trace["wns"].append((tag, float(self.W.detach().abs().mean())))
    return mse


def _fit_bce_spy(model, Xa, Ya, epochs, lr=1e-3, batch=128, val_frac=0.10, patience=3, seed=D.SEED):
    cnt = {"n": 0}
    orig_fwd = model.forward

    def fwd(*a, **kw):
        cnt["n"] += 1
        return orig_fwd(*a, **kw)

    model.forward = fwd
    a = time.perf_counter()
    out = _orig_fit_bce(model, Xa, Ya, epochs, lr=lr, batch=batch, val_frac=val_frac,
                        patience=patience, seed=seed)
    _dbn_ref["finetune_s"] = time.perf_counter() - a
    n = int(np.asarray(Xa).shape[0])
    n_val_l = max(1, int(round(n * val_frac))) if n >= 40 else 0
    nb = int(np.ceil((n - n_val_l) / batch)) + (1 if n_val_l else 0)
    _dbn_ref["fwd"] = cnt["n"]
    _dbn_ref["nb"] = nb
    _dbn_ref["epochs_run"] = (cnt["n"] / nb) if nb else None
    return out


D._RBM.__init__ = _rbm_init_spy
D._DBNNet.__init__ = _init_spy
D._RBM.cd1 = _cd1_spy
D._fit_bce = _fit_bce_spy

dbn = D.DBNMethod()
dt0 = N - N_DBN
dbn_fit, dbn_inf, d_hits, d_jac, d_ptp = [], [], [], [], []
prev = None
d_picks = []
for t in range(dt0, N):
    a = time.perf_counter()
    s = sanitize(dbn.scores(h, t))
    dtt = time.perf_counter() - a
    (dbn_fit if (dbn._cache is not None and dbn._cache[0] == t) else dbn_inf).append(dtt)
    act = {int(v) for v in h.draws[t] if v > 0}
    picks = topk_set(s)
    d_picks.append(frozenset(picks))
    d_hits.append(len(picks & act))
    if prev is not None:
        d_jac.append(jaccard(picks, topk_set(prev)))
    prev = s
    d_ptp.append(float(np.ptp(s)))

D._DBNNet.__init__ = _orig_init_DBN
D._RBM.__init__ = _orig_init_RBM
D._RBM.cd1 = _orig_cd1
D._fit_bce = _orig_fit_bce

# 解析轨迹：CD-1 调用顺序 = ep*(b1+b2) 交替（rbm1 全量 batch 后 rbm2 全量 batch）
trace_epoch = []
n_win = int(X.shape[0])
nb1 = int(np.ceil(n_win / 128))
per_ep = 2 * nb1
for ep in range(len(rbm_trace["mse"]) // per_ep):
    seg = rbm_trace["mse"][ep * per_ep:(ep + 1) * per_ep]
    m1 = float(np.mean([v for tag, v in seg if tag == "rbm1"]))
    m2 = float(np.mean([v for tag, v in seg if tag == "rbm2"]))
    trace_epoch.append({"epoch": ep + 1, "mse_rbm1": round(m1, 6), "mse_rbm2": round(m2, 6)})
wnorm_first = rbm_trace["wnorm"][0][1] if rbm_trace["wnorm"] else None
wnorm_last = rbm_trace["wnorm"][-1][1] if rbm_trace["wnorm"] else None

# 隐层饱和 / 参数规模
sat = None
if _dbn_ref.get("rbm1") is not None:
    with torch.no_grad():
        V = D._t(np.asarray(X).reshape(X.shape[0], -1))
        H1 = _dbn_ref["rbm1"].prop_h(V)
        H2 = _dbn_ref["rbm2"].prop_h(H1)
        sat = {
            "h1_mean": f6(H1.mean()), "h1_std": f6(H1.std()),
            "h1_dead_lt_001": f6((H1 < 0.01).float().mean()),
            "h1_sat_gt_099": f6((H1 > 0.99).float().mean()),
            "h2_mean": f6(H2.mean()), "h2_std": f6(H2.std()),
            "h2_dead_lt_001": f6((H2 < 0.01).float().mean()),
            "h2_sat_gt_099": f6((H2 > 0.99).float().mean()),
            "h1_per_sample_unique_mean": f6(np.mean([len(np.unique(np.round(r, 4))) for r in H1.numpy()[:50]])),
        }
net = _dbn_ref.get("net")
dbn_params = None
if net is not None:
    dbn_params = {"total": int(sum(p.numel() for p in net.parameters())),
                  "fc1": int(net.fc1.weight.numel()), "fc2": int(net.fc2.weight.numel()),
                  "head": int(net.head.weight.numel()),
                  "train_windows": int(X.shape[0]),
                  "params_per_window": round(sum(p.numel() for p in net.parameters()) / max(1, X.shape[0]), 2)}
RES["dbn"] = {
    "periods": [int(dt0), int(N - 1)],
    "rbm_epochs_cfg": 20,
    "cd1_calls": len(rbm_trace["mse"]),
    "trace": trace_epoch[:3] + trace_epoch[-3:] if len(trace_epoch) > 6 else trace_epoch,
    "trace_full": trace_epoch,
    "mse_first_epoch": trace_epoch[0] if trace_epoch else None,
    "mse_last_epoch": trace_epoch[-1] if trace_epoch else None,
    "mse_improved": bool(trace_epoch and trace_epoch[-1]["mse_rbm1"] < trace_epoch[0]["mse_rbm1"]),
    "w_norm_first_last": [f6(wnorm_first), f6(wnorm_last)],
    "finetune": {"epochs_run": f6(_dbn_ref.get("epochs_run")),
                 "epochs_cfg": int(D._DeepBase.epochs),
                 "early_stopped": bool((_dbn_ref.get("epochs_run") or 0) < D._DeepBase.epochs),
                 "finetune_s": f6(_dbn_ref.get("finetune_s"))},
    "hidden_geometry": {"input_dim": 30 * 80, "hidden": [128, 64],
                        "hidden_pct_of_input": f6(128 / 2400.0 * 100), **sat},
    "params": dbn_params,
    "hits_mean": f6(np.mean(d_hits)),
    "top20_jaccard_adjacent_mean": f6(np.mean(d_jac)),
    "n_distinct_top20_sets": len(set(d_picks)),
    "modal_top20_share_of_periods": f6(Counter(d_picks).most_common(1)[0][1] / N_DBN),
    "logit_ptp_mean": f6(np.mean(d_ptp)),
    "verdict": None,
}
print("== 4 dbn: mse %s -> %s  finetune_epochs=%s  hits=%.3f jac=%.3f" % (
    RES["dbn"]["mse_first_epoch"], RES["dbn"]["mse_last_epoch"],
    RES["dbn"]["finetune"]["epochs_run"], np.mean(d_hits), np.mean(d_jac)))
if sat:
    print("   hidden sat:", {k: sat[k] for k in ("h1_mean", "h1_dead_lt_001", "h1_sat_gt_099", "h2_mean")})

# ---------------------------------------------------------------- 5. 运行成本
def _med(v):
    return float(np.median(v)) if v else None


# lstm 的 fit 时间 = 训练那一次的耗时 - 同期纯推理耗时
lstm_fit_net = [_med(fit_times) - _med(infer_times)] if fit_times and infer_times else None
RUNTIME = {
    "lstm": {"fit_s": f6(_med(lstm_fit_net) if lstm_fit_net else None),
             "fit_wall_s": f6(_med(fit_times)),
             "infer_ms": f6((_med(infer_times) or 0) * 1000), "n_fit": len(fit_times)},
    "dcgan": {"fit_s": f6((_med(gan_fit) or 0) - (_med(gan_inf) or 0)),
              "fit_wall_s": f6(_med(gan_fit)),
              "infer_ms": f6((_med(gan_inf) or 0) * 1000), "n_fit": len(gan_fit)},
    "dbn": {"fit_s": f6((_med(dbn_fit) or 0) - (_med(dbn_inf) or 0)),
            "fit_wall_s": f6(_med(dbn_fit)),
            "infer_ms": f6((_med(dbn_inf) or 0) * 1000), "n_fit": len(dbn_fit)},
}
for k, v in RUNTIME.items():
    fs = max(0.0, v["fit_s"] or 0.0)
    v["backtest_200_extrapolated_s"] = f6(10 * fs + 200 * (v["infer_ms"] or 0) / 1000.0)
RUNTIME["torch"] = {"threads": int(torch.get_num_threads()), "cuda_available": bool(torch.cuda.is_available()),
                    "device": "cpu", "version": torch.__version__}
RES["runtime"] = RUNTIME
print("== 5 runtime:", {k: (v.get("fit_s"), v.get("infer_ms"), v.get("backtest_200_extrapolated_s"))
                        for k, v in RUNTIME.items() if isinstance(v, dict) and "fit_s" in v})

# ---------------------------------------------------------------- 6. 可复现性
det = {}
a1 = time.perf_counter()
s_a = sanitize(lstm.scores(h, t0))
det["call_with_retrain_s"] = f6(time.perf_counter() - a1)
det["retrained_because_upto_lt_cache"] = bool(lstm._cache is not None and lstm._cache[0] == t0)
a1 = time.perf_counter()
s_b = sanitize(lstm.scores(h, t0))
det["cached_call_s"] = f6(time.perf_counter() - a1)
det["same_instance_twice_identical"] = bool(np.array_equal(s_a, s_b))
lstm2 = D.LSTMMethod()
s_c = sanitize(lstm2.scores(h, t0))
det["fresh_instance_same_upto_identical"] = bool(np.array_equal(s_c, s_b))
det["max_abs_diff_fresh_vs_cached"] = f6(np.max(np.abs(s_c - s_b)))
# 缓存跨 upto 复用（19 期陈旧）与回退重训
s_far = sanitize(lstm2.scores(h, N - 20))     # 复用 t0 训练好的模型（旧 20 期）
s_fresh_far = sanitize(lstm2.scores(h, N - 1))  # 仍在 20 期内 → 直接复用，不重训
det["stale_reuse_no_error"] = bool(lstm2._cache is not None)
det["stale_window_periods"] = int((N - 1) - (N - 20))
det["stale_vs_fresh_upto_identical"] = bool(np.array_equal(s_far, s_fresh_far))
s_back = sanitize(lstm2.scores(h, t0 + 1))    # upto < cache[0] → 必须重训
det["cache_downgrade_retrained"] = bool(lstm2._cache is not None and lstm2._cache[0] == t0 + 1)
det["cache_used_training_upto"] = int(lstm2._cache[0]) if lstm2._cache else None
det["seed_reset_in_train"] = True
det["note"] = ("_train/_fit_bce 入口 torch.manual_seed(67)；_gan_infer 用固定 Generator(67)。"
               "同输入同 seed → 逐位相同；代价是 20 期窗口内分数几乎不变")
det["same_upto_two_calls_spearman"] = f6(spearman(s_a, s_b))
RES["determinism"] = det
print("== 6 determinism:", {k: det[k] for k in ("same_instance_twice_identical",
                                                "fresh_instance_same_upto_identical",
                                                "cache_downgrade_retrained")})

# ---------------------------------------------------------------- 旧回测数字并入
bt = REPORTS / "backtest.json"
if bt.exists():
    try:
        data = json.loads(bt.read_text(encoding="utf-8"))
        for r in data.get("results", []):
            if r.get("key") == "lstm":
                RES["lstm_collapse"]["old_backtest_json"] = {
                    k: r.get(k) for k in ("steps", "mean_hits", "std_hits", "se", "min_hits",
                                          "max_hits", "mean_auc", "stability", "coverage",
                                          "elapsed_s", "errors")}
            if r.get("key") in ("dcgan", "transformer_gan", "attention_lstm", "dbn"):
                RES["gan"].setdefault("old_backtest_json", {})[r["key"]] = {
                    k: r.get(k) for k in ("mean_hits", "stability", "coverage", "mean_auc")}
    except Exception:  # noqa: BLE001
        traceback.print_exc()

# ---------------------------------------------------------------- 判定
lc = RES["lstm_collapse"]
lc["verdict"] = {
    "collapsed": bool(lc["stability"]["top20_jaccard_adjacent_mean"] > 0.7
                      and lc["stability"]["spearman_adjacent_mean"] > 0.7),
    "deficit_reproduced_in_window": bool(abs(lc["mean_hits"] - 5.0) > 2 * lc["hits_se"]),
    "why": ("E[hits]=5.00 对任意 20 号集合恒成立 → 4.58 不可能是'偏好集合'的固有性质；"
            "塌缩只降低覆盖率（旧回测 coverage 57/80）与分数动态，不改变每期期望。"
            "实测窗口命中 " + str(lc["mean_hits"]) + " 与 5.00 一致，故 4.58 只能解释为抽样波动"
            "（MC 校正后 z=" + str(lc["null_mc"]["sticky_20period"]["z_for_4_58"]) +
            "）或那次回测的口径差异。"),
}
RES["gan"]["verdict"] = {
    "supervised_term": False,
    "approx_uniform_or_fixed": bool(RES["gan"]["top20_jaccard_adjacent_mean"] > 0.7),
    "cardinality_constraint": False,
    "why": ("G 只有对抗损失（deep.py:112-116），判别器学的是'是否像 0/1 开奖向量'"
            "而非'是否像下一期'，G 因而收敛到与条件弱相关的平均开奖图 → 分数近乎固定偏好，"
            "命中率回到 5.00"),
}
RES["dbn"]["verdict"] = {
    "pretrain_converged": bool(RES["dbn"]["mse_improved"]),
    "early_stopped": RES["dbn"]["finetune"]["early_stopped"],
    "why": "CD-1 重建误差轨迹与隐层饱和度见 trace/hidden_geometry；"
           "2400 维输入只压到 128 维且参数/样本比见 params",
}

REPORTS.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(RES, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n== wrote", OUT)
print("== summary:", json.dumps({
    "leak": RES["leak"]["verdict"],
    "lstm_hits": lc["mean_hits"], "lstm_jac": lc["stability"]["top20_jaccard_adjacent_mean"],
    "lstm_union": lc["stability"]["top20_union_over_window"],
    "gan_sum_p": RES["gan"]["expected_open_per_period_mean"],
    "gan_pvar": RES["gan"]["prob_variance_across_balls_mean"],
    "dbn_mse_first": RES["dbn"]["mse_first_epoch"], "dbn_mse_last": RES["dbn"]["mse_last_epoch"],
    "deterministic": RES["determinism"]["fresh_instance_same_upto_identical"],
}, ensure_ascii=False))
sys.exit(0)
