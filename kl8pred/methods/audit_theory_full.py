# -*- coding: utf-8 -*-
"""理论概率族「完整版」：hypergeometric_v2 / naive_bayes_v2。

本模块**不登记**到 core/methods_loader.py（按审计任务要求不改他人文件），
由审计脚本显式 import 触发 @register 后使用。

===================== 与简化版的差别（理论依据） =====================

一、hypergeometric_v2
--------------------
简化版 hypergeometric 用 Binomial(N,0.25) 的**边缘**分布算双侧 p，
再以 0.4/0.6 把"偏高"与"偏低"两个方向加权相加。两个理论问题：

1) 80 个号的计数不是独立的：每期恰好开出 20 个，故
       sum_i c_i = 20N  （硬约束）
   Cov(c_i, c_j) = -N * p(1-p) / (80-1) = -N*0.1875/79 < 0
   即各号计数**负相关**。对每个号独立做二项检验、再把 z 直接相加，等于忽略
   这一约束：条件在 sum c = 20N 下的正确条件期望是
       E[dev_i | sum dev = 0] = dev_i - mean(dev)
   （等相关系数协方差 Σ = σ²[(1-ρ)I + ρJ] 的闭式结果）。本版先做这一中心化。

2) 同一张分数里同时奖励"偏热"和"偏冷"（0.4 正 + 0.6 负）在独立性下不可识别：
   两项方向相反、相互抵消，净效果是一个被削弱的冷号偏好，权重 0.4/0.6 无依据。
   本版只保留**单一方向**（由样本内数据选 hot / cold，样本外不再改）。

「已知已开 k 个号」的条件化：超几何的真正条件分布是
       P(某未开号开出 | 已开 k 个) = (20-k)/(80-k)
   这只在**开奖进行中**成立；预测目标是完整新一期，开奖前没有已知开号，
   因此该条件式不能用于整期预测（`cond_prob_given_drawn` 保留为诊断/接口，
   并给出数值说明）。整期唯一硬约束是 20-of-80，已按上式条件化。

二、naive_bayes_v2
-----------------
简化版用高斯 NB + 写死的 smoothing=1e-3（方差下限），4 个特征里 f10 ⊂ f30、
omission 与 f10 强负相关，等于把同一份"近期频率"信息重复计入 2~3 次，
后验概率系统性夸大；训练样本按 (期×号) 摊平成 8000 条但同期内 20 个正例
互斥，有效样本量≈期数。

本版：
1) 用 **Beta-Binomial 后验均值** E[p|c] = (c+a)/(n+a+b)，(a,b) 由数据用矩估计
   定（ρ = 1/(a+b+1) 由 80 个号计数的过度离散估计），不再写死平滑常数。
2) 只保留两个**非冗余**条件量：近 n 期计数 c、当前遗漏 g（f30 与 f10 共线，剔除）。
3) 两个似然用**幂先验/几何平均**（各取 1/2 次方）合成，显式抵消双重计数：
       score = 0.5*log(p1/0.25) + 0.5*log(p2/0.25)
   其中 p1 为 Beta-Binomial 后验预测，p2 为遗漏桶的经验风险率（同样 Beta 收缩）。

三、样本内选参 / 样本外验证严格分离
----------------------------------
`select_hypergeometric` / `select_naive_bayes` 只在 [in_end-steps, in_end) 上选
window/direction，结果冻结进 report/_audit_theory_params.json；验证回测只在
最后 200 期跑，两段不重叠。方法内部只读 hist.mask[:upto]。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, register

_P0 = DRAW_SIZE / NUM_BALLS          # 0.25
_VAR1 = _P0 * (1.0 - _P0)            # 单期单号方差 0.1875
_PARAMS_FILE = Path(__file__).resolve().parents[2] / "report" / "_audit_theory_params.json"


def _frozen() -> dict:
    """样本内选出的冻结参数；文件缺失时退回理论默认值。"""
    base = {"hypergeometric_v2": {"window": 30, "direction": -1.0},
            "naive_bayes_v2": {"window": 10}}
    try:
        if _PARAMS_FILE.exists():
            got = json.loads(_PARAMS_FILE.read_text(encoding="utf-8"))
            for k, v in got.items():
                if k in base and isinstance(v, dict):
                    base[k].update({kk: vv for kk, vv in v.items() if kk in base[k]})
    except Exception:  # noqa: BLE001 - 参数文件损坏时不影响可用性
        pass
    return base


FROZEN = _frozen()


def _mask(hist, upto: int) -> np.ndarray:
    upto = max(0, min(int(upto), hist.n))
    return np.asarray(hist.mask[:upto], dtype=np.float64)


def _mom_ab(counts: np.ndarray, n: int) -> tuple[float, float]:
    """Beta-Binomial 的 (a,b) 矩估计。

    对 Binomial(n,p)、p~Beta(a,b)：Var(c) = n·μ(1-μ)·[1+(n-1)ρ]，ρ = 1/(a+b+1)。
    由观测计数向量的均值/方差反解 μ、ρ；ρ→0 时 a+b→∞（无收缩，H0 下的正解）。
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.size < 2 or n <= 0:
        return 1e-6, 1e-6
    mu = float(np.clip(counts.mean() / n, 1e-3, 1.0 - 1e-3))
    v = float(counts.var(ddof=1))
    rho = (v / max(n * mu * (1.0 - mu), 1e-12) - 1.0) / max(n - 1, 1)
    rho = float(np.clip(rho, 1e-9, 0.5))
    s = 1.0 / rho - 1.0
    return float(np.clip(mu * s, 1e-6, 1e6)), float(np.clip((1.0 - mu) * s, 1e-6, 1e6))


# ---------------------------------------------------------------------------
# 1) 超几何 v2：20-of-80 约束条件化 + 单方向
# ---------------------------------------------------------------------------
@register
class HypergeometricV2(Method):
    """超几何分布分析法 v2。

    分数 = direction * [ (c - n·0.25)/sqrt(n·0.1875) 去均值 ]：
    标准差用精确二项方差，去均值即条件在「每期恰开 20/80」上的条件期望
    （等价于等相关协方差下的 Σ⁻¹ 白化）；方向与窗口由样本内选定并冻结。
    """
    key = "hypergeometric_v2"
    name = "超几何分布分析法 v2（约束条件化）"
    family = "statistical"
    paper = "20-of-80 计数和约束下的条件 z（去均值白化）+ 单方向，窗口样本内冻结"
    cost = "low"

    def __init__(self, **params):
        super().__init__(**params)
        fz = FROZEN.get(self.key, {})
        self.window = int(self.params.get("window", fz.get("window", 30)))
        self.direction = float(self.params.get("direction", fz.get("direction", -1.0)))

    @staticmethod
    def cond_prob_given_drawn(k_drawn: int) -> float:
        """开奖进行中的真超几何条件概率：已开 k 个（均未含目标号）后未开号开出率。

        整期预测不可用（开奖前 k=0，退化为 0.25），仅作接口/诊断。
        """
        k = int(np.clip(k_drawn, 0, DRAW_SIZE - 1))
        return (DRAW_SIZE - k) / (NUM_BALLS - k)

    def scores(self, hist, upto: int) -> np.ndarray:
        if upto < 60:
            return np.zeros(NUM_BALLS)
        n = int(np.clip(self.window, 5, upto))
        M = _mask(hist, upto)[-n:]
        c = M.sum(axis=0)
        z = (c - n * _P0) / np.sqrt(n * _VAR1)
        z = z - z.mean()                    # 条件在 sum c = 20n
        return self.direction * z


# ---------------------------------------------------------------------------
# 2) 朴素贝叶斯 v2：Beta-Binomial 后验 + 幂先验去双重计数
# ---------------------------------------------------------------------------
@register
class NaiveBayesV2(Method):
    """朴素贝叶斯分析法 v2（Beta-Binomial 经验贝叶斯）。

    两个非冗余条件量：近 n 期计数 c、当前遗漏 g。
      p1 = E[p|c]  = (c+a)/(n+a+b)                    （Beta-Binomial 后验均值）
      p2 = P(开|g) = (hits_g+a)/(trials_g+a+b)         （遗漏桶风险率，同样收缩）
      score = 0.5*log(p1/0.25) + 0.5*log(p2/0.25)      （幂先验，抵消双重计数）
    (a,b) 由数据矩估计；n 由样本内选定并冻结；风险率只用最近 `hazard_window` 期。
    """
    key = "naive_bayes_v2"
    name = "朴素贝叶斯分析法 v2（Beta-Binomial）"
    family = "statistical"
    paper = "Beta-Binomial 经验贝叶斯后验均值 + 遗漏风险率，几何平均去双重计数"
    cost = "low"

    def __init__(self, **params):
        super().__init__(**params)
        fz = FROZEN.get(self.key, {})
        self.window = int(self.params.get("window", fz.get("window", 10)))
        self.hazard_window = int(self.params.get("hazard_window", 600))

    def scores(self, hist, upto: int) -> np.ndarray:
        if upto < 60:
            return np.zeros(NUM_BALLS)
        n = int(np.clip(self.window, 5, upto))
        M = _mask(hist, upto)
        T = M.shape[0]

        # --- p1: Beta-Binomial 后验均值 ---
        c = M[-n:].sum(axis=0)
        a, b = _mom_ab(c, n)
        p1 = (c + a) / (n + a + b)

        # --- 遗漏状态与经验风险率（只用最近 hazard_window 期） ---
        lo = max(0, T - self.hazard_window)
        Ms = M[lo:]
        Ts = Ms.shape[0]
        idx = np.where(Ms > 0, np.arange(Ts, dtype=np.float64)[:, None], -1.0)
        last = np.maximum.accumulate(idx, axis=0)            # 最近一次开出（含当期）
        last_before = np.vstack([np.full((1, NUM_BALLS), -1.0), last[:-1]])
        gb = np.maximum(np.arange(Ts, dtype=np.float64)[:, None] - 1.0 - last_before, 0.0)
        gmax = int(min(gb.max(), 60.0)) + 1
        gi = np.clip(gb, 0, gmax - 1).astype(np.int64).ravel()
        trials = np.bincount(gi, minlength=gmax).astype(np.float64)
        hits = np.bincount(gi, weights=Ms.ravel(), minlength=gmax).astype(np.float64)
        p2_tab = (hits + a) / (trials + a + b)

        g_now = np.clip(T - 1.0 - last[-1], 0.0, gmax - 1).astype(np.int64)
        p2 = p2_tab[g_now]

        lp = (0.5 * np.log(np.maximum(p1, 1e-9) / _P0)
              + 0.5 * np.log(np.maximum(p2, 1e-9) / _P0))
        return lp - lp.mean()                                # 同一 20-of-80 约束


# ---------------------------------------------------------------------------
# 样本内选参（只允许看 [in_end-steps, in_end)）
# ---------------------------------------------------------------------------
def select_hypergeometric(hist, in_end: int, steps: int = 200) -> tuple[dict, list[dict]]:
    from ..core.evaluate import backtest
    sub = hist.slice_until(int(in_end))
    rows = []
    for w in (10, 20, 30, 50, 80, 120, 200):
        for d in (1.0, -1.0):
            m = HypergeometricV2(window=w, direction=d)
            r = backtest(m, sub, steps=steps, k=DRAW_SIZE)
            s = r.summary()
            rows.append({"window": w, "direction": int(d),
                         "mean_hits": s.get("mean_hits"), "auc": s.get("mean_auc"),
                         "stability": s.get("stability"), "errors": len(r.errors)})
    best = max(rows, key=lambda x: (x.get("mean_hits") or 0.0, x.get("auc") or 0.0))
    return {"window": best["window"], "direction": best["direction"]}, rows


def select_naive_bayes(hist, in_end: int, steps: int = 200) -> tuple[dict, list[dict]]:
    from ..core.evaluate import backtest
    sub = hist.slice_until(int(in_end))
    rows = []
    for w in (5, 10, 20, 30, 50):
        m = NaiveBayesV2(window=w)
        r = backtest(m, sub, steps=steps, k=DRAW_SIZE)
        s = r.summary()
        rows.append({"window": w, "mean_hits": s.get("mean_hits"),
                     "auc": s.get("mean_auc"), "stability": s.get("stability"),
                     "errors": len(r.errors)})
    best = max(rows, key=lambda x: (x.get("mean_hits") or 0.0, x.get("auc") or 0.0))
    return {"window": best["window"]}, rows

