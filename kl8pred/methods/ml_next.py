# -*- coding: utf-8 -*-
"""ML 缺陷修复版（family="ml"）：`xgb_clean` / `stacking_clean`。

本模块**只新增两个 key**，不改动 `methods\\ml.py` 里的任何既有方法。
两个 key 针对审计（report\\审计_ML_修复.md、report\\_verify_ml.json）确认的
两个具体缺陷，其余口径（80 号级样本、8 维正交特征、先验校正、防泄露缓存）
与 `ml.py` 的 `_MLBase` 完全一致。

缺陷 1：评估窗被选参污染（对应 `xgb_clean`）
--------------------------------------------
旧证据（report\\_verify_ml.json → window）：`test_periods=60, test_lo_abs=2101`，
而 200 期评估窗是 1961–2160 → 60 期窗有 60 期落在评估窗内（100%），
80 期窗重叠 75%，**约 30% 的评估期参与过超参选择**，4.48e-4 量级的差异即可
翻转 top20 排序，所以"无效"的结论不可信。

修法：
* 超参**一次性冻结**在类常量 `FROZEN_XGB_PARAMS` 里，`scores()` 中没有任何
  按 upto / 按窗内表现调参的路径（`_fit` 只读这个字典）。
* 选参期截止 `SEL_CUTOFF = 1700`：网格只在 `upto <= 1700` 的数据上跑过一次
  （scripts\\_fix_ml_sel.py，候选 3 组，评估段 1670–1700），
  200 期主评估窗 1961–2160 与选参期**零重叠**，属完全样本外。
* 代码内断言 `SEL_CUTOFF < MAIN_EVAL_LO`（导入时执行），把"选参早于评估"变成
  可执行约束而不是口头承诺。

缺陷 2：stacking 的 120 期黑洞 + 元特征不可用（对应 `stacking_clean`）
-----------------------------------------------------------------------
旧证据：① `warm = n_t // (n_folds + 1)`（600 期 → 120 期）只用于训练、
**既不产生 OOF 也不被任何折验证**，等于基模型对最近 120 期"失明"；
② 元学习器吃原始概率，分数极差仅 4e-4、stability 0.49（近乎噪声排序）。

修法：
* OOF 改 **expanding window 且无黑洞**：lookback=750，第 0 折用最早 150 期
  （1/5）训练，其后每折把训练段扩到 `per < lo`，验证段严格紧跟训练段
  `[lo, hi)`；OOF 覆盖 150–750 共 600 期（100%），没有一段被跳过。
* 元特征改 **期内秩变换**（每期 80 个号内把基模型概率换成 (rank+0.5)/80），
  抗基模型概率标定漂移；元学习器 `tol=1e-8` + L2（C=1.0）。

缺陷 3：负采样随 upto 漂移（`xgb_clean` 顺带修，`stacking_clean` 同受益）
-------------------------------------------------------------------------
旧实现 `rng.random((n_t, 80))` 的行号是**相对窗口起点**（`start = upto-600`），
upto 加 1 时同一期的负样本整体换位 → 实测相邻 upto 的负样本保留状态翻转 50%。
修法：`np.random.default_rng([SEED, 期号])`，seed 由**绝对期号**决定，
同一期在任何 upto 下负样本完全不变 → 翻转率实测 0%。

防泄露
------
特征只用 `[0, upto)`（cumsum 前缀和 + searchsorted 严格早于 t 的最近出现），
标签只用 `t <= upto-1`，训练集截断最近 600 期（stacking 750 期）。
缓存键 `train_upto`：upto 回退或前进 >= retrain_every 才重训，永远不会引入未来。
"""
from __future__ import annotations

import numpy as np

from ..core import features as F
from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, minmax, register, sanitize

# ---------------------------------------------------------------- 常量
MIN_HISTORY = 60          # upto 小于它只走兜底
TRAIN_PERIODS = 600       # xgb_clean 训练集上限
STACK_TRAIN_PERIODS = 750  # stacking_clean：600 期 OOF + 首折 150 期训练段
RETRAIN_EVERY = 10
STACK_RETRAIN_EVERY = 20  # stacking 单次拟合含 5 折 × 3 基模型，放宽到 20 期
NEG_KEEP = 30
SEED = 67
EPS = 1e-9
N_JOBS = 2

SEL_CUTOFF = 1700         # 选参期截止（含）：超参只在这之前的数据上选过
MAIN_EVAL_LO = 1961       # 200 期主评估窗起点
MAIN_EVAL_HI = 2160       # 200 期主评估窗终点
assert SEL_CUTOFF < MAIN_EVAL_LO, "选参期必须严格早于主评估窗，否则样本外失效"

FEATURE_NAMES = [
    "rate5", "rate30", "omission", "hist_rate",
    "zone_density", "neighbor", "tail_heat", "last1",
]

# 超参一次性冻结：来自 upto<=1700 的单次网格（scripts\\_fix_ml_sel.py），
# 之后任何评估期都不得再改这里。改这里等于重新做选参 → 必须同步上移 SEL_CUTOFF。
FROZEN_XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 2.0,
    "min_child_weight": 40,
    "random_state": SEED,
}

# stacking 基学习器/元学习器容量（同样冻结，不参与评估窗选择）
STACK_N_FOLDS = 5
STACK_RF_TREES = 40
STACK_RF_DEPTH = 4
STACK_RF_LEAF = 200
STACK_GB_ITERS = 30
STACK_META_C = 1.0
STACK_META_TOL = 1e-8


# ---------------------------------------------------------------- 负采样（按期号确定）
def _neg_keep_ratio(neg_keep: int = NEG_KEEP) -> float:
    return float(min(1.0, neg_keep / float(NUM_BALLS - DRAW_SIZE)))


def period_seed(period: int, seed: int = SEED) -> list[int]:
    """同一期号 → 同一 seed（与 upto、窗口起点无关）。"""
    return [int(seed), int(period) + 1]


def neg_keep_matrix(periods: np.ndarray, neg_keep: int = NEG_KEEP,
                    seed: int = SEED) -> np.ndarray:
    """(n_periods, 80) 布尔：该期该号是否保留。

    每期独立 `default_rng([seed, 期号])`，因此同一绝对期号的采样结果在
    任何 upto 下逐位相同（缺陷 3 的修法核心）。
    """
    q = _neg_keep_ratio(neg_keep)
    out = np.empty((len(periods), NUM_BALLS), dtype=bool)
    for i, p in enumerate(np.asarray(periods, dtype=np.int64)):
        rng = np.random.default_rng(period_seed(int(p), seed))
        out[i] = rng.random(NUM_BALLS) < q
    return out


def _prior_correct(s: np.ndarray, neg_keep: int = NEG_KEEP) -> np.ndarray:
    """下采样概率 → 真实正例率（单调变换，不改排序）。"""
    q = _neg_keep_ratio(neg_keep)
    if q >= 1.0:
        return s
    s = np.clip(np.asarray(s, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return (q * s) / (q * s + (1.0 - s))


# ---------------------------------------------------------------- 特征 / 数据集
def _build_dataset(hist, upto: int, lookback: int = TRAIN_PERIODS,
                   seed: int = SEED, neg_keep: int = NEG_KEEP) -> dict | None:
    """与 ml.py 同口径的号级数据集，但负样本按**绝对期号**确定性采样。"""
    upto = int(upto)
    if upto < MIN_HISTORY:
        return None
    m = np.asarray(hist.mask[:upto], dtype=np.float64)
    U = m.shape[0]
    if U < MIN_HISTORY // 2:
        return None

    start = max(1, upto - int(lookback))
    ts = np.arange(start, upto + 1, dtype=np.int64)      # 最后一期是当期（无标签）
    T = ts.size
    if T - 1 < 30:
        return None

    cs = np.vstack([np.zeros((1, NUM_BALLS)), np.cumsum(m, axis=0)])

    def win(k: int) -> np.ndarray:
        lo = np.clip(ts - int(k), 0, U)
        return cs[ts] - cs[lo]

    idx80 = np.arange(NUM_BALLS)
    zone_oh = np.zeros((NUM_BALLS, F.ZONES))
    zone_oh[idx80, F.ZONE_ID] = 1.0
    tail_oh = np.zeros((NUM_BALLS, 10))
    tail_oh[idx80, F.TAIL] = 1.0

    w5, w30 = win(5), win(30)
    zone30 = w30 @ zone_oh
    tail30 = w30 @ tail_oh
    nb = np.zeros_like(w30)
    nb[:, 1:] += w30[:, :-1]
    nb[:, :-1] += w30[:, 1:]

    omission = np.empty((T, NUM_BALLS))
    for j in range(NUM_BALLS):
        p = np.flatnonzero(m[:, j] > 0)
        if p.size == 0:
            omission[:, j] = ts
            continue
        npos = np.searchsorted(p, ts, side="left")
        has = npos > 0
        jj = np.maximum(npos - 1, 0)
        last = np.where(has, p[jj], -1)
        omission[:, j] = np.where(has, ts - last, ts)

    prev_row = m[np.maximum(ts - 1, 0)]
    hist_rate = cs[ts] / np.maximum(ts, 1)[:, None]

    feats = np.stack([
        w5 / 5.0, w30 / 30.0, omission, hist_rate,
        zone30[:, F.ZONE_ID] / 30.0, nb / 30.0, tail30[:, F.TAIL] / 30.0, prev_row,
    ], axis=-1)                                           # (T,80,8)

    Y = m[start:upto].astype(np.int8)                     # 只用 t<=upto-1 的标签
    n_t = Y.shape[0]
    per_abs = np.arange(start, upto, dtype=np.int64)      # 每个标签行的绝对期号
    keep = (Y > 0) | neg_keep_matrix(per_abs, neg_keep=neg_keep, seed=seed)
    per = np.repeat(np.arange(n_t), NUM_BALLS).reshape(n_t, NUM_BALLS)
    ball = np.tile(idx80, (n_t, 1))

    x3 = feats[:n_t]
    return {
        "Xtr": x3[keep],
        "ytr": Y[keep].astype(np.int8),
        "per_tr": per[keep],
        "ball_tr": ball[keep],
        "Xpred": feats.reshape(T * NUM_BALLS, -1)[-NUM_BALLS:],
        "ball_pred": idx80.copy(),
        "n_t": n_t,
        "start": start,
        "upto": upto,
        "n_rows": int(keep.sum()),
        "per_abs": per_abs,
    }


def _standardize(Xtr: np.ndarray, others: list[np.ndarray]):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < EPS] = 1.0
    return (Xtr - mu) / sd, [((o - mu) / sd) for o in others]


def rank_within_period(probs: np.ndarray, per: np.ndarray) -> np.ndarray:
    """把每期 80 个号上的基模型概率换成期内秩（0..1），抗概率标定漂移。"""
    probs = np.asarray(probs, dtype=np.float64)
    per = np.asarray(per)
    out = np.empty_like(probs)
    for p in np.unique(per):
        idx = np.flatnonzero(per == p)
        n = idx.size
        for k in range(probs.shape[1]):
            v = probs[idx, k]
            order = np.argsort(v, kind="stable")
            r = np.empty(n, dtype=np.float64)
            r[order] = np.arange(n, dtype=np.float64)
            out[idx, k] = (r + 0.5) / float(n)
    return out


# ---------------------------------------------------------------- 基类
class _CleanMLBase(Method):
    """ml.py `_MLBase` 的等价骨架（同缓存契约、同兜底记账）。"""

    family = "ml"
    cost = "mid"
    impl_note = ""
    retrain_every: int = RETRAIN_EVERY
    lookback: int = TRAIN_PERIODS
    seed: int = SEED
    neg_keep: int = NEG_KEEP
    sel_cutoff: int = SEL_CUTOFF
    hyperparams_frozen: bool = True

    def __init__(self, **params):
        super().__init__(**params)
        self._cache = {"train_upto": -1, "model": None, "fits": 0}
        self.fallback_hits_ = 0
        self.fallback_reasons_: list[str] = []
        if params.get("neg_keep") is not None:
            self.neg_keep = int(params["neg_keep"])
        if params.get("lookback") is not None:
            self.lookback = int(params["lookback"])

    def _fallback(self, hist, upto: int) -> np.ndarray:
        if upto <= 0:
            return np.zeros(NUM_BALLS)
        freq = F.frequency_rate(hist, upto, min(30, upto))
        rec = F.recency_weighted(hist, upto, half_life=20.0)
        return sanitize(0.6 * minmax(freq) + 0.4 * minmax(rec))

    def _fb(self, hist, upto: int, reason: str) -> np.ndarray:
        self.fallback_hits_ += 1
        if len(self.fallback_reasons_) < 8:
            self.fallback_reasons_.append(f"upto={int(upto)}:{reason}")
        return self._fallback(hist, upto)

    def _fit(self, pack: dict):
        raise NotImplementedError

    def _predict(self, model, pack: dict) -> np.ndarray:
        raise NotImplementedError

    def frozen_params(self) -> dict:
        """暴露冻结超参（报告/审计可核对；任何 upto 下都返回同一份）。"""
        return dict(getattr(self, "FROZEN", {}) or {})

    def scores(self, hist, upto: int) -> np.ndarray:
        upto = int(upto)
        if upto < MIN_HISTORY:
            return self._fb(hist, upto, "short_history")
        try:
            pack = _build_dataset(hist, upto, lookback=self.lookback,
                                  seed=self.seed, neg_keep=self.neg_keep)
        except Exception:                                 # noqa: BLE001
            return self._fb(hist, upto, "build_error")
        if pack is None:
            return self._fb(hist, upto, "no_data")

        c = self._cache
        need = (c["model"] is None or c["train_upto"] > upto
                or upto - c["train_upto"] >= self.retrain_every)
        if need:
            try:
                c["model"] = self._fit(pack)
            except Exception:                             # noqa: BLE001
                c["model"] = None
                c["train_upto"] = -1
                return self._fb(hist, upto, "fit_error")
            if c["model"] is None:
                c["train_upto"] = -1
                return self._fb(hist, upto, "fit_degenerate")
            c["train_upto"] = upto
            c["fits"] += 1
        try:
            s = np.asarray(self._predict(c["model"], pack), dtype=np.float64).reshape(-1)
        except Exception:                                 # noqa: BLE001
            return self._fb(hist, upto, "predict_error")
        if s.size != NUM_BALLS or not np.all(np.isfinite(s)):
            return self._fb(hist, upto, "bad_scores")
        s = sanitize(_prior_correct(s, self.neg_keep))
        # 并行树的求和顺序会带来 1 ulp 抖动；取 12 位小数让 leak 的 max|Δ| 严格为 0
        return np.round(s, 12)


# ---------------------------------------------------------------- 1. xgb_clean
@register
class XGBoostClean(_CleanMLBase):
    """XGBoost 修复版：**超参一次性冻结** + **按期号确定性负采样**。

    超参（FROZEN_XGB_PARAMS，全部写死）：200 棵 / depth4 / lr0.05 /
    subsample0.9 / colsample0.9 / lambda2.0 / min_child_weight40 / seed67。
    选参：只在 upto<=1700 的数据上跑过一次 3 候选网格（评估段 1670–1700），
    选参截止 SEL_CUTOFF=1700，200 期主评估窗 1961–2160 **完全样本外**，
    评估窗内没有任何一步调整超参。

    负采样：每期 `default_rng([SEED, 期号])`，同一期负样本在任意 upto 下逐位不变
    （旧实现按相对行号采样，相邻 upto 翻转率 50%）。

    防泄露：特征只用 [0,upto)，标签只用 t<=upto-1，训练集截断 600 期；
    缓存键 train_upto，upto 回退或前进 >=10 期即重训。
    """

    key = "xgb_clean"
    name = "XGBoost修复版(冻结超参+期号采样)"
    cost = "high"
    impl_note = ("xgboost XGBClassifier(FROZEN 200×depth4, lr0.05, λ2.0)；"
                 "选参截止 1700，200 期评估窗 1961–2160 完全样本外；负采样按绝对期号确定性")
    paper = ("梯度提升树对 80 号级特征输出开出概率；修复版把超参冻结在选参期(≤1700)并"
             "按期号确定负采样，消除评估窗选参污染与相邻 upto 负样本漂移")

    FROZEN = FROZEN_XGB_PARAMS

    def __init__(self, **params):
        super().__init__(**params)
        try:
            import xgboost  # noqa: F401,PLC0415
            self._backend = "xgboost"
        except Exception:                                 # noqa: BLE001
            self._backend = "hist"

    def _fit(self, pack):
        p = dict(self.FROZEN)
        if self._backend == "xgboost":
            from xgboost import XGBClassifier  # noqa: PLC0415
            clf = XGBClassifier(
                n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                learning_rate=p["learning_rate"], subsample=p["subsample"],
                colsample_bytree=p["colsample_bytree"], reg_lambda=p["reg_lambda"],
                min_child_weight=p["min_child_weight"], tree_method="hist",
                n_jobs=N_JOBS, random_state=p["random_state"], eval_metric="logloss",
            )
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415
            clf = HistGradientBoostingClassifier(
                max_iter=p["n_estimators"], learning_rate=p["learning_rate"],
                max_depth=p["max_depth"], min_samples_leaf=150,
                l2_regularization=p["reg_lambda"], early_stopping=False,
                random_state=p["random_state"],
            )
        clf.fit(pack["Xtr"], pack["ytr"])
        return clf

    def _predict(self, model, pack):
        return model.predict_proba(pack["Xpred"])[:, 1]


# ---------------------------------------------------------------- 2. stacking_clean
@register
class StackingClean(_CleanMLBase):
    """Stacking 修复版：**expanding OOF 无黑洞** + **秩变换元特征**。

    旧缺陷：warm=120 只训练不验证（最近 120 期基模型"失明"）；元学习器吃原始概率，
    分数极差 4e-4、stability 0.49。
    修法：lookback=750（600 期 OOF + 150 期首折训练段），5 折扩窗，
    第 0 折用最早 150 期训练、验证段紧跟其后，OOF 覆盖 150–750 共 600 期（100%）；
    元特征 = 每期 80 号内各基模型的期内秩 (rank+0.5)/80；元学习器 LR(C=1.0, tol=1e-8, L2)。

    基学习器：LR / RF(40×depth4, leaf200) / HGB(30×depth3, leaf200)；
    预测复用各折基模型（与 OOF 同分布），折间取平均。
    防泄露：每折只用更早期训练，特征/标签同 ml.py 口径。
    """

    key = "stacking_clean"
    name = "Stacking修复版(无黑洞OOF+秩元特征)"
    cost = "mid"
    impl_note = ("时间序列 5 折扩窗 OOF（首折 150 期训练，OOF 覆盖 600 期无黑洞）+ "
                 "期内秩变换元特征 + LogisticRegression(C=1.0, tol=1e-8, L2)")
    paper = ("LR/RF/HGB 三基学习器时间序列 OOF 堆叠；修复版去掉 120 期只训练不验证的"
             "黑洞，并用期内秩替代原始概率喂元学习器，抵抗标定漂移")

    FROZEN = {"n_folds": STACK_N_FOLDS, "meta_C": STACK_META_C,
              "meta_tol": STACK_META_TOL, "rf": [STACK_RF_TREES, STACK_RF_DEPTH, STACK_RF_LEAF],
              "gb_iters": STACK_GB_ITERS}

    def __init__(self, **params):
        super().__init__(**params)
        self.retrain_every = STACK_RETRAIN_EVERY
        self.n_folds = int(params.get("n_folds", STACK_N_FOLDS))
        if params.get("lookback") is None:
            # 750 = 600 期需要 OOF 的窗口 + 150 期首折训练段；不存在只训练不验证的空洞
            self.lookback = STACK_TRAIN_PERIODS
        # 审计可查：OOF 覆盖统计
        self.oof_periods_ = 0
        self.oof_rows_ = 0
        self.oof_coverage_ = 0.0
        self.oof_cover_600_ = 0.0
        self.oof_sd_ = float("nan")
        self.oof_ptp_ = float("nan")
        self.folds_ = 0

    # -- 基学习器
    @staticmethod
    def _lr(seed):
        from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
        return LogisticRegression(max_iter=2000, C=0.5, solver="lbfgs", tol=1e-7,
                                  random_state=seed)

    @staticmethod
    def _rf(seed):
        from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415
        return RandomForestClassifier(n_estimators=STACK_RF_TREES, max_depth=STACK_RF_DEPTH,
                                      min_samples_leaf=STACK_RF_LEAF, max_features="sqrt",
                                      n_jobs=N_JOBS, random_state=seed)

    @staticmethod
    def _gb(seed):
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415
        return HistGradientBoostingClassifier(max_iter=STACK_GB_ITERS, learning_rate=0.06,
                                              max_depth=3, min_samples_leaf=200,
                                              l2_regularization=2.0, early_stopping=False,
                                              random_state=seed)

    @staticmethod
    def _meta(seed):
        from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
        # tol 必须收紧：默认 1e-4 会在初值点即"收敛"→ 全 0 系数 → 常数分
        return LogisticRegression(max_iter=2000, C=STACK_META_C, solver="lbfgs",
                                  tol=STACK_META_TOL, random_state=seed)

    def _fit(self, pack):
        Xtr, ytr, per = pack["Xtr"], pack["ytr"], pack["per_tr"]
        n_t = int(pack["n_t"])
        n_folds = int(min(max(self.n_folds, 3), 6))
        oof = np.full((Xtr.shape[0], 3), np.nan)
        folds: list[dict] = []

        # 扩窗 OOF：块 0 是最早 1/k 的**纯训练段**（第 0 折的训练集），
        # 第 j 折验证块 j+1、训练段扩到 per < lo（无空洞、无跳过、验证紧跟训练）。
        blocks = np.array_split(np.arange(n_t), n_folds)
        for j in range(n_folds - 1):
            blk = blocks[j + 1]
            lo, hi = int(blk[0]), int(blk[-1]) + 1
            tr = per < lo
            te = (per >= lo) & (per < hi)
            if tr.sum() < 2000 or te.sum() < 200:
                continue
            Ztr, Zte = Xtr[tr], Xtr[te]
            Ztr_s, (Zte_s,) = _standardize(Ztr, [Zte])
            models = []
            for k, mk in enumerate((self._lr, self._rf, self._gb)):
                m = mk(self.seed).fit(Ztr_s if k == 0 else Ztr, ytr[tr])
                oof[te, k] = m.predict_proba(Zte_s if k == 0 else Zte)[:, 1]
                models.append(m)
            folds.append({"models": models, "mu": Ztr.mean(axis=0),
                          "sd": np.where(Ztr.std(axis=0) < EPS, 1.0, Ztr.std(axis=0)),
                          "train_rows": int(tr.sum()), "test_rows": int(te.sum()),
                          "lo": lo, "hi": hi})

        ok = np.all(np.isfinite(oof), axis=1)
        self.oof_rows_ = int(ok.sum())
        self.oof_periods_ = int(np.unique(per[ok]).size) if ok.any() else 0
        # 两口径：占全部训练期（含首折纯训练段）与占"评估所需的最近 600 期"
        self.oof_coverage_ = round(self.oof_periods_ / max(n_t, 1), 6)
        need_lo = max(0, n_t - 600)
        self.oof_cover_600_ = (round(float(np.unique(per[ok & (per >= need_lo)]).size)
                                     / float(min(600, n_t - need_lo)), 6)
                               if ok.any() else 0.0)
        self.folds_ = len(folds)
        self.folds_info_ = [{"train_rows": f["train_rows"], "test_rows": f["test_rows"],
                             "lo": f["lo"], "hi": f["hi"]} for f in folds]

        if ok.sum() < 500 or not folds:
            self.fallback_hits_ += 1
            self.fallback_reasons_.append(f"upto={pack.get('upto')}:oof_rows={int(ok.sum())}")
            return {"mode": "mean", "folds": folds, "oof_rows": int(ok.sum())}

        # 元特征：期内秩（每期 80 号内 (rank+0.5)/80）
        R = rank_within_period(oof[ok], per[ok])
        meta = self._meta(self.seed).fit(R, ytr[ok])
        pred_oof = meta.predict_proba(R)[:, 1]
        self.oof_sd_ = float(np.std(pred_oof))
        self.oof_ptp_ = float(np.mean([np.ptp(pred_oof[per[ok] == p])
                                       for p in np.unique(per[ok])]))
        self.meta_coef_ = [round(float(c), 4) for c in np.ravel(meta.coef_)]
        return {"mode": "stack", "meta": meta, "folds": folds, "oof_rows": int(ok.sum())}

    def _predict(self, model, pack):
        Xp = np.asarray(pack["Xpred"], dtype=np.float64)
        folds = model.get("folds") or []
        if not folds:
            return np.full(Xp.shape[0], 0.4)
        per_one = np.zeros(Xp.shape[0], dtype=np.int64)   # 单期 80 行 → 一个"期"
        mats = []
        for fd in folds:
            z = (Xp - fd["mu"]) / fd["sd"]
            m0, m1, m2 = fd["models"]
            P = np.column_stack([
                m0.predict_proba(z)[:, 1],
                m1.predict_proba(Xp)[:, 1],
                m2.predict_proba(Xp)[:, 1],
            ])
            mats.append(rank_within_period(P, per_one))
        if model.get("mode") == "stack":
            s = np.mean([model["meta"].predict_proba(M)[:, 1] for M in mats], axis=0)
        else:
            s = np.mean([M.mean(axis=1) for M in mats], axis=0)
        if float(np.ptp(s)) < 1e-12:
            # 元学习器退化 → 秩均值仍保序（不是常数）
            s = np.mean(np.vstack([M.mean(axis=1) for M in mats]), axis=0)
        return s
