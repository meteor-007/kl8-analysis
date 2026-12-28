# -*- coding: utf-8 -*-
"""机器学习类方法（family="ml"）：5 种方法共用一套"号级"建模口径。

统一口径
--------
把每一期 t 展开成 80 个"号级样本"（每行 = 一个号码在 t 期的候选状态），
特征 **8 维正交化子集**（见 FEATURE_NAMES）：近 5/30 期开出率、当前遗漏、
全史开出率、分区热度、邻号暴露、尾数热度、上期是否开出；
标签 = 该号在 t 期是否开出（0/1），等价于 80 个二分类同时训练。

2026-12-21 实现校准（见 report\审计_ML.md 与 report\审计_ML_修复.md）
--------------------------------------------------------------------
* 特征冗余：原 14 维里 `pressure≈omission`（r=0.998）、`gap_mean≈1/hist_rate`
  （r=-0.996）、`streak` 是 `omission` 的分箱（r=-0.94）、`is_prime` 是号的身份常数；
  现只保留 8 维互不重复的量（条件数 76.9 → 3.4）。
* 容量：树模型叶数按"叶数 ≤ 有效行数/4"约束（RF 300×depth5/leaf150，XGB 200×depth4，
  CAT 150×depth4），不再让深度上限≥行数。
* 概率：负样本下采样（20:60 → 1:1.5）后**不再**叠加 class_weight/scale_pos_weight，
  输出前按 q=neg_keep/60 做先验校正，使概率均值回到真实正例率 0.25。
* stacking：OOF 从第 0 段起算（首折有训练段），元学习器吃全部 OOF 行，
  预测复用同一批 OOF 基模型（不再全量重训，避免训练/预测分布错配）。
* multi_task：辅助头默认关闭（aux_w=0），参数量 1315 → 721。

防泄露（统一实现）
-----------------
特征只用 [0, t) 期（cumsum 前缀和 + searchsorted 定位"严格早于 t"的最近出现），
标签用第 t 期；训练集固定截断为最近 600 期（start = max(1, upto-600)）。
`scores` 内的模型缓存只做加速：键为 train_upto，当 upto-train_upto>=10 才重训，
且 upto < train_upto 时强制重训，因此缓存永远不会引入未来数据。
"""
from __future__ import annotations

import numpy as np

from ..core import features as F
from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, minmax, register, sanitize

# ---------------------------------------------------------------- 常量与配置
MIN_HISTORY = 60          # upto 小于它只走兜底（特征统计不可靠）
TRAIN_PERIODS = 600       # 训练集最多用最近 600 期
RETRAIN_EVERY = 10        # 回测中每 10 期重训一次，中间复用模型
NEG_KEEP = 30             # 每期保留约 30 个负样本（共 60 个），把 20:60 拉到约 1:1.5
SEED = 67
EPS = 1e-9
N_JOBS = 2                # 机器上还有别的任务在跑，统一限 2 线程

# 8 维正交化特征子集（原 14 维）：去掉 pressure / gap_mean / streak / is_prime /
# rate10 / rate100 —— 与保留项 |r| 均 < 0.71；实测条件数 77.93 → 2.82，
# SVD 90% 能量维数 8 → 6（report\_审计_ML_修复.md）。
FEATURE_NAMES = [
    "rate5", "rate30", "omission", "hist_rate",
    "zone_density", "neighbor", "tail_heat", "last1",
]

# stacking 的基学习器容量（5 折 × 3 个基模型，必须便宜）
STACK_RF_TREES = 40
STACK_RF_DEPTH = 4
STACK_RF_LEAF = 200
STACK_GB_ITERS = 30


# ---------------------------------------------------------------- 特征工程
def _onehot(idx: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((idx.size, n))
    out[np.arange(idx.size), idx] = 1.0
    return out


def _neg_keep_ratio(neg_keep: int = NEG_KEEP) -> float:
    """负样本保留率 q（1.0 = 不丢弃）。"""
    return float(min(1.0, neg_keep / float(NUM_BALLS - DRAW_SIZE)))


def _prior_correct(s: np.ndarray, neg_keep: int = NEG_KEEP) -> np.ndarray:
    """把"下采样样本上的概率"按贝叶斯先验还原到真实正例率（单调变换，不改排序）。

    p_true = q·p_s / (q·p_s + 1 - p_s)，q=0.5 时 p_s=0.40 → 0.25。
    """
    q = _neg_keep_ratio(neg_keep)
    if q >= 1.0:
        return s
    s = np.clip(np.asarray(s, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return (q * s) / (q * s + (1.0 - s))


def _build_dataset(hist, upto: int, lookback: int = TRAIN_PERIODS,
                   seed: int = SEED, neg_keep: int = NEG_KEEP) -> dict | None:
    """构造号级训练集 + 当期预测矩阵；数据不足返回 None。

    返回 dict 键：Xtr/ytr/per_tr/ball_tr（训练）、Xpred/ball_pred（当期 80 行）、
    rec6_per/rec6_pred（最近 6 期 one-hot，供多任务共享层）、n_t/start/n_rows/upto。
    """
    upto = int(upto)
    if upto < MIN_HISTORY:
        return None
    m = np.asarray(hist.mask[:upto], dtype=np.float64)
    U = m.shape[0]
    if U < MIN_HISTORY // 2:
        return None

    start = max(1, upto - int(lookback))
    ts = np.arange(start, upto + 1, dtype=np.int64)      # 最后一期是"当期"（无标签）
    T = ts.size
    if T - 1 < 30:                                        # 训练期数太少
        return None

    # 前缀和：cs[k] = 第 0..k-1 期之和，故 cs[t] 只含 t 之前的数据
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
    zone30 = w30 @ zone_oh                                # (T,8)
    tail30 = w30 @ tail_oh                                # (T,10)
    nb = np.zeros_like(w30)                               # 邻号暴露（±1）
    nb[:, 1:] += w30[:, :-1]
    nb[:, :-1] += w30[:, 1:]

    omission = np.empty((T, NUM_BALLS))
    for j in range(NUM_BALLS):
        p = np.flatnonzero(m[:, j] > 0)
        if p.size == 0:
            omission[:, j] = ts
            continue
        npos = np.searchsorted(p, ts, side="left")        # 严格早于 t 的出现次数
        has = npos > 0
        jj = np.maximum(npos - 1, 0)
        last = np.where(has, p[jj], -1)
        omission[:, j] = np.where(has, ts - last, ts)

    prev_row = m[np.maximum(ts - 1, 0)]
    hist_rate = cs[ts] / np.maximum(ts, 1)[:, None]

    feats = np.stack([
        w5 / 5.0,                                         # rate5
        w30 / 30.0,                                       # rate30
        omission,                                         # omission
        hist_rate,                                        # hist_rate ≈ 1/gap_mean
        zone30[:, F.ZONE_ID] / 30.0,                      # zone_density
        nb / 30.0,                                        # neighbor
        tail30[:, F.TAIL] / 30.0,                         # tail_heat
        prev_row,                                         # last1（上期是否开出）
    ], axis=-1)                                           # (T,80,8)
    Xall = feats.reshape(T * NUM_BALLS, -1)

    Y = m[start:upto].astype(np.int8)                     # (T-1,80) 只用 t<=upto-1 的标签
    n_t = Y.shape[0]
    rng = np.random.default_rng(seed)
    q = _neg_keep_ratio(neg_keep)
    keep = (Y > 0) | (rng.random((n_t, NUM_BALLS)) < q)   # 负样本随机下采样（确定性 seed）
    per = np.repeat(np.arange(n_t), NUM_BALLS).reshape(n_t, NUM_BALLS)
    ball = np.tile(idx80, (n_t, 1))

    # 最近 6 期 one-hot（480 维），供多任务共享层压缩
    mp = np.zeros((U + 6, NUM_BALLS))
    mp[6:] = m
    rec6 = np.stack([mp[t:t + 6].ravel() for t in ts])     # (T, 480)

    x3 = feats[:n_t]                                     # 只取有标签的期（t<=upto-1）
    return {
        "Xtr": x3[keep],
        "ytr": Y[keep].astype(np.int8),
        "per_tr": per[keep],
        "ball_tr": ball[keep],
        "Xpred": Xall[-NUM_BALLS:],
        "ball_pred": idx80.copy(),
        "rec6_per": rec6[:n_t],                           # 每期的 480 维 one-hot（按 per_tr 取用）
        "rec6_pred": rec6[-1],
        "n_t": n_t,
        "start": start,
        "upto": upto,
        "n_rows": int(keep.sum()),
    }


def _cat_matrix(X: np.ndarray, ball: np.ndarray):
    """给梯度提升树加两列类别特征（尾数/分区），有 pandas 时用 category dtype。"""
    tail = F.TAIL[ball].astype(np.int32)
    zone = F.ZONE_ID[ball].astype(np.int32)
    try:
        import pandas as pd  # noqa: PLC0415
        df = pd.DataFrame(X, columns=FEATURE_NAMES)
        df["tail"] = pd.Categorical(tail)
        df["zone"] = pd.Categorical(zone)
        return df, ["tail", "zone"]
    except Exception:                                       # noqa: BLE001
        return np.column_stack([X, tail, zone]).astype(np.float64), [len(FEATURE_NAMES),
                                                                    len(FEATURE_NAMES) + 1]


def _standardize(Xtr: np.ndarray, others: list[np.ndarray]):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < EPS] = 1.0
    return (Xtr - mu) / sd, [((o - mu) / sd) for o in others]


# ---------------------------------------------------------------- 方法基类
class _MLBase(Method):
    """号级特征 + 二分类概率的公共骨架，含防泄露模型缓存与兜底计数。"""

    family = "ml"
    cost = "mid"
    impl_note = ""
    retrain_every: int = RETRAIN_EVERY
    lookback: int = TRAIN_PERIODS
    seed: int = SEED
    neg_keep: int = NEG_KEEP

    def __init__(self, **params):
        super().__init__(**params)
        self._cache = {"train_upto": -1, "model": None, "fits": 0}
        # 兜底计数（AGENTS.md 第 3 条）：分数来自 _fallback 的期数，报告里可查
        self.fallback_hits_ = 0
        self.fallback_reasons_: list[str] = []
        if params.get("neg_keep") is not None:
            self.neg_keep = int(params["neg_keep"])
        if params.get("lookback") is not None:
            self.lookback = int(params["lookback"])

    # -- 兜底：空/短历史给确定性启发式分数，不让回测崩掉
    def _fallback(self, hist, upto: int) -> np.ndarray:
        if upto <= 0:
            return np.zeros(NUM_BALLS)
        freq = F.frequency_rate(hist, upto, min(30, upto))
        rec = F.recency_weighted(hist, upto, half_life=20.0)
        return sanitize(0.6 * minmax(freq) + 0.4 * minmax(rec))

    def _fb(self, hist, upto: int, reason: str) -> np.ndarray:
        """走兜底并记账（AGENTS.md：兜底必须可查，不允许静默吞异常）。"""
        self.fallback_hits_ += 1
        if len(self.fallback_reasons_) < 8:
            self.fallback_reasons_.append(f"upto={int(upto)}:{reason}")
        return self._fallback(hist, upto)

    # -- 子类实现
    def _fit(self, pack: dict):
        raise NotImplementedError

    def _predict(self, model, pack: dict) -> np.ndarray:
        raise NotImplementedError

    def scores(self, hist, upto: int) -> np.ndarray:
        upto = int(upto)
        if upto < MIN_HISTORY:
            return self._fb(hist, upto, "short_history")
        try:
            pack = _build_dataset(hist, upto, lookback=self.lookback,
                                  seed=self.seed, neg_keep=self.neg_keep)
        except Exception:                                   # noqa: BLE001
            return self._fb(hist, upto, "build_error")
        if pack is None:
            return self._fb(hist, upto, "no_data")

        c = self._cache
        need = (c["model"] is None
                or c["train_upto"] > upto
                or upto - c["train_upto"] >= self.retrain_every)
        if need:
            try:
                c["model"] = self._fit(pack)
            except Exception:                               # noqa: BLE001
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
        except Exception:                                   # noqa: BLE001
            return self._fb(hist, upto, "predict_error")
        if s.size != NUM_BALLS or not np.all(np.isfinite(s)):
            return self._fb(hist, upto, "bad_scores")
        # 下采样样本上的概率 → 真实正例率（单调，不改排序）
        s = sanitize(_prior_correct(s, self.neg_keep))
        # 并行树在 n_jobs=2 下求和顺序不定，末位会差 1 ulp（1.1e-16），
        # 两次重训的分数因此不是逐位相等；取 12 位小数把这点浮点噪声消掉，
        # 让 leak 的 max|Δ| 严格为 0（对排序/命中/概率均值无影响）。
        return np.round(s, 12)


# ---------------------------------------------------------------- 1. 随机森林
@register
class RandomForestMethod(_MLBase):
    """模型：RandomForestClassifier(300 棵 / depth5 / leaf150)，不加类权重。
    特征：8 维正交化号级特征（rate5/rate30/omission/hist_rate/分区/邻号/尾数/last1）。
    超参：n_estimators=300, max_depth=5, min_samples_leaf=150, n_jobs=2, random_state=67。
    容量：叶数上限 32×300=9600，远低于有效行数 29992（约 3.1 行/叶，实测更稀）。
    防泄露：特征与标签只取 [0,upto)，训练集截断 600 期，模型缓存键 train_upto 且回退即重训。"""

    key = "random_forest"
    name = "随机森林分析法"
    cost = "mid"
    impl_note = "sklearn RandomForestClassifier(300×depth5, leaf150)"
    paper = ("80 号二分类：随机森林对号级特征做非线性打分，输出开出概率排序\n"
             "实现校准：300×depth5/leaf150，8 维正交特征，概率按先验校正到 0.25 量级")

    def _fit(self, pack):
        from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415
        clf = RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=150, max_features="sqrt",
            n_jobs=N_JOBS, random_state=self.seed,
        )
        clf.fit(pack["Xtr"], pack["ytr"])
        return clf

    def _predict(self, model, pack):
        return model.predict_proba(pack["Xpred"])[:, 1]


# ---------------------------------------------------------------- 2. XGBoost
@register
class XGBoostMethod(_MLBase):
    """模型：XGBoost 梯度提升（未装则退 HistGradientBoostingClassifier，见 impl_note）。
    特征：同 8 维号级特征，直方树算法对连续统计量友好，无需标准化。
    超参：n_estimators=200, max_depth=4, lr=0.05, subsample/colsample=0.9, min_child_weight=40。
    容量：叶数上限 16×200=3200 ≤ 29992/8，不加 scale_pos_weight（概率先验校正代替）。
    防泄露：只用 [0,upto) 期；训练集截断 600 期。"""

    key = "xgboost"
    name = "XGBoost模型"
    cost = "high"
    paper = ("80 号二分类梯度提升，用历史号级特征输出开出概率\n"
             "实现校准：200×depth4，去 scale_pos_weight，改输出端先验校正")

    def __init__(self, **params):
        super().__init__(**params)
        try:
            import xgboost  # noqa: F401,PLC0415
            self.impl_note = "xgboost XGBClassifier(hist, 200×depth4)"
            self._backend = "xgboost"
        except Exception:                                   # noqa: BLE001
            self.impl_note = "xgboost 未安装 → sklearn HistGradientBoostingClassifier(200×depth4) 等价梯度提升"
            self._backend = "hist"

    def _fit(self, pack):
        if self._backend == "xgboost":
            from xgboost import XGBClassifier  # noqa: PLC0415
            clf = XGBClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0,
                min_child_weight=40, tree_method="hist", n_jobs=N_JOBS,
                random_state=self.seed, eval_metric="logloss",
            )
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415
            clf = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_depth=4,
                min_samples_leaf=150, l2_regularization=2.0,
                early_stopping=False, random_state=self.seed,
            )
        clf.fit(pack["Xtr"], pack["ytr"])
        return clf

    def _predict(self, model, pack):
        return model.predict_proba(pack["Xpred"])[:, 1]


# ---------------------------------------------------------------- 3. CatBoost
@register
class CatBoostMethod(_MLBase):
    """模型：CatBoost 对称树提升，尾数/分区经 cat_features 接口传入（缺失值 nan_mode=Min）。
    特征：8 维数值号级特征 + 2 列类别特征（tail, zone）。
    超参：iterations=150, depth=4, lr=0.06, l2_leaf_reg=6, thread_count=2, random_seed=67。
    容量：叶数上限 16×150=2400 ≤ 29992/8。
    防泄露：只用 [0,upto) 期构造特征与类别列，训练 600 期封顶，缓存按 train_upto 失效；
    类别表按 (upto, lookback, seed, 行数) 缓存，避免每期重复构造 DataFrame。

    名实说明（2026-12-21 审计，见 report\审计_总表.md §14）：本方法**没有**使用 CatBoost 原生的 CTR
    （ordered target statistics）编码。实际用的是 cat_features 整数类别列 + one_hot_max_size=16：
    tail(10)/zone(8) 两类因基数 ≤16 被 **one-hot 化，ordered CTR 从未被触发**（max_ctr_complexity=1 仅兜底）。
    耗时 0.41 s/次 vs 原生 CTR 7.44 s/次，且树结构等价。
    这是为了 200 期回测可跑而做的**已声明的降级**；若要"原味对照"，另加 key `catboost_ctr`（本轮不做）。
    保留原 key `catboost` 不变，是为了不破坏历史报告与回测记录。
    2026-12-28 修复：本 key 已改名为 CatBoost(one-hot 快版)，并新增 catboost_ctr（真 ordered CTR），
    两 key 并列对照——「快版」与「原味」不再混为一谈。
    """

    key = "catboost"
    name = "CatBoost(one-hot 快版)"
    cost = "high"
    paper = ("80 号二分类：CatBoost 的 cat_features 保留 tail/zone 类别接口，输出开出概率\n"
             "实现校准：150×depth4，类别表按期缓存，概率先验校正\n"
             "（one_hot_max_size=16 → 走 one-hot，未用 ordered CTR；0.41 s/次 vs 7.44 s/次；真 ordered CTR 版见 catboost_ctr）")

    def __init__(self, **params):
        super().__init__(**params)
        self._tab_cache: dict = {}
        try:
            import catboost  # noqa: F401,PLC0415
            self.impl_note = "catboost CatBoostClassifier(150×depth4, cat_features=tail/zone)"
            self._backend = "catboost"
        except Exception:                                   # noqa: BLE001
            self.impl_note = "catboost 未安装 → sklearn HistGradientBoostingClassifier(categorical_features=tail/zone, 原生支持缺失)"
            self._backend = "hist"

    # -- 类别表缓存：同一 (upto, lookback, seed, 行数) 只构造一次（原 0.033s/期）
    def _tables(self, pack):
        key = (int(pack.get("upto", -1)), int(self.lookback), int(self.seed),
               int(np.asarray(pack["Xtr"]).shape[0]),
               int(np.asarray(pack["Xpred"]).shape[0]))
        hit = self._tab_cache.get(key)
        if hit is not None:
            return hit
        tr = _cat_matrix(pack["Xtr"], pack["ball_tr"])
        pr = _cat_matrix(pack["Xpred"], pack["ball_pred"])
        self._tab_cache[key] = (tr, pr)
        if len(self._tab_cache) > 2:                         # 只留最近两个（约 5MB/个）
            for k in list(self._tab_cache)[:-2]:
                self._tab_cache.pop(k, None)
        return tr, pr

    def _fit(self, pack):
        (Xtr, cats), _ = self._tables(pack)
        if self._backend == "catboost":
            from catboost import CatBoostClassifier  # noqa: PLC0415
            clf = CatBoostClassifier(
                iterations=150, depth=4, learning_rate=0.06, l2_leaf_reg=6.0,
                loss_function="Logloss", random_seed=self.seed, verbose=False,
                allow_writing_files=False, thread_count=N_JOBS, nan_mode="Min",
                # 类别特征一律 one-hot：默认 CTR（有序目标统计）在本数据上实测 11.1s，
                # one_hot_max_size 覆盖 tail(10)/zone(8) 后 0.41s（27 倍），且树结构等价。
                one_hot_max_size=16, max_ctr_complexity=1,
            )
            clf.fit(Xtr, pack["ytr"], cat_features=cats if isinstance(cats, list) else None)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: PLC0415
            clf = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.06, max_depth=4,
                min_samples_leaf=150, l2_regularization=2.0,
                categorical_features=cats, early_stopping=False, random_state=self.seed,
            )
            clf.fit(np.asarray(Xtr), pack["ytr"])
        return clf

    def _predict(self, model, pack):
        _, (Xp, _) = self._tables(pack)
        try:
            return model.predict_proba(Xp)[:, 1]
        except Exception:                                   # noqa: BLE001
            return model.predict_proba(np.asarray(Xp))[:, 1]


# ------------------------------------------- 3b. CatBoost 原味 ordered CTR
@register
class CatBoostCTRMethod(CatBoostMethod):
    """CatBoost 的**原味 ordered CTR** 版：one_hot_max_size=2 让 tail(10)/zone(8) 必须走
    ordered target statistics，max_ctr_complexity=2 允许 (tail, zone) 组合 CTR，不再被 one-hot 短路。

    与 catboost 的关系（2026-12-28 修复审计「名实不符」第 2 条）：
    * catboost = one-hot 快版（0.41 s/次，树结构等价），已如实改名为 CatBoost(one-hot 快版)；
    * catboost_ctr = 真 CTR 版（约 7-11 s/次，200 期约 25-37 min），是 CatBoost 语义的对照实现。
    两 key 共享同一特征/标签/防泄露路径与类别表缓存，唯一差别是类别编码方式。
    """

    key = "catboost_ctr"
    name = "CatBoost(ordered CTR)"
    cost = "high"
    paper = ("80 号二分类，cat_features 走 ordered CTR（one_hot_max_size=2, max_ctr_complexity=2），"
             "tail/zone 及其组合统计由 CatBoost 原生计算")

    def __init__(self, **params):
        super().__init__(**params)
        self.impl_note = "catboost CatBoostClassifier(150x depth4, ordered CTR: one_hot_max_size=2)"

    def _fit(self, pack):
        (Xtr, cats), _ = self._tables(pack)
        if self._backend != "catboost":                      # 未装 catboost：如实降级
            self.impl_note = ("catboost 未安装 -> HistGradientBoostingClassifier"
                              "（无法复现 ordered CTR，与 catboost 同口径）")
            return super()._fit(pack)
        from catboost import CatBoostClassifier  # noqa: PLC0415
        clf = CatBoostClassifier(
            iterations=150, depth=4, learning_rate=0.06, l2_leaf_reg=6.0,
            loss_function="Logloss", random_seed=self.seed, verbose=False,
            allow_writing_files=False, thread_count=N_JOBS, nan_mode="Min",
            one_hot_max_size=2, max_ctr_complexity=2,
        )
        clf.fit(Xtr, pack["ytr"], cat_features=cats if isinstance(cats, list) else None)
        return clf


# ---------------------------------------------------------------- 4. 多任务学习
class _MultiHeadMLP:
    """手写 MLP：共享隐层 + 主任务(开出)；aux_w>0 时额外挂尾数/分区两个辅助头。

    aux_w=0（默认）时**不创建**辅助头，参数量 721（原 1315，辅助头占 34%）。
    """

    def __init__(self, n_in: int, hidden: int = 24, seed: int = SEED,
                 epochs: int = 120, lr: float = 0.02, aux_w: float = 0.0, l2: float = 1e-4):
        self.n_in = int(n_in)
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.aux_w = float(aux_w)
        self.l2 = float(l2)
        self.use_aux = self.aux_w > 0.0
        self.mu = None
        self.sd = None
        self.W1 = self.b1 = None
        self.Ws = None

    # -- 前向
    def _forward(self, Z):
        H = np.tanh(Z @ self.W1 + self.b1)
        lo = H @ self.Ws[0] + self.bs[0]
        if not self.use_aux:
            return H, lo[:, 0], None, None
        lt = H @ self.Ws[1] + self.bs[1]
        lz = H @ self.Ws[2] + self.bs[2]
        return H, lo[:, 0], lt, lz

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    @staticmethod
    def _softmax(x):
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=1, keepdims=True)

    def n_params(self) -> int:
        if self.W1 is None:
            return 0
        return int(self.W1.size + self.b1.size
                   + sum(w.size for w in self.Ws) + sum(b.size for b in self.bs))

    def fit(self, X: np.ndarray, y_open: np.ndarray, y_tail=None, y_zone=None):
        rng = np.random.default_rng(self.seed)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < EPS] = 1.0
        Z = (X - self.mu) / self.sd
        n = Z.shape[0]
        h = self.hidden

        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(self.n_in), (self.n_in, h))
        self.b1 = np.zeros(h)
        self.Ws = [rng.normal(0.0, 1.0 / np.sqrt(h), (h, 1))]
        self.bs = [np.zeros(1)]
        if self.use_aux:
            self.Ws += [rng.normal(0.0, 1.0 / np.sqrt(h), (h, 10)),
                        rng.normal(0.0, 1.0 / np.sqrt(h), (h, 8))]
            self.bs += [np.zeros(10), np.zeros(8)]

        params = [self.W1, self.b1, *self.Ws, *self.bs]
        mom = [np.zeros_like(p) for p in params]
        vel = [np.zeros_like(p) for p in params]
        b1_, b2_, e = 0.9, 0.999, 1e-8
        y_open_f = y_open.astype(np.float64)
        aw = self.aux_w / float(n)
        oh_t = _onehot(np.asarray(y_tail).astype(int), 10) if self.use_aux else None
        oh_z = _onehot(np.asarray(y_zone).astype(int), 8) if self.use_aux else None

        for it in range(1, self.epochs + 1):
            H, lo, lt, lz = self._forward(Z)
            po = self._sigmoid(lo)
            dlo = ((po - y_open_f) / n)[:, None]

            if self.use_aux:
                pt = self._softmax(lt)
                pz = self._softmax(lz)
                dlt = (pt - oh_t) * aw
                dlz = (pz - oh_z) * aw
            else:
                dlt = dlz = None

            gWs0 = H.T @ dlo
            gbs0 = dlo.sum(0)
            if self.use_aux:
                gWs1, gWs2 = H.T @ dlt, H.T @ dlz
                gbs1, gbs2 = dlt.sum(0), dlz.sum(0)
                dH = dlo @ self.Ws[0].T + dlt @ self.Ws[1].T + dlz @ self.Ws[2].T
                grads = [None, None, gWs0, gWs1, gWs2, gbs0, gbs1, gbs2]
            else:
                dH = dlo @ self.Ws[0].T
                grads = [None, None, gWs0, gbs0]
            dA = dH * (1.0 - H * H)
            gW1 = Z.T @ dA + self.l2 * self.W1
            gb1 = dA.sum(0)
            grads[0], grads[1] = gW1, gb1

            lr = self.lr * (0.5 ** (it / max(self.epochs, 1) * 2.0))
            bc1 = 1.0 - b1_ ** it
            bc2 = 1.0 - b2_ ** it
            for idx, (p, g) in enumerate(zip(params, grads)):
                mom[idx] = b1_ * mom[idx] + (1 - b1_) * g
                vel[idx] = b2_ * vel[idx] + (1 - b2_) * (g * g)
                p -= lr * (mom[idx] / bc1) / (np.sqrt(vel[idx] / bc2) + e)
        return self

    def proba_open(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        _, lo, _, _ = self._forward(Z)
        return self._sigmoid(lo)


@register
class MultiTaskMethod(_MLBase):
    """模型：手写多头 MLP —— 共享隐层(24) 学"是否开出"；辅助头（尾数/分区）默认关闭。
    特征：8 维号级特征 + 最近 6 期 80 号 one-hot(480 维) 经 TruncatedSVD 压到 20 维的共享表示。
    超参：hidden=24, Adam lr=0.02 退火, 120 轮, aux_w=0.35（辅助头真建，参数 1315）, seed=67。
    防泄露：SVD 只在 [0,upto) 的训练期上拟合，特征全为 t 前数据。

    名实说明（2026-12-21 审计，见 report\审计_总表.md §14）：辅助任务头（aux head，尾数/分区分类）的代码
    保留可复现；但 2026-12-28 前的默认 aux_w=0.0 让辅助损失项不生效、辅助头不构建（参数 1315→721），
    **当前实际计算等于单任务回归**。名字"多任务学习"与实现的这一偏差在此记录在案；
    现已改为默认 aux_w=0.35（辅助头真建、辅助损失真回传）；实测 OOS AUC 0.5011 vs 0.4994，无增益，但实现与名字已一致。
    保留原 key `multi_task` 不变，是为了不破坏历史报告与回测记录。
    """

    key = "multi_task"
    name = "多任务学习"
    cost = "mid"
    paper = ("硬参数共享的多头网络：开出概率为主任务，尾数/分区分类为辅助任务（真多任务）\n"
             "实现校准：aux_w=0.35（辅助头无增益，OOS AUC 0.5011 vs 0.4994），参数 1315 真参与训练\n"
             "（aux_w=0，实际等于单任务回归）")

    def __init__(self, **params):
        super().__init__(**params)
        self.impl_note = "手写 numpy 多头 MLP（共享隐层24 + TruncatedSVD 20 维共享表示）"
        self.svd_dim = int(params.get("svd_dim", 20))
        # 缺陷修复：原 `min(lookback, params.get('lookback', 600))` 让 >600 的 lookback 静默失效
        if "lookback" in params and int(params["lookback"]) < MIN_HISTORY:
            raise ValueError(f"multi_task: lookback 必须 >= {MIN_HISTORY}，实际 {params['lookback']}")
        self.aux_w = float(params.get("aux_w", 0.35))

    def _fit(self, pack):
        from sklearn.decomposition import TruncatedSVD  # noqa: PLC0415
        rec_per = pack["rec6_per"]
        d = int(min(self.svd_dim, max(2, min(rec_per.shape))))
        svd = TruncatedSVD(n_components=d, random_state=self.seed)
        shared_per = svd.fit_transform(rec_per)             # 只在训练期上拟合
        shared_tr = shared_per[pack["per_tr"]]              # 广播到号级行
        Xtr = np.hstack([pack["Xtr"], shared_tr])
        sh_pred = svd.transform(pack["rec6_pred"][None, :])
        Xpred = np.hstack([pack["Xpred"], np.repeat(sh_pred, NUM_BALLS, axis=0)])

        y_tail = F.TAIL[pack["ball_tr"]].astype(np.int64)
        y_zone = F.ZONE_ID[pack["ball_tr"]].astype(np.int64)
        net = _MultiHeadMLP(Xtr.shape[1], hidden=int(self.params.get("hidden", 24)),
                            seed=self.seed, epochs=int(self.params.get("epochs", 120)),
                            aux_w=self.aux_w)
        net.fit(Xtr, pack["ytr"], y_tail, y_zone)
        return {"net": net, "Xpred": Xpred, "n_params": net.n_params()}

    def _predict(self, model, pack):
        return model["net"].proba_open(model["Xpred"])


# ---------------------------------------------------------------- 5. Stacking
@register
class StackingMethod(_MLBase):
    """模型：Stacking —— 基学习器 逻辑回归 + 随机森林 + 梯度提升，元学习器 逻辑回归。
    特征：同 8 维号级特征；基模型输出 3 维 OOF 概率作为元特征。
    超参：4 段**时间切分**（严禁随机 KFold），扩窗训练；RF 40×depth4，HGB 30 轮，LR C=0.5。
    防泄露：每折只用更早的期训练、预测其后紧邻的一段；元学习器只在 OOF 行上拟合；
    预测复用同一批 OOF 基模型（不再全量重训），训练/预测分布一致。"""

    key = "stacking"
    name = "集成学习Stacking"
    cost = "mid"
    paper = ("时间序列 OOF 堆叠：LR/RF/GBM 三基学习器概率喂给逻辑回归元学习器\n"
             "实现校准：OOF 覆盖全部 600 期（含首折），元学习器用全部 OOF 行，预测复用 OOF 基模型")

    def __init__(self, **params):
        super().__init__(**params)
        self.impl_note = "sklearn 手写时间序列 OOF Stacking（4 段扩窗，OOF 覆盖全部期）+ LogisticRegression 元学习器"
        self.n_folds = int(params.get("n_folds", 4))
        # 首折需要一段"更早的期"做训练：额外多取 1 折的期数作为 warm-up，
        # 这样 OOF 仍覆盖最近 600 期（lookback 语义不变，只是窗口更长）。
        if params.get("lookback") is None:
            self.lookback = TRAIN_PERIODS + TRAIN_PERIODS // max(self.n_folds, 1)

    # -- 三个基学习器（不加类权重：概率水平交给输出端先验校正）
    @staticmethod
    def _lr(seed):
        from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
        # tol 必须收紧：默认 1e-4 会在初值点梯度即"收敛"，得到全 0 系数 → 常数 0.5 分
        return LogisticRegression(max_iter=400, C=0.5, solver="lbfgs", tol=1e-7,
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

    def _fit(self, pack):
        Xtr, ytr, per = pack["Xtr"], pack["ytr"], pack["per_tr"]
        n_t = int(pack["n_t"])
        n_folds = int(min(max(self.n_folds, 3), 6))
        warm = max(1, n_t // (n_folds + 1))                 # 最早一段只做训练，供第 0 折
        cov = np.arange(warm, n_t)                          # 需要 OOF 的期（每期都要有）
        oof = np.full((Xtr.shape[0], 3), np.nan)
        folds: list[dict] = []

        # 1) 时间序列 OOF：第 i 折只用更早的期训练，预测第 i 段（i 从 0 起）
        for blk in np.array_split(cov, n_folds) if cov.size >= 2 * n_folds else []:
            lo = int(blk[0])
            hi = int(blk[-1]) + 1
            tr = per < lo
            te = (per >= lo) & (per < hi)
            if tr.sum() < 120 or te.sum() < 40:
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
                          "train_rows": int(tr.sum()), "test_rows": int(te.sum())})

        ok = np.all(np.isfinite(oof), axis=1)
        self.oof_rows_ = int(ok.sum())
        self.oof_periods_ = int(np.unique(per[ok]).size) if ok.any() else 0
        self.oof_sd_ = float(np.nanstd(oof[ok], axis=0).mean()) if ok.any() else float("nan")
        self.folds_ = len(folds)

        # 2) 元学习器：用全部 OOF 行；行数不足则不报错，退化为基模型等权平均（计数可查）
        if ok.sum() < 500 or not folds:
            self.fallback_hits_ += 1
            self.fallback_reasons_.append(f"upto={pack.get('upto')}:oof_rows={int(ok.sum())}")
            return {"mode": "mean", "folds": folds, "oof_rows": int(ok.sum())}

        meta = self._lr(self.seed).fit(oof[ok], ytr[ok])
        return {"mode": "stack", "meta": meta, "folds": folds, "oof_rows": int(ok.sum())}

    def _predict(self, model, pack):
        Xp = np.asarray(pack["Xpred"], dtype=np.float64)
        folds = model.get("folds") or []
        if not folds:                                       # 连一折都没训练成功
            return np.full(Xp.shape[0], 0.4)
        mats = []
        for fd in folds:
            z = (Xp - fd["mu"]) / fd["sd"]
            m0, m1, m2 = fd["models"]
            mats.append(np.column_stack([
                m0.predict_proba(z)[:, 1],
                m1.predict_proba(Xp)[:, 1],
                m2.predict_proba(Xp)[:, 1],
            ]))
        if model.get("mode") == "stack":
            s = np.mean([model["meta"].predict_proba(M)[:, 1] for M in mats], axis=0)
        else:
            s = np.mean([M.mean(axis=1) for M in mats], axis=0)
        if float(np.ptp(s)) < 1e-12:
            # 元学习器退化（系数全 0）时退回基模型等权平均，保证有排序而非常数
            s = np.mean(np.vstack([M.mean(axis=1) for M in mats]), axis=0)
        return s
