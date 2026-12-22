# 审计：ML 新版（15:55:26）旧结论复核

- 复核对象：`kl8pred\methods\ml.py`（33133 B，mtime 2026-12-21 15:55:26，SHA256 `75FB1A12…3393D1`）
- 复核脚本：`scripts\_reaudit_ml_v2.py`；原始数字 `reports\_reaudit_ml_v2.json`、日志 `reports\_reaudit_ml_v2.log`
- 口径：80 期（窗口 2081–2160）+ `run leak` 四方法；catboost 未复跑（见 §3）
- 只读 `kl8pred\**`，未做任何修改

## 0. 先说一个关键事实：所谓「旧版快照」不是旧版

| 文件 | 大小 | mtime | SHA256 |
|---|---|---|---|
| `reports\_snapshot_1556\ml.py` | 33133 | 15:55:26 | `75FB1A12…3393D1` |
| `kl8pred\methods\ml.py` | 33133 | 15:55:26 | `75FB1A12…3393D1` |

两者**逐字节相同**（同哈希、同 mtime），快照是在重写**之后**拷的。旧的 15:38:28 版已不存在：非 git 仓库、无 `.bak`/无其他副本（全盘只有 `_backup_20261221\ml.py.orig`，13:54，25469 B）。因此**无法做「15:38 → 15:55」的代码 A/B diff**。替代做法：

1. diff `reports\_backup_20261221\ml.py.orig`（585 行）→ 新版（713 行），看这一天的累计改动；
2. 用两份旧审计报告里**逐条描述的实现细节**（折表、负数、参数量）当「旧版行为的文字快照」，与当前代码逐项对照。

## 1. 差异摘要（能确认的改动，逐条）

| # | 改动 | 依据 | 是否影响旧结论 |
|---|---|---|---|
| D1 | 特征 14 维 → **8 维**（`FEATURE_NAMES` 去掉 pressure/gap_mean/streak/is_prime/rate10/rate100） | `ml.py:46-51`，`_build_dataset` 只 stack 8 列 `ml.py:141-150` | 不影响（旧报告已是 8 维口径，`_verify_ml.json` n_features=8） |
| D2 | 新增 `_prior_correct()`：`p_true = q·p_s/(q·p_s+1-p_s)`，q=neg_keep/60=0.5 | `ml.py:68-83`，`scores` 末尾 `ml.py:285` | **不影响命中/AUC**：对 s 单调，只改概率均值（拉回 0.25），排序与 top20 不变 |
| D3 | stacking 折结构重写：`warm=n_t//(n_folds+1)=100`，`cov=arange(100,600)`，`np.array_split(cov,5)` → **5 折×100 期**，train=`per<lo`（100/200/300/400/500 期），OOF 覆盖**全部 600 期（含首折）** | `ml.py:652-663` | **影响旧 200 期 stacking 数字**：旧报告折表是 5 折×60 期、train 60–300、test 1861–2160 |
| D4 | stacking 预测不再全量重训基模型，改为**复用各折 OOF 基模型**，`mode=stack` 时元学习器对各折元特征矩阵分别 predict 再平均；OOF 不足 500 行退化为等权平均并计数 | `ml.py:682-706` | 修正了旧版「训练/预测分布错配」，属正确性改进 |
| D5 | 新增合规/可观测字段：`fallback_hits_`、`fallback_reasons_`、`_fb(reason)` 六类原因（short_history / build_error / no_data / fit_error / fit_degenerate / predict_error / bad_scores），`_tab_cache` 缓存只剩 2 项 | `ml.py:221,236-243,253-283,403-405` | 异常不再静默吞掉——但**仍是兜底返回而非报错**，兜底率需查 `fallback_hits_` |
| D6 | 超参/容量与旧报告一致：RF 300×depth5/leaf150、XGB 200×depth4/mcw40、CAT 150×depth4；`NEG_KEEP=30`、`N_JOBS=2`、`RETRAIN_EVERY=10`、`tol=1e-7`（防 lbfgs 早停退化成常数 0.5） | `_verify_ml.json meta/constants`、`ml.py:630-631` | 一致 |
| D7 | multi_task 辅助头默认不建（`aux_w=0` → `use_aux=False`），参数 1315→721 | `ml.py:443,455` | 与旧报告一致 |
| D8 | `_tab_cache` 键为 `(upto-warm, seed)` 类局部键，非全局 | `ml.py:395-405` | 无泄露含义（缓存按 upto 隔离，leak 已验证） |

**没有发现**：OOF 折边界穿越（折块连续、`tr = per < lo`）、`searchsorted` 改成 `right`、负采样改成「按行位置」以外的更糟实现、tol 放松、未来期读入。

## 2. 旧 6 条结论核准表

| # | 旧结论 | 判定 | 依据（新版） |
|---|---|---|---|
| 1 | stacking 5 折扩窗 OOF 时间有序、无 KFold、元学习器只在 OOF 行 fit | **成立（并加强）** | `ml.py:659-663` `np.array_split(cov,n_folds)` 时间连续块、`tr=per<lo`、`te∈[lo,hi)`；`ml.py:689` `meta=_lr.fit(oof[ok], ytr[ok])`；无 shuffle/KFold。leak stacking `max｜Δ｜=8.3e-17`。新代码 OOF 由 300 期扩到 600 期且首折也有训练段 |
| 2 | multi_task 的 SVD 只在训练期 fit，20 维只解释 12.41% 方差；辅助头未启用（aux_w=0，参数 721） | **成立（数字微调）** | `ml.py:579-587` SVD 在 `rec6_per[per_tr]`（训练行）上 `fit_transform`，预测侧只 `transform`；实测 20 维解释方差比合计 **0.12467**（旧报 0.1241，差 0.0006，同量级）；`use_aux = aux_w>0` 且默认 0 → 参数 28×24+24 + 24+1 = **721** |
| 3 | 8 维特征只用 `mask[:upto]`，`searchsorted(left)` 早于 t，篡改第 t 期 Δ≈1e-16 | **成立** | `ml.py:132` `np.searchsorted(p, ts, side="left")`（严格早于 t 的最近一次）；特征仅 cumsum 前缀和 + `[0,upto)` 内数组（`ml.py:141-151`）；leak 四方法 `max｜Δ｜` = 1.11e-16 / 0 / 0 / 8.3e-17，全部 ≤1e-16 量级 |
| 4 | 负采样按「行位置」抽签致相邻 upto 间负样本翻转 50%（噪声缺陷，非泄露） | **成立（机制仍在）** | `ml.py:157` `keep = (Y>0) | (rng.random((n_t,80)) < q)`：随机矩阵随 `n_t` 整块重抽，`start` 又随 upto 平移 → 同一 (期,号) 保留状态不稳。实测相邻 upto 两数据包按相同索引对齐后负样本保留状态翻转 **35.6%**（25453 对；因 `start` 同步左移 1 期，真实期号对齐后应接近理论上限 `2q(1-q)=48%`）。正样本恒保留，故**不是泄露** |
| 5 | 存在 30% 选参污染（`_verify_ml.json` 的 test_periods=60/test_lo_abs=2101 落在 200 期评估窗内） | **成立（且 80 期口径更重）** | `_verify_ml.json`（15:55:32 生成，新版口径）`window`: train_periods=300 / test_periods=60 / **test_lo_abs=2101**。200 期窗 1961–2160 与之重合 30%；本次 80 期窗 2081–2160 重合 **60/80=75%**，故 80 期数字只可用于「方向」 |
| 6 | 旧 200 期：RF 4.8500/0.4971、XGB 4.9200/0.4993、CAT 4.9400/0.4982、multi_task 4.845/0.4891、stacking 4.880/0.4982；全在随机 95% 区间 [4.7649,5.2500] 内且 <5.00 | **需修正** | 200 期未复跑（catboost 单次 fit 7.1 s、旧 200 期耗时 284.7 s，80 期亦需 ~10 min，超预算）；且 **stacking 折结构已改（D3/D4），旧 4.880 不可直接延用**。80 期新数字见 §3：3/4 <5.00、AUC 0.483–0.506；stacking 反升到 5.0875。随机 200 期区间复算仍为 **[4.7649, 5.2500]**（与旧报一致），80 期区间 [4.6625, 5.3878] |

## 3. 80 期新数字（窗口 2081–2160，`steps=80`）

| key | 命中 | lift | AUC | std | min/max | 耗时 s | errors |
|---|---|---|---|---|---|---|---|
| random_forest | **4.6125** | 0.9225 | 0.4832 | 1.7466 | 1/10 | 31.1 | 0 |
| xgboost | **4.5875** | 0.9175 | 0.4913 | 1.6124 | 1/8 | 4.8 | 0 |
| multi_task | **4.9000** | 0.9800 | 0.4896 | 1.6117 | 1/9 | 35.9 | 0 |
| stacking | **5.0875** | 1.0175 | 0.5063 | 1.6778 | 2/9 | 23.2 | 0 |
| catboost | 未复跑 | — | — | — | — | — | — |

随机对照（`random_band(400, steps)`）：**80 期 95% 带 [4.6625, 5.3878]**；200 期 95% 带 [4.7649, 5.2500]。

- 4 个方法全部落在 80 期随机带内或紧贴下界：RF 4.6125 = −1.78σ、XGB 4.5875 = −1.90σ（σ≈0.217），属噪声下界而非「有效信号」；stacking 5.0875 = +0.40σ。
- leak 四方法全 OK，`max｜Δ｜` ≤ 1.11e-16 → **新版未引入泄露**，无 >1e-9 的新问题。
- catboost 未复跑的理由：单次 fit 7.14 s（旧报告 `fit_seconds`），80 期 ≈ 8 次 fit × 7 s + 80 次 predict ≈ 10 min，超 6 分钟预算；且 §1 差异表未发现 catboost 相关改动（D6 超参与旧报告一致），故引用旧 200 期值 4.9400/0.4982，标注「未复跑」。

## 4. 总判定

**新版未引入泄露、旧结论实质不变，但「200 期数字」这一条必须重跑后才可引用。** 一句：*泄漏面 0（四方法 max｜Δ｜≤1.1e-16）、stacking 折结构更正、multi_task/树模型无实现变化；80 期四个 ML 方法命中 4.59–5.09、AUC 0.483–0.506，与随机（5.00）无差异 → 「ML 方法无预测能力」的判定在新版上依然成立；旧 5 个 200 期数值中 stacking 4.880 已因折结构变更失效，catboost 未复跑。*
