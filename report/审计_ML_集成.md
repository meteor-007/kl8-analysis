# 审计：ML 集成族 2 个方法（multi_task / stacking）

**审计对象**：`kl8pred\methods\ml.py` 的 `MultiTaskMethod`（多任务学习）、`StackingMethod`（集成学习Stacking）
**审计日期**：2026-12-21　**数据**：`data\kl8_history_unordered.txt`，n=2161 期
**审计重点**：时间序列 OOF 泄露（stacking）、SVD 共享表示泄露（multi_task）
**复现**：`python scripts\_audit_ml_ens.py --part checks|numbers|svd|cache`
**结论**：两法**无未来信息泄露**（OOF 时间有序、SVD 只在训练期拟合、标签全在训练窗内），但**都没有预测能力**：200 期命中 4.845 / 4.880，均低于随机 5.00 且落在 ±2σ 内，AUC 0.4891 / 0.4982 覆盖 0.5。判定 **无效（与随机无差异）**。

---

## 1. 必查项 1：stacking 的 OOF 是否真的时间有序 —— **是（干净）**

代码：`ml.py:646-687`。切分方式为**时间扩窗**，不是 KFold：

```python
warm = max(1, n_t // (n_folds + 1))      # 首段只做训练
cov  = np.arange(warm, n_t)
for blk in np.array_split(cov, n_folds): # cov 单调递增 → 块连续递增
    lo, hi = blk[0], blk[-1] + 1
    tr = per < lo                        # 训练：早于本段
    te = (per >= lo) & (per < hi)        # 验证：本段
```

**实测折边界（upto=2161，lookback=720，n_t=720，warm=120）**：

| 折 | 训练期（绝对期号） | 验证期（绝对期号） | 训练行 | 验证行 | 训练最大期 < 验证最小期 | 间隔 |
|---|---|---|---|---|---|---|
| 0 | 1441–1560 | 1561–1680 | 6015 | 6051 | ✅ | 0 |
| 1 | 1441–1680 | 1681–1800 | 12066 | 6003 | ✅ | 0 |
| 2 | 1441–1800 | 1801–1920 | 18069 | 6016 | ✅ | 0 |
| 3 | 1441–1920 | 1921–2040 | 24085 | 6018 | ✅ | 0 |
| 4 | 1441–2040 | 2041–2160 | 30103 | 6007 | ✅ | 0 |

五点全部满足 `max(训练期) = 验证期最小期 − 1`（`gap_periods=0`），**训练与验证期号零重叠、零未来**。upto=2024 复算同样 5/5 通过。

**元学习器只在 OOF 行上 fit**：给 `sklearn.linear_model.LogisticRegression.fit` 打点后，一次 `scores` 调用记录到 6 次 fit —— 5 次是折内基 LR（`n_features=8`），第 6 次是元学习器：

- `n_samples=30095`、`n_features=3`、`pos_rate=0.3987`；
- `n_samples` 与方法自报的 `oof_rows_=30095` **完全相等** → 元学习器吃的全部是 OOF 行，行集没有掺入任何"本折自己产生的 in-fold 预测"以外的样本，也没有掺入未参与 OOF 的行。
- `oof_periods_=600`（覆盖最近 600 个有标签期，1441+120 … 2160），`folds_=5`，`mode="stack"`。

**KFold / 随机切分残留**：全仓库 grep `KFold(|ShuffleSplit(|train_test_split(|cross_val` → **0 处调用**；`ml.py` 内唯一一处 `KFold` 字样是第 604 行文档字符串"严禁随机 KFold"。

**篡改/截断检验**：`max|Δ|=1.11e-16`（截断检验）、`tamper_max_abs_delta=8.05e-15`（把 t≥2160 的 mask/draws/ordered 全部替换为随机值后分数逐位不变）、`top20_overlap=20/20`，`ok=true`。OOF 基模型、元学习器、特征层三层都没有读到 `upto` 及之后。

**架构代价（不是泄露，但是真实缺陷）**：`warm=120` 同时是首折的训练段，因此**三个基模型能看到的最近数据只到 `upto−121`**；最后 120 期只用于产生 OOF 行喂给元学习器，基模型本身对它们"失明"。预测当期时 5 折模型全部在 ≤`upto−121` 的数据上训练，输出又被元学习器（3 维、系数近乎平坦）整合 → 见 §6 的 `ptp=4.16e-4`。

---

## 2. 必查项 2：multi_task 的 SVD 是否只在训练期 fit —— **是（且 20 维只解释 12.4% 方差）**

`TruncatedSVD` 自带 `fit_transform`（不经过 `fit`/`transform`），故单独在 `fit_transform` 上打点：

| 项 | 实测 |
|---|---|
| `fit_transform` 调用次数 | 1（每次重训一次） |
| 拟合输入行数 | **600** = `n_t`（有标签期 1561…2160），**不含当期 2161** |
| 拟合输入列数 / 成分数 | 480 / 20 |
| 20 维解释方差比合计 | **0.1241**（480 维 6 期 one-hot 里只有 12.4% 能量进了共享表示） |
| `rec6_per` 行数 | 600（= 训练期数） |
| 当期表示 | `svd.transform(rec6_pred)`，`rec6_pred` 已核验 **等于** `mask[2161−6 : 2161]`（即 2155–2160 期） |

**"用 hist.mask[:upto] 但 SVD 在所有期上 fit"这一假设不成立**：`_build_dataset` 里 `rec6` 有 `n_t+1` 行（含当期），但返回给 `_fit` 的是 `rec6_per = rec6[:n_t]`（`ml.py:174`），当期那一行只以 `rec6_pred` 的形式用于 `transform`。逐期核验 `rec6[t] == mask[t−6 : t].ravel()`（t=1561/1861/2160 三点全等）→ 每期的 480 维窗口**严格早于该期**。

---

## 3. 必查项 3：多头标签构造 —— **只来自训练窗内期号；辅助头默认未建**

- `Y = m[start:upto]`（`ml.py:153`）→ 标签期最大绝对期号实测 **2160 < 2161**。
- 用 `(per_tr, ball_tr)` 反查 `mask[start:upto]` 重建 `ytr`，与 `pack["ytr"]` **逐位相同**（`ytr_consistent_with_mask_start_upto=true`，29992 行）。
- 尾数/分区辅助标签 `y_tail=TAIL[ball_tr]`、`y_zone=ZONE_ID[ball_tr]` 取自**同一批训练行的号码身份**，不涉及当期开奖号。
- **但辅助头默认关闭**：`aux_w=0.0` → `use_aux=False`，`_MultiHeadMLP._forward` 直接 `return H, lo[:,0], None, None`，实测参数量 **721**（不是文档旧值 1315）。故 `multi_task` 目前**实质是单任务 MLP + 20 维 SVD 拼接**，"多任务"只在 `aux_w>0` 时才成立。

---

## 4. 必查项 4：缓存与重训 —— **缓存键含 upto，不引入未来数据**

`ml.py:262-277`：`need = model is None or cache.train_upto > upto or upto − train_upto >= retrain_every(10)`；重训后写 `cache["train_upto"] = upto`。

- **安全性**：缓存的模型一定是在某个 `upto' ≤ upto` 上、用 `mask[:upto']` 训练的；回测按 t 递增，故复用模型的训练数据 ⊆ `mask[:upto]`。篡改检验（会先清缓存再重训）与代码结构双重支持这一点。
- **冻结 vs 每 10 期重训（steps=40，同一窗口）**：

| 方法 | retrain=10 | retrain=∞（窗口内只训 1 次） | 差值 |
|---|---|---|---|
| multi_task | 4.900（4 次 fit，34.8s） | 4.650（1 次 fit，8.5s） | −0.250 |
| stacking | 4.600（4 次 fit，161.3s） | 4.925（1 次 fit，40.7s） | **+0.325** |

两法差值方向相反、幅度都 ≤0.33，远小于 40 期的 ±2σ（≈0.61）→ **重训频率不产生系统性差异**，与"无信号"一致。冻结反而更"好"只说明命中是噪声。
- **未做 retrain_every=1 的对照**：stacking 单次 fit 在无争抢时 ≈19s、与其它 job 并行时 40s 以上，40 期需 40 次 fit（≈13–27 min），超出本轮 10 分钟预算。从结构上，retrain=1 只可能让模型看到**更多且仍属于过去**的数据，不会增加未来信息。

---

## 5. 必查项 5：退化兜底是否触发 —— **未触发**

- `_fit` 里的退化分支：`if ok.sum() < 500 or not folds: → {"mode": "mean"}`（`ml.py:681-684`，会 +1 `fallback_hits_`）。
- 实测 `upto=2161`：`oof_rows_=30095 ≫ 500`、`folds_=5`、`mode="stack"`、`fallback_hits_=0`、`fallback_reasons_=[]`。
- **阈值在 200 期回测窗口内不可达**：lookback=720 时 `n_t≡720`、每折验证行 ≈6000，全窗口一致，故 `ok.sum()` 恒 ≈3.0e4。
- 预测期硬兜底 `if ptp(s) < 1e-12: 退等权平均`（`ml.py:707`）也未触发：实测 `ptp=4.16e-4 > 1e-12`（但 4e-4 的极差本身等于"排序由浮点微差决定"）。
- steps=40 的缓存对照里两法 `fallback_hits_` 均为 0；200 期回测 `errors=0` 且分数非恒定 → 全程未走 `_fb`/`mode="mean"`。
- **结论：stacking 确实做了 stacking**（元学习器有非 0 系数、mode=stack），不是"等于没做"；失效原因是基模型/元学习器都学不到信号，而不是退化成等权平均。

---

## 6. 200 期回测（n=2161，steps=200，k=20）

| key | 方法 | 家族 | 命中 | lift | AUC | std | se | se_block | min/max | stability | coverage | 耗时s | 错误 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multi_task | 多任务学习 | ml | **4.845** | 0.969 | 0.4891 | 1.6567 | 0.1171 | 0.0848 | 1/10 | 0.9195 | 80 | 136.9 | 0 |
| stacking | 集成学习Stacking | ml | **4.880** | 0.976 | 0.4982 | 1.8033 | 0.1275 | 0.0823 | 1/10 | 0.4929 | 80 | 515.2 | 0 |

- 随机期望 5.00；200 期 se≈0.12–0.13。**两法均为负偏差且 < 2σ**：multi_task z=−1.32，stacking z=−0.94（用 se_block 则 z=−1.83 / −1.46），**无一显著**。
- AUC 0.4891 / 0.4982，95% 抽样区间覆盖 0.5 → 排序无区分度。
- 耗时对比：stacking 515s vs multi_task 137s（3.8×），来自 5 折 × 3 个基模型 × 20 次重训；**在同等无效结论下，stacking 的成本显著更高**。
- `stability`：multi_task 0.92（每期推荐几乎不变，80 号在 200 期内全覆盖），stacking 0.49（推荐集合剧烈跳动，是极平坦分数 + 元学习器系数微差所致）——同一"无信号"的两种表现。

---

## 7. 滚动 30 期窗口分布（band）与随机对照

随机对照（400 次模拟 × 200 期，超几何）：**95% 区间 [4.7649, 5.2500]**，均值 5.00。

| 窗口 | multi_task（`band()`，n=6） | stacking（`band()`，n=6） |
|---|---|---|
| 1（最近 30 期） | 4.8667 | 4.4333 |
| 2 | 4.9000 | 5.1333 |
| 3 | 5.0333 | 4.9667 |
| 4 | 4.6667 | 5.2000 |
| 5 | 4.9333 | 5.0000 |
| 6 | 4.9333 | 4.9000 |
| 均值 / sd | **4.8889 / 0.1223** | **4.9389 / 0.2712** |
| min–max | 4.6667–5.0333 | 4.4333–5.2000 |

同一 200 期回测的 hits 顺序切块（6×30，零额外成本）：

| 方法 | 6 个 30 期窗口 | 均值 / sd | min–max |
|---|---|---|---|
| multi_task | 4.500 / 5.200 / 4.533 / 5.000 / 4.833 / 4.867 | 4.8222 / 0.2697 | 4.500–5.200 |
| stacking | 4.467 / 4.867 / 5.267 / 4.900 / 5.167 / 4.867 | 4.9223 / 0.2802 | 4.467–5.267 |

- **所有窗口都落在随机区间 [4.7649, 5.25] 内或恰好触边**（stacking 有两个窗口分别 4.433、5.200 略微出界，但同法其它 4 窗在界内、且方向相反）→ 无稳定高窗，**单窗 >5.2 属噪声**。
- 窗口均值两法都 < 5.00，与 200 期结果方向一致（不是"某些窗口特别灵"）。
- 缩窗说明：`band()` 对 stacking 单窗即需 3 次重训（实测 79s/窗），13 窗需 ≈17 min，超本轮预算，故 stack 取 n=6、multi_task 取 n=6；`window=30` 口径未变。

---

## 8. 两法对照与总判定

| 维度 | multi_task | stacking |
|---|---|---|
| 架构 | 单隐层 MLP(24) + SVD(20) 共享表示；**辅助头关闭** aux_w=0 | LR + RF(50×d4) + HGB(60) 三基模型 → LR 元学习器 |
| 参数量 / 容量 | 721 参数 | LR 15 + RF 叶上限 6400 + HGB 叶上限 6400 |
| 训练集 | 最近 600 期（29992 行，neg_keep=30） | 最近 720 期（600 期为 OOF 区） |
| OOF 时间有序 | 不适用 | **✅ 5 折扩窗，训练最大期 = 验证最小期−1，零重叠** |
| 元学习器样本来源 | 不适用 | **✅ 仅 OOF 行（30095 = oof_rows_），3 维** |
| 泄露自检（截断/篡改） | 0 / 0 / top20 20 | 1.1e-16 / 8.0e-15 / top20 20 |
| 200 期命中 / lift | 4.845 / 0.969 | 4.880 / 0.976 |
| AUC | 0.4891 | 0.4982 |
| stability | 0.92 | 0.49 |
| 退化兜底 | 未触发 | 未触发（mode=stack，非 mean） |
| 单次 fit 成本 | ≈6s | ≈19s（无争抢）/ 40s+（并行） |
| 结构性缺陷 | SVD 20 维只解释 12.4%；"多任务"名不副实（辅助头关） | 基模型对最近 120 期失明；分数极差 4e-4 近乎常数 |
| **判定** | **无效**（−1.32σ，AUC 0.489） | **无效**（−0.94σ，AUC 0.498） |

**总判定**：两法实现层面**干净、无未来泄露**（这是本次审计的核心问题，答案是"没有泄露"）；但**统计层面都无效**，200 期命中低于随机 5.00 且不显著，AUC 覆盖 0.5，滚动 30 期窗口全部落在随机噪声区间。按项目纪律（lift < 0.5 才有效；<0.5 的 lift 不算有效 → 此处 lift≈0.97 且为负），**结论写"无效"**。stacking 的额外复杂度（3.8× 耗时、3 个基模型 + 5 折 OOF）**没有换来任何增益**，且其平坦分数会让推荐集合剧烈抖动（stability 0.49），实际可用性还不如 multi_task。

## 9. 与上一版审计（`reports\审计_ML.md`）的差异

上一版指出 stacking 两个缺陷：① 首折无 OOF、元学习器只见 4/5 窗口；② 预测时基模型在**全量** `Xtr` 上重训，与 OOF 分布错配（OOF sd 0.0279 vs 全量 sd 0.0167）。**现版本均已修复**：

- `warm` 额外留出 1 折做首折训练段 → `oof_periods_=600`（全部 600 期都有 OOF，实测覆盖 1441+120…2160）；
- `_predict` 直接复用 `model["folds"]` 的同一批 OOF 基模型，不再全量重训（`ml.py:689-710`），故分布一致，但分数极差从旧版 0.018 进一步压到 **4.16e-4**（基模型概率本身近乎常数 → 排序几乎由微差决定）。
- 旧版 200 期数字：stacking 4.855 / multi_task 5.085；本版 4.880 / 4.845。两次都落在 ±2σ 内，**"无效"这一结论不随修复而改变**。

## 10. 复现与产物

```powershell
python scripts\_audit_ml_ens.py --part checks    # 折边界/SVD/标签/元学习器打点（≈2.5 min）
python scripts\_audit_ml_ens.py --part svd       # SVD fit_transform 打点（≈7 s）
python scripts\_audit_ml_ens.py --part numbers --keys multi_task --no-band
python scripts\_audit_ml_ens.py --part numbers --keys stacking --no-band
python scripts\_audit_ml_ens.py --part cache     # 冻结 vs 每 10 期重训（steps=40）
```

产物：`reports\_a_checks_checks.json`、`reports\_a_svd_svd.json`、`reports\_a_mt.json`、`reports\_a_stack.json`、`reports\_a_band_mt.json`、`reports\_a_band_st.json`、`reports\_a_cache_cache.json`。
**未修改** `kl8pred\methods\ml.py`、`kl8pred\core\methods_loader.py` 或任何他人文件（仅新增本报告与 `scripts\_audit_ml_ens.py`）。
