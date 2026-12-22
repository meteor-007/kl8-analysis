# ML 家族代码级审计（kl8pred/methods/ml.py）

**一句话结论：`ml.py` 的实现里没有未来信息泄露，但 14 维特征实际只有约 8 维独立信息、每次 fit 的独立样本只有 600 期，5 个模型全部严重过参数化——样本内 AUC 0.52–0.73、样本外 AUC 0.487–0.499（95% CI 全部覆盖 0.5，置换 p=0.52–0.91），因此 ML 家族与其余 41 个方法一样无效；修掉下面 9 个缺陷只能把样本外拉回 0.5，不可能产生 lift。**

> 数据：2161 期，最新 2026340；numpy 2.4.6 / sklearn 1.9.0 / xgboost 3.2.0 / catboost 1.2.10（`meta`）。
> 复现：`python scripts\_audit_ml.py`（退出码 0，总耗时 59.3s），结果落 `reports\_audit_ml.json`。
> 本文中每个数字后的括号是它在 JSON 里的键；`reports\审计_ML.md` 与 JSON 同源。

## 0. 常量（从代码读出，不是猜的）

| 常量 | 值 | 位置 |
|---|---|---|
| `TRAIN_PERIODS` | 600 | `ml.py:27` |
| `NEG_KEEP` | 30（= 保留 50% 负样本） | `ml.py:29` |
| `RETRAIN_EVERY` | 10 | `ml.py:28` |
| `MIN_HISTORY` | 60 | `ml.py:26` |
| `SEED` | 67 | `ml.py:30` |

（同源：`capacity.constants`）

---

## 1. 泄露：特征、标签、缓存

**做法**：五路独立检验。(a) `cs` 语义：对 upto ∈ {1,17,600,2161}，用 `np.cumsum(m[:t-1])` 独立重算 80 维累加并与 `cs[ts]` 比；(b) 参考重算：写一个只读 `m[:p]` 的 `ref_feats(m,p)`，对 48000 行 × 14 维逐值比对 `_build_dataset` 的输出；(c) 标签对齐：检查每行标签所属期、正样本数、`Xpred` 是否对应第 `upto-1` 期；(d) 未来扰动：把 `m[upto:]` 全翻转后重跑 `_build_dataset` + `scores`；(e) 缓存：连续 12 次 `scores(hist,t)` 记录 fit 次数与 `train_upto`，再与 `retrain_every=1` 对比分数。

**数字**
- `cs` 语义：4 个 upto 全部 `max|Δ|=0.0`（`leak.cs_semantics_max_abs`）；误把当期计入会产生的偏差量级 = 1.0（`leak.offbyone_detect_magnitude`）→ 检验有区分力，不是空转。
- 参考重算：48000 行，14 个特征 `per_feature_max_abs` 全为 0.0，总体 `max_abs_diff_all=0.0`（`leak.ref_recompute`）。`cs[t]=Σm[0..t-1]` 严格早于第 t 期（`ml.py:69`），`omission/gap_mean/streak` 只扫 `ts` 之前的位置（`ml.py:98–116`），`prev_row=m[ts-1]`、`hist_rate=cs[ts]/ts`（`ml.py:118–119`）。
- 标签对齐：`mismatch_rows=0`，`n_rows=48000`，每期恰好 20 个正样本，`max_label_period=2160=upto-1`（`leak.label_alignment`）；`Xpred=Xall[-80:]` 对应第 `upto-1` 期的特征，`xpred_matches_period_upto_max_abs=0.0`。即 `Y=m[start:upto]`（`ml.py:133`）与 `x3=feats[:n_t]`（`ml.py:146`）的错位 0 行：第 i 行标签就是第 i 行特征的下期。
- 未来扰动：翻转 `m[2161:]` 后 `Xtr/ytr/Xpred/rec6` 差分全 0.0，top20 重合 20（`leak.future_perturbation`）。
- 缓存：12 次调用只 fit 2 次（`fits_per_12_calls=2`），`train_upto` 从未超过 `upto`（`train_upto_never_exceeds_upto=true`）；陈旧度最大 9 期，与 `retrain_every=1` 比 `max_abs_diff=0.0354`、top20 重合 15/20、Spearman 0.7242（`leak.cache`）。旧模型的训练集始终是 `[:train_upto]`，`train_upto≤upto`，所以**不引入未来信息**，只引入"模型陈旧"。
- 项目自带 `run leak`：`max|Δ|=2.2e-16`（`leak.project_leak_check`），但它只验 `_predict` 不读未来（同一点二次调用直接命中缓存，见 `note`）——**无法发现特征层泄露**，所以第 1 节才另做参考重算。

**判定**：无泄露。`_build_dataset` 的 14 个特征全部只读 `m[:t]`；标签对齐正确；缓存复用旧模型不构成跨期信息泄露（只造成 ≤9 期陈旧）。附带结论：现成的 `leak_check` 对"特征层泄露"是盲的。

---

## 2. 特征冗余

**做法**：在 N=2161、upto=N 的 `_build_dataset` 输出（600 期 × 80 号 = 48000 行）上算 14×14 的 Pearson 与 Spearman 矩阵；标准化后算条件数；对 14 维做 SVD 取奇异值、按能量 90%/99% 求有效秩与参与度有效秩；列出 |r|≥0.8 的对；统计每特征取值个数、期内标准差、以及若干点对相关。

**数字**
- 条件数 77.93（标准化后，`redundancy.cond_number_standardized`；带截距同值 77.93）。
- 奇异值 `[480.1, 320.1, 263.7, 253.1, 219.6, 198.7, 180.5, 171.6, 158.4, 130.4, 108.7, 40.3, 12.5, 6.2]`（`redundancy.singular_values`）→ 能量 90% 只需 **8** 维、99% 需 **11** 维，参与度有效秩 9.63（`effective_rank_90pct/99pct/participation`）。
- |r|≥0.8 的对 4 组（`redundancy.high_corr_pairs_abs_ge_0.8`）：
  - `omission ↔ pressure`：Pearson **0.9981**、Spearman 0.9862 —— 实质是同一个量（`pressure` 就是 `omission` 的平滑版）。
  - `gap_mean ↔ hist_rate`：**-0.9957** / -0.9970 —— 同一个量的倒数关系（平均间隔 ≈ 1/历史频率）。
  - `omission ↔ streak`：-0.9419 / -0.9954 —— streak 是 omission 的分箱版。
  - `streak ↔ pressure`：-0.9401 / -0.9815。
- 点对相关 `redundancy.spot`：`rate5–rate10` 0.7026、`rate10–rate30` 0.5737、`rate30–rate100` 0.5547、`rate100–hist_rate` 0.2136、`omission–gap_mean` -0.0046、`last1–rate5` 0.4424、`last1–streak` 0.6753、`is_prime–tail_heat` 0.0342、`zone_density–tail_heat` -0.0。
- 取值个数 `redundancy.unique_values`：`is_prime` **2**（号的身份常数，`ml.py:127` 用 `broadcast_to` 铺满 80 列）、`last1` **2**、`rate5` 6、`rate10` 9、`rate30` 18、`rate100` 33、`omission` 32、`streak` 16、`tail_heat` 41、`zone_density` 44 — 而 `pressure` 42434、`hist_rate` 25798、`gap_mean` 9835（几乎是连续量）。期内 sd：`hist_rate` 0.0110、`rate100` 0.0450、`pressure` 0.8471、`omission` 3.375（`redundancy.within_period_mean_sd`）。

**判定**：`rate5⊂rate10⊂rate30⊂rate100` 是同一族（两两 0.55–0.70，且互相嵌套）；`omission/pressure/streak` 是同一族的三个刻度（0.94–0.998）；`gap_mean≈1/hist_rate`（-0.996）。14 维实际只剩 **约 8 维独立信息**：`rate30`、`omission`、`zone_density`、`neighbor`、`tail_heat`、`last1`、`hist_rate` 各一，`is_prime` 与 `last1` 的号级常数部分是纯偏置。`is_prime` 是二进制常数特征，对"这期开不开"零信息（41 个方法的历史审计已证号级偏置无效）。

---

## 3. 样本量 vs 模型容量

**做法**：读常量，按 `_build_dataset` 的口径算每次 fit 的行数、正负比、被丢弃的格子比例；统计"期内独立单元"（每期恰好 20 正 60 负，80 行之和恒为 20 → 80 行线性相关）；对每个模型算深度上限叶数、实测叶数（RF）与"每叶行数"，再算 `multi_task` 的参数量。

**数字**（`capacity`）
- 行数：`(TRAIN_PERIODS-1)×80 = 599×80 = 47920` 全量 → 下采样后 **29992**；`n_pos=12000`、`n_neg=17992`、比 **1:1.499**；丢弃 **18008 格 = 37.52%**（`rows_per_fit / pos_neg_ratio / cells_dropped_pct`）。
- 独立单元：`periods=600`（`independent_units`）。正样本 12000 = 600×20 全部保留，负样本只留 60%。
- `random_forest`：120 棵 × depth8 → 深度上限 **30720 叶 ≥ 29992 行**（每行都能占一叶），实测叶数 9363，跨树口径 3.203 行/叶（`model_capacity.random_forest`）。
- `xgboost`：120 × depth6 = **7680 叶** → 上限 3.905 行/叶；`min_child_weight=8`（`ml.py:292–298`）。
- `catboost`：150 × depth6 = **9600 叶** → 3.124 行/叶（`ml.py:340–345`）。
- `multi_task`：n_in=34、hidden=24、epochs=120 → **1315 参数**，22.81 行/参数（`model_capacity.multi_task`）。
- `stacking`：LR 15 参数 + RF 10240 叶上限 + HGB 6400 叶上限（`model_capacity.stacking`）。
- RF 单次 fit 0.39s（`capacity.rf_fit_seconds`）。

**判定**：过参数化。名义正则（`min_samples_leaf=20`）是唯一约束，而 depth8 的容量上限等于"1 行 1 叶"；XGB/CatBoost 也不过每叶 3–4 行。真正的独立信息只有 **600 期**（12000 个正样本来自同一批 600 期），三个树模型 + 一个 1315 参数 MLP 都远超这个信息量能支撑的容量——这正是下一节样本内/外落差 0.03–0.24 的来源。

---

## 4. 样本内 vs 样本外 AUC

**做法**：N=2161，训练窗 `[N-360, N-60)`（300 期，扩窗 `_fit` 真实调用），测试块最近 60 期（逐期 `_build_dataset(h,p)` 取 `Xpred/rec6_pred`）。走真实 `_fit/_predict` 一次拿到"训练窗全量行"与"测试行"的分数，算号级 AUC（期内逐期 Mann-Whitney 再按样本量加权）、逐期 AUC 的 sd 与 se、t 分布 CI95、期内置换 2000 次的 p 值，以及每期 top20 命中。

**数字**（`auc`）

| 方法 | IS AUC | OOS AUC | IS−OOS | OOS 95% CI | 置换 p(>) | IS top20 | OOS top20 |
|---|---|---|---|---|---|---|---|
| random_forest | **0.6584** | **0.4866** | 0.1718 | [0.4687, 0.5046] | 0.906 | 7.94 | 4.67 |
| xgboost | **0.7256** | **0.4882** | 0.2374 | [0.4706, 0.5057] | 0.885 | 9.17 | 4.72 |
| catboost | **0.5990** | **0.4955** | 0.1034 | [0.4772, 0.5139] | 0.657 | 6.72 | 4.85 |
| stacking | **0.5242** | **0.4921** | 0.0321 | [0.4738, 0.5103] | 0.787 | 5.20 | 4.90 |
| multi_task | **0.5297** | **0.4994** | 0.0302 | [0.4803, 0.5186] | 0.523 | 5.53 | 5.05 |

- 置换零分布：null_mean 0.4998–0.5000、null_sd 0.0098–0.0100（2000 次），60 期可检测效应 0.018（`detectable_effect_95`）。
- 概率均值：RF 0.4984/0.5001、XGB 0.6496/0.6555、CAT 0.4023/0.4044、MT 0.3999/0.4021、STACK 0.4998/0.4999（`prob_mean_in/oos`）——真实正例率是 0.25，只有 RF/STACK 恰好踩在 0.5，XGB/CAT/MT 系统性偏离。
- 分数极差 `prob_ptp_oos`：STACK **0.0185**（几乎常数，`ml.py:582` 的 ptp 兜底在边缘）、RF 0.1445、MT 0.1403、CAT 0.1917、XGB 0.3879。
- 单次 fit 用时：RF 0.27s / XGB 0.13s / CAT 7.14s / STACK 4.89s / MT 2.58s（`fit_seconds`）。

**判定**：全部无信号。OOS 区间全部覆盖 0.5（最大偏离 MT 0.4994，CI 上限 0.5186），置换 p 0.52–0.91，OOS top20 命中 4.67–5.05（随机 5.00，se 0.18–0.23）。IS 虚高 0.03–0.24 是纯过拟合，且随模型表达能力升序排列（XGB 0.73 > RF 0.66 > CAT 0.60 > MT/STACK 0.53），与第 3 节的容量分析一致。这与已知的 200 期数字（5.085 / 5.045 / 4.99 / 4.97 / 4.855）互相印证。

---

## 5. 负样本下采样（neg_keep）的影响

**做法**：同一训练窗、同一 RF，跑 `neg_keep=30`（生产值，q=0.5）与 `neg_keep=60`（=全量）；比较概率均值、理论偏置 `p_s=p/(p+(1-p)q)` 与其逆变换、两种分数之间的 Spearman 与 top20 重合；并单独记录 XGB 的 `scale_pos_weight=3`。

**数字**（`downsample`）
- 行数 14986（prod）vs 24000（full）；`q_keep_negative=0.5`，测试块真实正率 0.25。
- 概率均值：prod **0.5001** vs full **0.4987**；纯下采样的理论值 0.4（`prob_theory_if_pure_downsample`）；逆变换后 **0.3338**。
- `Spearman(prod vs 逆变换后)=1.0`、`top20 重合=20/20`（`spearman_prod_vs_inverse_corrected`、`top20_overlap_prod_vs_inverse_corrected`）——下采样是**单调变换，不改变排序**。
- 但 `Spearman(prod vs full)=0.8175`、`top20 重合=13.88/20`（`spearman_prod_vs_full`、`top20_overlap_prod_vs_full`）——换一个负样本子集就让 top20 变掉 6 个号。
- XGB 概率均值 **0.6555**（`xgb_prob_mean_prod`），`scale_pos_weight=3.0` 叠在下采样样本上。

**判定**：下采样本身不改变排序（理论+实测一致，Spearman=1.0），只把概率整体线性压缩；真正的偏置来自"下采样 + `class_weight="balanced"`（`ml.py:257`）/`scale_pos_weight=3.0`（`ml.py:295`）"的**二次补偿**，把 0.25 的正例率顶到 0.40–0.66，概率完全不可以当校准值用。更重要的副产物：top20 重合只有 13.88/20，说明"排在前 20 的号"对训练样本的随机扰动没有稳定性——这本身就不支持"存在稳定信号"。

---

## 6. stacking 的 OOF 时间切分

**做法**：扫源码里的 `KFold/shuffle/array_split`，重放 `_fit` 的折划分，输出每折的训练/测试期区间与是否严格过去；统计元学习器实际用到的 OOF 行；比较 OOF 分数分布与"基模型在全量 Xtr 重训后同分布"的均值/标准差。

**数字**（`stacking`）
- `kfold_used=False`、`shuffle_used=False`、`n_folds=5`、`split_method="np.array_split(期索引, 5) + tr = per < lo（扩窗，无 shuffle）"`；源码 `ml.py:544` `blocks = np.array_split(np.arange(pack["n_t"]), n_folds)`，注释 `ml.py:506` 明确写"5 段时间切分（严禁随机 KFold）"。
- 折表（`folds`）：第 1 折 train 60 期 / test [1861,1920]，第 2 折 train 120 / test [1921,1980]，第 3 折 180 / [1981,2040]，第 4 折 240 / [2041,2100]，第 5 折 300 / [2101,2160]；每折 `train_period_max < test_period_min`、`strictly_past=true`。
- `first_fold_never_predicted=true`：第 1 折没有 OOF（`tr.sum()` 太小被 `ml.py:553` 跳过），元学习器只用 **240 期 / 11992 行**（`meta_train_rows`）。
- 分布错配：OOF mean **0.4998 / sd 0.0279** vs 全量重训后同分布 mean 0.4999 / sd **0.0167**（`oof_vs_base_distribution_lr`）；预测时分数极差仅 0.0176（`score_ptp_per_period_stacking`）。

**判定**：切分本身干净——纯时间扩窗、无 shuffle、无跨期污染，元学习器只用过去折的 OOF，**无未来信息**。缺陷在别处：① 第 1 折永远没有 OOF，元学习器只见 4/5 窗口（且在最小样本段）；② 基模型随后在**全量** Xtr 重训（`ml.py:568–572`），元学习器吃到的是"训练样本更少、分数更分散（sd 0.0279）"的输入，预测时吃到的是"sd 0.0167"的输入 → 分布不一致，这也解释了 stacking 的 OOS AUC 只有 0.4921、分数极差 0.018 近乎常数。

---

## 7. multi_task 的辅助任务

**做法**：跑两次同样的 `_MultiHeadMLP`，一次 `aux_w=0.3`（默认，`ml.py:369`），一次 `aux_w=0.0`（关掉尾数/分区两个辅助头）；比较 OOS/IS AUC、命中、辅助头精度、参数量；并检查辅助标签的来源（`ml.py:490–491`：`y_tail=F.TAIL[ball]`、`y_zone=F.ZONE_ID[ball]`）。

**数字**（`multitask`）
- `aux_w=0.3`：OOS AUC **0.4994**、IS 0.5297、hits 5.05；`aux_w=0`：OOS AUC **0.5011**、IS 0.6212、hits 5.15 → `delta_oos_auc_aux_minus_none = **-0.0017**`。
- 辅助头精度：tail 0.3443（随机 0.1）、zone 0.3429（随机 0.125）——只学到 1/3，而标签由号的身份 100% 决定（`aux_label_is_ball_identity.tail_unique_per_ball=1`、`zone_unique_per_ball=1`）。
- 参数：shared 840 + main_head 25 + aux_heads 450 = **1315**，辅助头占 **34.22%**（`params.aux_share`）。

**判定**：辅助任务不提供任何额外信息。标签是"号属于哪个尾数/分区"——号的身份常数，与"这期开不开"无关；共享层只有 24 维装不下 80 个号的身份（所以 tail_acc 只有 0.34 而不是 1.0），反而把共享表示拉向记忆号的身份：关掉辅助头后 IS AUC 从 0.5297 升到 0.6212，OOS 从 0.4994 升到 0.5011。净效应 = 多 34% 参数、OOS −0.0017。

---

## 8. 运行成本

**做法**：清缓存后测首次 `scores()`（含 fit）、再测一次缓存命中（含 `_build_dataset`）；单独测 `_build_dataset`；按"每 10 期一次 fit"外推 200 步，并与 `reports\backtest.json` 里已有的 200 步实测交叉验证。

**数字**（`runtime`）

| 方法 | 首次 scores | 缓存复用 | build_dataset | 200 步外推 | 200 步实测 | 外推/实测 |
|---|---|---|---|---|---|---|
| random_forest | 0.47s | 0.043s | 0.022s | 17.0s | 19.76s | 0.86 |
| xgboost | 0.21s | 0.019s | 0.022s | 7.6s | 10.88s | 0.70 |
| catboost | **7.44s** | 0.019s | 0.022s | **152.3s** | **170.52s** | 0.89 |
| multi_task | 6.08s | 0.018s | 0.018s | 124.7s | 121.42s | 1.03 |
| stacking | 4.04s | **0.044s** | 0.033s | 88.8s | 95.46s | 0.93 |

- 缓存命中时单期仍要 0.018–0.044s，其中 `_build_dataset` 占 0.018–0.033s —— 200 步光构表就 ≈ 4–8s。
- 5 个方法 200 步全跑 ≈ **418s ≈ 7 分钟**（`200_steps_s` 之和；实测 19.76+10.88+170.52+121.42+95.46 = 418.04s）。

**判定**：成本集中在 catboost（170.5s）与 multi_task（121.4s），二者合计占 ML 家族总时长的 70%；xgboost 最快（10.9s）。外推/实测比 0.70–1.03，外推口径可用。

---

## 实现缺陷清单（按严重度）

| # | 文件:行 | 缺陷 | 修法 |
|---|---|---|---|
| 1（高） | `ml.py:255-258`、`ml.py:292-298`、`ml.py:340-345` | 容量远超信息量：RF 120×depth8 的深度上限 30720 叶 ≥ 29992 行；XGB 7680 叶（3.9 行/叶）；CAT 9600 叶（3.1 行/叶）。独立样本只有 600 期 → IS AUC 0.66/0.73/0.60，OOS 0.487/0.488/0.496。 | depth 3–4、n_estimators 40–60、`min_samples_leaf` 500+（或直接退化为单层 logistic 基线），并把"IS-OOS 落差"写成验收指标。 |
| 2（高） | `ml.py:121-130` + `ml.py:127` | 14 维特征有效秩只有 8（90% 能量），4 对 \|r\|≥0.8：omission↔pressure 0.998、gap_mean↔hist_rate −0.996、omission↔streak −0.94、streak↔pressure −0.94；`is_prime` 是二值常数（`broadcast_to`）。 | 只留 `rate30 / omission / zone_density / neighbor / tail_heat / last1 / hist_rate`，删 `is_prime`，其余用 PCA 或直接去掉；删完重算条件数应 < 10。 |
| 3（高） | `ml.py:136-137` + `ml.py:257` + `ml.py:295` | 下采样（q=0.5）与 `class_weight="balanced"`/`scale_pos_weight=3.0` 双重补偿，概率被顶到 0.40–0.66（真实 0.25），不可标定；top20 对负样本子集敏感（prod vs full 只重合 13.88/20）。 | 二选一：保留全量 + 加权，或下采样 + 不加权；输出前做先验校正 `p = s·p0/(s·p0+(1-s)(1-p0))`；`neg_keep=60` 时跳过重加权。 |
| 4（中） | `ml.py:565`、`ml.py:553`、`ml.py:568-572` | 第 1 折永远没有 OOF（被 `tr.sum()<200` 跳过），元学习器只见 240 期/4 折；基模型随后在**全量**重训 → 元学习器输入 sd 0.0279 vs 预测时 0.0167，分布错配，预测分数极差 0.0176 近乎常数。 | 用 `TimeSeriesSplit(gap=0, test_size=60)` 覆盖全部 5 折（首折不再被条件跳过），预测时复用与 OOF 同口径的基模型（不要全量重训），或对两段分数做分位对齐。 |
| 5（中） | `ml.py:490-491`、`ml.py:369` | 辅助任务标签 = 号的身份常数（`y_tail=F.TAIL[ball]`、`y_zone=F.ZONE_ID[ball]`），与"开不开"无关；共享层 24 维装不下 80 号身份 → tail_acc 仅 0.344；关掉后 OOS AUC 0.4994→0.5011、IS 0.5297→0.6212。 | 删掉两个辅助头（`aux_w=0` 设为默认），或改成真正相关但可用的辅助目标（如"本期开奖号码的覆盖率"这类期级任务）。 |
| 6（中） | `ml.py:562-563` | `ok.sum()<500 → raise RuntimeError("OOF 行数不足")` 会让整个 backtest 记 errors（现在没触发，是因为 lookback=600 够长；`lookback` 被 `ml.py:476` 截到 ≤600 后，早期 upto 会踩到）。 | 降级为"基模型等权平均 + 标记 fallback"，与 `ml.py:582-584` 的 ptp 兜底同一策略，并让 `fallback_hits_` 可查。 |
| 7（低） | `ml.py:162-174` | `_cat_matrix` 每次预测都重建 DataFrame + 两次 `pd.Categorical`（0.033s/期），200 步纯构表 ≈ 7s；且 CatBoost 的 `cat_features` 用列名，各调用间类别空间独立。 | 预先编码 tail/zone 为 int 列并缓存，DataFrame 复用；或改用 `Pool` 一次构建。 |
| 8（低） | `ml.py:476` | `self.lookback = min(lookback, params.get("lookback", 600))` 让传 >600 的 lookback 静默失效，文档未说明（与 `ml.py:47` 的默认参数形成"看起来能调、其实不能"的坑）。 | 去掉 `min` 或改成显式告警；参数校验时 `raise ValueError`。 |
| 9（低） | `core/leak_check.py:25-26` | 现成 `run leak` 只对同一点二次调用 `scores`（第二次直接命中缓存），只能证明 `_predict` 不读未来，**无法发现 `_build_dataset` 的特征层泄露**（本审计靠独立 `ref_feats` 才验证）。 | 把"只读 `m[:p]` 重算 `_build_dataset` 并比对 Xpred"加入 `leak_check`。 |

（严重度依据：1–3 直接决定样本内外落差与可解释性；4–6 影响结论可信度但不改变"无效"；7–9 是工程/工具缺陷。）

---

## 即使修好也无效的理由

1. **数据本身没有可学的条件结构。** 每期独立均匀，`P(开|上期开)=P(开|上期未开)=0.2500`（z=0.03）；邻号、同尾、同区、共现的 lift 全在噪声内（`reports\审计_markov.md`）。任何特征向量的条件分布在不同期之间不变 → 贝叶斯最优 AUC 恰为 0.5，这是理论上限，与模型无关。
2. **14 维特征的有效秩只有 8，且都是"过去频率的平滑重排"。** 它们描述的是同一件事（近 5/10/30/100 期频率、遗漏、压力、间隔），对 i.i.d. 序列不携带下期信息；`is_prime`/`last1` 的号级部分是固定偏置。修掉冗余只是让模型更快地收敛到 0.5。
3. **实测已经给出上限。** 5 个方法的 OOS AUC 0.4866–0.4994，95% CI 全部覆盖 0.5，置换 p 0.52–0.91；60 期可检测效应 0.018，即使真有 0.01 的 AUC lift 也检测不到，而 0.01 AUC ≈ 0.05 个命中/期，远低于 0.5 的有效阈值。
4. **200 期回测的命中全部在噪声内。** multi_task 5.085 / xgboost 5.045 / rf 4.99 / catboost 4.97 / stacking 4.855，相对 5.00 的偏差 −0.145 ~ +0.085，200 期 se ≈ 0.12–0.13，无一达 2σ；`backtest.json` 的 mean_auc 0.4939–0.5027 同样覆盖 0.5。
5. **缺陷 1–9 修完的效果只是"把 OOS 从 0.487 抬到 0.500"。** 容量缩小、特征去冗余、概率标定、OOF 对齐、删辅助头，这五件事的方向都是"减少过拟合"，而 OOS 已经在 0.5 下方，减少过拟合只能让它更接近 0.5，不能越过它——数据里没有 0 以上的信息可提取。
6. **想真正验证"有没有信号"，正确的做法不是调 ML，而是提高检验功效**：用 ≥1000 期滚动窗口、每期 20 个号的配对检验、以及对固定特征做单变量 AUC 扫描；在本项目已确认的 i.i.d. 前提下，这些检验的期望结论仍是"无信号"。ML 家族应作为"已判定无效"归档，而不是继续调参。

---

## 附：数字溯源规则

1. 正文每个数字后的括号是 `reports\_audit_ml.json` 的键路径；三位/四位小数的显示值都是该键原值的四舍五入（例：`0.487 ← auc.random_forest.oos_auc = 0.4866`、`0.998 ← redundancy.high_corr_pairs_abs_ge_0.8[0].pearson = 0.9981`、`3.2 ← capacity.model_capacity.random_forest.rows_per_leaf_actual = 3.203`）。校验脚本对这 334 个数字 token 逐个做「与 JSON 某值之差 ≤ 显示精度一半」的匹配，未匹配项只剩下面第 3 条的派生量与第 4 条的行号。
2. `0.8`（|r| 阈值）、`0.25`/`0.5`/`0.1`/`0.125`（真实正例率、q、随机基线）、`600`/`300`/`60`/`48000`（窗口与行数）均来自常量或定义，已在正文注明出处。
3. 三个派生量：`418.04s` = `runtime.backtest_json` 五个 `elapsed_s` 之和（19.76+10.88+170.52+121.42+95.46）；`≈7 分钟` = 418.04/60；`0.01 AUC ≈ 0.05 命中/期` = 0.01×20×0.25×1（AUC 转命中数的线性估计）。`30720`/`9600`/`7680`/`1315` 直接对应 `capacity.model_capacity.*` 的 `max_leaves_depth_cap` / `params`。
4. 形如 `ml.py:255-258`、`core/leak_check.py:25-26` 的数字是**源码行号**（缺陷定位），不是测量值，JSON 中不含也不应含。
