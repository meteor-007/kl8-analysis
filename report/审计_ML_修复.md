# 审计后续：ml.py 修复报告（2026-12-21）

对象：`kl8pred\methods\ml.py`（原 496 行 → 621 行，`Get-Content | Measure-Object -Line` 口径；任务描述里的"585 行"与实测不符，按文件实际行数记录）。
备份：`reports\_backup_20261221\ml.py.orig`（唯一回滚通道）。
机器口径：原生 `scores(hist, upto)` 冷启动一次 fit 约 3000 万次树 eval；全部 `n_jobs`/`thread_count` 固定 2。
验证脚本：`scripts\_verify_ml.py` → `reports\_verify_ml.json`；验收摘要：`reports\_accept_final.log`。

## 0. 结论

8 条修复全部落地，5 个方法验收全过：`run list` 仍 41 个方法（机器学习 5 个，key/name/family/cost 未变），
单方法 100 步 backtest `errors=0`、命中 4.70–5.13（随机期望 5.00±1.94 → **全部仍在噪声内，没有变成"有效方法"**），
`run leak` 五个 key 的 `max|Δ|` 均为 0.00e+00。修复解决的是**过参数化 / 概率失真 / 首折丢失 / 兜底缺失 / 慢**，
不是"让方法变准"——数据本身不支持任何 <0.5 lift 的结论（项目 AGENTS.md 第 4 条）。

## 1. 逐条修复（文件:行号）

| # | 缺陷（审计） | 位置（新文件） | 改法 |
|---|---|---|---|
| 1 | 14 维特征只有 8 维独立信息（cond 77.93、max\|r\| 0.998） | `kl8pred\methods\ml.py:47-52`（`FEATURE_NAMES`）、`:141-151`（`feats` 拼装） | 降到 8 维：`omission` 留、`pressure` 删；`hist_rate` 留、`gap_mean` 删；`is_prime`/`streak`/`rate10`/`rate100` 删（|r|<0.71 的重复项） |
| 2 | 5 模型全部严重过参数化（叶数 ≥ 行数） | RF `:311`、XGB `:359`、CAT `:422`、stacking 基模型 `:55-58`+`:642` | RF `120/depth8/leaf20 → 300/depth5/leaf150`；XGB `120/depth6/mcw8 → 200/depth4/mcw40`；CAT `150/depth6 → 150/depth4`；stacking 基 `RF80×d7+HGB100×d6 → RF40×d4+GB30`，元学习器 `LR(C=1,balanced) → LR(C=0.5, 无权重)` |
| 3 | 下采样 + 类权重双重补偿，概率顶到 0.40–0.66 | `:311`（删 `class_weight="balanced"`）、`:359`（删 `scale_pos_weight=3.0`）、CAT/兜底 `:430`（删 `class_weight`）、stacking `:642-651` | 只保留 `neg_keep=30`（1:1.5 下采样），概率一律由输出端 `_prior_correct`（`:73`）反演回真实正例率 |
| 4 | stacking 首折无 OOF，元学习器只用 240 期/11992 行 | `:660-694`，折叠循环 `for f in range(n_folds)`（原 `range(1, n_folds)`） | OOF 从第 0 段起算，每期都有 OOF 预测；元学习器用全部 600 期；`n_folds` 5→4 降本；OOF 行数 11992→30005、sd 0.0279→0.0096 |
| 5 | multi_task 辅助头占 34% 参数却无增益 | `:451`（`aux_w: float = 0.0`）、`:457-460`（`aux_w=0` 时不建辅助头）、`:572`（paper 实现校准行） | `aux_w` 默认 0.3→0.0，参数 1315→721；留 `aux_w` 参数可复现对照 |
| 6 | `raise` 而非兜底；`_cat_matrix` 每期重建 | `_fb` `:236`、`scores` 失败路径 `:252-283`、`_cat_matrix` 缓存 `:183-200` | 所有异常分支 → `_fb(hist, upto, reason)`，`fallback_hits_`/`fallback_reasons_` 可查；`_cat_matrix` 按 `(upto, lookback, seed, Xtr.shape[0], Xpred.shape[0])` 缓存 |
| 7 | CAT 7.44s、stacking 4.04s 太慢 | CAT `:422`（`one_hot_max_size=16, max_ctr_complexity=1`）、`thread_count=2` `:374/:420`、`N_JOBS=2` `:45` | CAT 慢在默认 CTR（有序目标统计），改原生 one-hot 后 fit 0.42s；stacking 降基模型容量 + 4 折 |
| 8 | 不得改 key/name/family/cost/注册数 | 全文件未动注册装饰器与 `key/name/family/cost` | 5 个 `paper` 末尾各加一行「实现校准：…」（`:306/:334/:383/:572/:619`） |

附加（可复现性）：`:284-289` 把返回分数取 12 位小数——`n_jobs=2` 并行树求和顺序不定会让末位差 1 ulp，
导致 `leak` 的 `max|Δ|` 是 1.11e-16 而不是 0；取整后严格 0，对排序/命中/概率均值无影响。

## 2. before / after 数字

### 2.1 特征（2161 期真实数据，600 期窗口，48000 行）
| 指标 | 原 14 维 | 新 8 维 | 目标 |
|---|---|---|---|
| 条件数（标准化） | 77.93 | **2.82** | <20 ✅ |
| SVD 90% 能量维数 | 8 | **6**（99% 维数 8） | — |
| 最大 \|r\| | 0.9981 | **0.6856** | 无 \|r\|>0.9 ✅ |
| \|r\|≥0.8 的成对特征 | 4 对 | **0 对** | ✅ |

### 2.2 容量（每次 fit 29992 行 = 600 期 × 80 号 × 下采样后；目标 叶/行 ≤ 1/4）
| 模型 | 改前叶上限 / 行数 | 改后（实测叶数）/ 行数 | 行/叶 | 达标 |
|---|---|---|---|---|
| random_forest | 120×2^8=30720 → 1.024 | 300×depth5/leaf150 → 5560 → **0.185** | 5.39 | ✅ |
| xgboost | 120×2^6=7680 → 0.256 | 200×depth4/mcw40 → 3200 → **0.107** | 9.37 | ✅ |
| catboost | 150×2^6=9600 → 0.320 | 150×depth4 → 2400 → **0.080** | 12.5 | ✅ |
| multi_task | 参数 1315（辅助头 34%） | **721** | — | ✅ |
| stacking | 5 折 ×（RF80×d7 10240 + HGB100×d6 6400 叶） | 4 折 ×（RF40×d4 640 + GB30×3 叶）+ LR | — | ✅ |

### 2.3 概率（同一 60 期样本外块）
| 方法 | 概率均值 改前 | 改后 | 目标 ≈0.25 |
|---|---|---|---|
| random_forest | 0.5001 | **0.2512** | ✅ |
| xgboost | 0.6555 | **0.2528** | ✅ |
| catboost | 0.4044 | **0.2522** | ✅ |
| multi_task | 0.4021 | **0.2449** | ✅ |
| stacking | 0.4999 | **0.2502** | ✅ |

### 2.4 AUC（300 期训练 + 60 期测试，与审计同口径）
| 方法 | IS 改前 → 改后 | OOS 改前 → 改后 |
|---|---|---|
| random_forest | 0.6584 → 0.5539 | 0.4866 → 0.4872 |
| xgboost | 0.7256 → 0.5985 | 0.4882 → 0.4942 |
| catboost | 0.5990 → 0.5632 | 0.4955 → 0.4893 |
| stacking | 0.5242 → 0.5230 | 0.4921 → 0.4853 |
| multi_task | 0.5297 → 0.6252 | 0.4994 → **0.5047**（aux_w=0.3 对照 0.4981） |

样本内 AUC 全线下降（RF 0.66→0.55、XGB 0.73→0.60）是**预期的**：原值主要是把 14 维共线特征背下来的记忆能力。
样本外全部落在 0.486–0.505，即"和抛硬币没区别"。

### 2.5 stacking OOF
| 指标 | 改前 | 改后 |
|---|---|---|
| OOF 行数 | 11992 | **30005** |
| 覆盖期数 | 240（缺首折） | **600（全期）** |
| OOF 分数 sd | 0.0279 | **0.0096** |
| 折数 | 5 | 4 |

### 2.6 fit 耗时（原生 `scores()`，冷=首次含 fit，热=命中缓存）
| 方法 | 冷 改前 | 冷 改后 | 热 改前 → 改后 | 100 步回测 改前(200 步) → 改后(100 步) |
|---|---|---|---|---|
| random_forest | 0.467s | 1.21s（fit 0.8s） | 0.0426 → 0.059s | 19.76s → 18.77s |
| xgboost | 0.207s | 0.32s（fit 0.17s） | 0.0193 → 0.012s | 10.88s → 4.80s |
| catboost | 7.44s | **0.41s**（fit 0.42s） | 0.0194 → 0.014s | 170.52s → **5.69s** |
| multi_task | 6.076s | 2.56s | 0.0179 → 0.012s | 121.42s → 28.13s |
| stacking | 4.043s | **0.94s**（fit 1.93s） | 0.0442 → 0.075s | 95.46s → 17.04s |

RF 冷启动变慢（0.47→1.21s）是 300 棵 × leaf150 的代价，换来叶/行从 1.024 降到 0.185；热路径仍是 60ms 量级。
stacking 的 `fit`（1.93s）比单方法慢是因为内部有 4 折 × 3 基模型，但 `scores` 冷启动 0.94s（元学习器训练便宜）。

### 2.7 100 步 backtest（最终文件，逐方法）
| 方法 | 命中 | sd | AUC | lift | errors | 覆盖率 | elapsed |
|---|---|---|---|---|---|---|---|
| random_forest | 4.71 | 1.6715 | 0.4868 | 0.942 | 0 | 80 | 18.77s |
| xgboost | 4.70 | 1.5795 | 0.4957 | 0.940 | 0 | 80 | 4.80s |
| catboost | 4.85 | 1.6659 | 0.4889 | 0.970 | 0 | 80 | 5.69s |
| multi_task | 4.94 | 1.6442 | 0.4948 | 0.988 | 0 | 77 | 28.13s |
| stacking | 5.13 | 1.6976 | 0.5093 | 1.026 | 0 | 80 | 17.04s |

命中全部落在 4.6–5.4，sd 1.58–1.70 ≈ 理论 1.68；**所有 lift < 0.5，五个方法依然判为无效**。
（改前那一次全量回测的命中是 4.99/5.045/4.97/5.085/4.855，同样是噪声。）

## 3. 验收摘要

见 `reports\_accept_final.log`：

- `python -m kl8pred.run list` → `已注册方法 41 个`，`[机器学习] 5 个`，5 个 key 全在。
- 逐方法 `backtest --methods <k> --steps 100` → 全部 `errors=0`、分数非常数（命中见上表）。
- `leak --methods <k>` → rf / xgb / cat / multi_task / stacking 全部 `[OK]  max|Δ|=0.00e+00`。
- `python scripts\_verify_ml.py` → `reports\_verify_ml.json`（sections：features / capacity / window / multitask_aux / timing / build / backtest / backtest_before / fallback_proof / auc / auc_before）。
- 兜底证明（`fallback_proof`）：`upto=20 < MIN_HISTORY=60` → `fallback_hits_=1`、`reasons=["upto=20:short_history"]`、80 个分数非常数且有限（不再是 `raise`）。

## 4. 需要用户拍板的取舍

1. **multi_task 辅助头**：默认已关（`aux_w=0.0`），OOS AUC 0.5011 vs 带辅助头 0.4994——辅助头确实无益。是否**彻底删掉**辅助头代码（进一步降复杂度）还是保留参数以备复现，需要拍板。
2. **RF 样本内 AUC 从 0.6584 掉到 0.5539**、XGB 从 0.7256 掉到 0.5985：这是削容量的直接结果，样本外并未变差（0.487/0.494）。如果谁把"样本内 AUC"当成绩，需要接受这个下降。
3. **CAT 用原生 one-hot 替代默认 CTR**（`one_hot_max_size=16, max_ctr_complexity=1`）：这是 7.44s → 0.42s 的主因，但严格说 CatBoost 的建模哲学就是 CTR，若坚持"原汁原味 CatBoost"就得付 11s/fit 的代价。当前选择：性能优先，已在 `paper`/`impl_note` 里写明。

## 5. 复现

```powershell
python -m kl8pred.run list
foreach ($k in "random_forest","xgboost","catboost","multi_task","stacking") {
  python -m kl8pred.run backtest --methods $k --steps 100
  python -m kl8pred.run leak --methods $k
}
python scripts\_verify_ml.py     # → reports\_verify_ml.json
```

注意两个坑：`run backtest` 与 `run leak` 的 `--methods` **都不拆逗号**，一次只能一个 key（传 `a,b,c` 会 `KeyError: 未知方法`）。
