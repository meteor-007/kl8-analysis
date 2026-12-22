# kl8pred · 快乐8 预测分析方法库（27 项需求 → 29 个方法 + 12 个完整版扩展 = 41 个）

把 27 种常见的"彩票预测"技术全部实现成**同一契约、可回测、可复现**的方法库，用来回答一个具体问题：
**这些方法能不能真的提高命中数？** 结论先放这里 —— 不能（见 `report/报告.md` 与本文第 5 节）。

```
kl8pred/
├── core/
│   ├── data.py            # History：期号/日期/升序/出球顺序/开奖矩阵，切片不泄露未来
│   ├── contract.py        # Method 契约 + @register 注册表（29 个方法）
│   ├── features.py        # 公用特征：遗漏、频次、衰减频次、区间、邻号、余数、尾数、共现、转移、连开
│   ├── evaluate.py        # 走查回测：mean_hits / lift / AUC / 稳定性 / 覆盖
│   ├── leak_check.py      # 无泄露自检：截断历史后同一次打分必须一致
│   └── methods_loader.py  # 按模块自动装载 methods/*
├── methods/
│   ├── statistical.py     # 12 法（统计与概率）
│   ├── markov_full.py     # 3 法（马尔可夫完整版：真 k 阶 / 集合层 / 似然加权混合）
│   ├── markov.py          # 4 法（一/二/三/高阶马尔可夫）
│   ├── metaheuristic.py   # 3 法（PSO / 模拟退火 / 遗传算法）
│   ├── ml.py              # 5 法（随机森林 / XGBoost / CatBoost / 多任务 / Stacking）
│   └── deep.py            # 5 法（LSTM / DCGAN / Attention-LSTM / DBN / Transformer+GAN）
├── report.py              # Markdown 报告 + 对比图 + Excel
└── run.py                 # CLI：list / backtest / predict / report / leak
```

## 1. 统一契约（所有方法必须遵守）

```python
class Method:
    key: str            # 注册名，如 "markov2"
    name: str           # 中文名，如 "二阶马尔可夫链"
    family: str         # stat / markov / meta / ml / deep
    needs_order: bool   # 是否需要出球顺序（本库方法都不需要）
    cost: str           # low / mid / high，决定默认回测步数

    def scores(self, hist: History, upto: int) -> np.ndarray:
        """看到第 upto-1 期为止（hist 里 upto 之后的期必须当作不存在），
        返回长度 80 的分数；分数越高越看好。取前 20 个为推荐。"""
```

- 数据一律**时间升序**，`hist.slice_until(upto)` 得到"只含过去"的视图；任何方法都不许越界取 `upto` 及之后。
- 内部算法可以随意（numpy / sklearn / xgboost / catboost / torch），只要求**确定性**（固定种子）与**不抛异常**（异常时降级为频次分并记 `last_error_`）。
- 新增方法：在 `methods/*.py` 里 `@register` 一个类即可，CLI 自动可见。

## 2. 用法

```bat
python -m kl8pred.run list                              :: 列出 29 个方法（含原理说明）
python -m kl8pred.run backtest --methods all --steps 0   :: 统一回测；0=按成本自动分配（深度60/树与元启发式100/统计200）
python -m kl8pred.run backtest --methods lstm markov1 --steps 200
python -m kl8pred.run leak     --methods all             :: 无泄露自检（29/29 通过）
python -m kl8pred.run predict  --methods all             :: 下一期 20 码共识，写 report/next_prediction.json
python -m kl8pred.run report                             :: report/报告.md + chart_compare.png + 回测报告.xlsx
```

产出（`report/`）：`backtest.json`（逐方法明细）、`报告.md`、`chart_compare.png`、`回测报告.xlsx`、`leak_check.json`、`next_prediction.json`。

## 3. 27 项需求 → 29 个 key

| # | 需求 | key | # | 需求 | key |
|---|---|---|---|---|---|
| 1 | 冷热号分析 | `hot_cold` | 15 | CatBoost | `catboost` |

> **扩展：`hot_cold_v2`（冷热号分析法·完整版）** 不属于原 27 项，是对第 1 项的实现升级：五档分组名单 + 追热/抄底双策略按 12:8 配比 + `rate5-rate10` 冷热轮动 + 8 分区每区最多 4 个的均衡约束。`scores()` 返回的即最终选号结果（选中 20 码 9.0 起步），因此它的命中数就是完整策略的真实命中；近 30 期复核见 `report\hot_cold_v2_近30期.md`。

> **扩展：马尔可夫完整版（`kl8pred/methods/markov_full.py`）** 补上审计指出的三处简化：`markov_k` 用 2^k 真联合状态 + BIC 定阶（实测 30/30 选 k=1，因为数据是 iid）；`markov_set` 用上期集合结构（自身/邻号/同尾/同区）作上下文；`markov_mix` 按最近 120 期外推似然 softmax 加权，替换写死的 0.75/0.25。三者 200 期命中 5.085 / 4.930 / 4.880，详见 `report\审计_markov_完整版.md`。

| 2 | 超几何分布 | `hypergeometric` | 16 | LSTM | `lstm` |
| 3 | 朴素贝叶斯 | `naive_bayes` | 17 | GAN(DCGAN) | `dcgan` |
| 4 | 回归均值 | `mean_reversion` | 18 | Attention-LSTM | `attention_lstm` |
| 5 | 组合分析 | `combination` | 19 | DBN | `dbn` |
| 6 | 蒙特卡洛 | `monte_carlo` | 20 | PSO | `pso` |
| 7 | 空间分布筛选 | `spatial` | 21 | 模拟退火 | `sa` |
| 8 | 定位质合数动态分析 | `prime_composite` | 22 | 遗传算法 | `ga` |
| 9 | 夹号分析 | `clamp_number` | 23 | 加权评分 | `weighted_score` |
| 10 | 连号和余数轮动 | `serial_remainder` | 24 | 多任务学习 | `multi_task` |
| 11 | 离散系数 | `dispersion` | 25 | 集成学习 Stacking | `stacking` |
| 12 | 马尔可夫链 | `markov1`/`markov2`/`markov3` | 26 | 高阶马尔可夫链 | `markov_high` |
| 13 | 随机森林 | `random_forest` | 27 | Transformer+GAN | `transformer_gan` |
| 14 | XGBoost | `xgboost` | | | |

逐条做法与回测口径的完整说明见 [`docs/27法对照表.md`](../docs/27法对照表.md)。

## 4. 回测口径（为什么不能只看命中数）

- **随机期望 = 5.0**：每期从 80 个号里选 20 个，开出 20 个，命中数服从超几何分布，期望 `20×20/80 = 5.0`，标准差 ≈ **1.69**。
  单期命中 8 个完全可能是运气；**必须看多期均值的置信区间**。
- **走查（walk-forward）**：`upto = N-steps .. N-1`，每期只用当期之前的数据打分，预测当期，与真实开奖比对。
- **AUC**：把"开出号"与"未开号"的分数做秩检验，0.5 = 无区分度。这是比命中数灵敏得多的信号指标。
- **稳定性**：相邻两期推荐集合的 Jaccard；**覆盖**：整个回测里被推荐过的不同号码数（太低说明方法躺在少数号上不动）。
- **无泄露自检**：`scores(hist, t)` 与 `scores(hist.slice_until(t), t)` 必须完全一致 —— 29 个方法实测 max|Δ| ≤ 2.2e-16。

## 5. 回测结果（2026-12-21，2161 期，29 法全覆盖）

| 族 | 方法数 | 平均命中 | 平均 lift | 平均 AUC |
|---|---|---|---|---|
| 统计与概率 | 12 | 5.01 | 1.00× | 0.500 |
| 马尔可夫链 | 4 | 4.91 | 0.98× | 0.495 |
| 元启发式 | 3 | 4.90 | 0.98× | 0.498 |
| 深度学习 | 5 | 4.84 | 0.97× | 0.486 |
| 机器学习 | 5 | 4.75 | 0.95× | 0.482 |

- 最高：定位质合数动态分析法 5.16（95% CI 4.93~5.39），AUC 0.505 —— 区间跨 5.0。
- 最低：CatBoost 4.48（CI 4.07~4.90），AUC 0.477 —— 也不是"明显变差"，同样在噪声内。
- **95% 区间整体高于 5.0 的方法：0 个；AUC > 0.52 的方法：0 个。**
- 简图：`report/chart_compare.png`。

## 6. 实现细节备忘（踩过的坑）

1. **`LogisticRegression` 默认 `tol=1e-4`** 会在初值点判定收敛 → 系数全 0 → 恒输出 0.5。小信号场景必须 `tol=1e-8`。
2. **静默兜底会伪装成"有效果"**：方法内部 `except` 返回频次分时，回测照样出数字。本库两道防线：
   `evaluate.backtest` 遇到**常数分数**直接抛错（`分数为常数（疑似内部异常被静默兜底）`）；
   各族方法自带 `fallback_hits_` / `last_error_` 计数器，可事后查"这轮回测有没有偷偷降级"。
3. **元启发式的样本内高分是选择偏差**：600 次评估里取最大，in-sample 能到 5.50，样本外回落到 4.6~4.9 —— 是"在噪声里挑最大"的典型假象。
4. **深度模型缓存换速度**：`upto - trained_upto >= 20` 才重训，所以稳定性 0.83~1.0、覆盖 24~38（相邻期预测几乎不变）。要更"活"就把 `retrain_gap` 调到 5，代价是回测耗时约 ×3。
5. **AUC 的 0 基索引坑**：号码是 1..80，做 mask 时忘了 `-1` 会越界并静默少算样本（已在 `evaluate._auc` 修掉）。

## 7. 结论（写给做决策的人）

快乐8 每期独立同分布，理论期望命中恒为 5.0（`hot_cold_v2` 长窗口 5.06，同样在随机区间内）。41 个方法、5 个族、从线性统计到 GAN，
**没有一个能在样本外把期望命中推离 5.0，也没有一个的 AUC 稳定超过 0.52**。
这套库的真正价值不是"预测"，而是：**用同一口径快速证伪任何新想法**——
任何声称有效的方法，只要通不过 `leak` 自检、或均值区间跨过 5.0，就可判定为噪声。

## 8. 逐法审计（2026-12-21，8 路并发完成，41 法全覆盖）

分两批各 4 路并发：第一批审 16 个方法（遗漏回补 / 理论概率 / 元启发 / 结构族）做「简化点 → 数据证据 → 完整版 → 前后对照」；
第二批审 10 个方法（ML 树 3 + ML 集成 2 + 深度时序 2 + 深度生成 3）做「泄露探针 → 容量/样本比 → 选择偏差 → 模式坍塌」。
全部共享 `scripts\audit_kit.py`（`run / leak / band / random_band`），10 个方法总耗时 25 分钟；结论与铁证汇总在 **`report\审计_总表.md`**（含 9 项数据层检验、正对照、第六节 ML/深度补章）。核心结论：

- 所有家族失效的根因一致：**「遗漏越大越该回补」「热者恒热」「结构有偏好」三个前提被数据逐条否掉**（遗漏→开出 r=+0.0009；区计数超几何 p=0.973）。
- 8 个审计完整版（`*_v2`、`mc_v2`、`meta_regularized`）已登记，全部 `leak max|Δ|=0`、落在 200 期噪声区间 4.78–5.23。
- 正对照证明实现没问题：在**注入结构**的合成数据上 `spatial_v2` 能拿 8.10 / AUC 0.724，换回真实数据立刻回 5.0。
- 最后两条未否证方向已于同日关闭：**出球顺序**（20×80 位置分布置换 p=0.801、同位同号 z=0.37、有序特征回测 5.025≈随机）与**长程/跨期结构**（880 个 p 值 FDR q<0.05 = 0、跨期重合 max|z|=2.40、≥100 期滞后回测 4.76/5.02）。
- ML/深度族：10 法 `leak max|Δ|≤1.11e-16`（**无训练期泄露**），但命中 4.58–5.10、AUC 0.482–0.506，全在随机 95% 区间内。真实问题全是工程缺陷：选参窗覆盖评估窗（200 期窗 30%、80 期窗 75%）、负采样按行位置翻转 50%、`retrain_gap=20` 造成「高稳定」假象、lstm 塌陷到 0.25 常数解（BCE 增益 ±0.2%）、RBM 重建劣于常数基线（`pretrain_ok=false`，DBN 实为随机 MLP）、GAN 判别器不参与打分。
- 至此 **41 个方法、六条路线（结构/理论/元启发/遗漏/顺序/长程）全部否证**，见 `report\审计_总表.md` 第四、五、六节。

### 8.1 修复复测（2026-12-21 16:16，5 个新 key，方法库 41 → 46）

把审计指出的 4 类工程缺陷真修了一遍，**不改原文件**（新增 `methods\ml_next.py`、`methods\deep_next.py`，避免与并行会话冲突）：

| 新 key | 修掉什么 | 关键证据 | 200 期 / AUC |
|---|---|---|---|
| `xgb_clean` | 选参窗覆盖评估窗 | 网格只在 ≤1700 期做，评估窗 1961–2160 重叠 0 期；负采样翻转率 49.95%→0.00% | 4.960 / 0.5014 |
| `stacking_clean` | 120 期黑洞 + 分数过平 | OOF 覆盖 600/600（旧 480/600）；分数极差 3.3× | 5.025 / 0.5028 |
| `lstm_v2` | 塌陷到 0.25 常数解 | listwise CE 4.0852 vs 地板 4.3820（−6.8%）；BCE 0.4446 vs 0.5623（−20.9%） | 4.965 / 0.4946 |
| `dbn_v2` | RBM 预训练失效却静默使用 | 重建 MSE 0.2453 仍 >0.1875 → 明确 `pretrain_ok=False` 并降级单层监督 | 4.995 / 0.4954 |
| `dcgan_v2` | 判别器不参与打分 | `0.5·z(G)+0.5·z(D贡献)−0.5·z(采样std)`，D 贡献 ptp=0.2154 真进排序 | 4.970 / 0.5037 |

五个修好后的方法 **leak 全 `max|Δ|=0`**，但命中 4.96–5.03、AUC 0.495–0.504，**全部仍在随机 95% 区间内**。
结论：缺陷从「实现层」修成了「数据层」——训练集损失显著下降而样本外纹丝不动，说明此前的「无效」不是被实现缺陷掩盖的假阴性。
明细：`report\修复复测_ML.md`、`report\修复复测_深度.md`。
