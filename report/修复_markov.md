# markov 家族 4 方法修复报告（markov1 / markov2 / markov3 / markov_high）

- 日期：2026-12-21
- 改动文件：**只有** `kl8pred\methods\markov.py`（其余文件一字未动）
- 备份：`reports\_backup_20261221\markov.py.orig`（修复前 13 113 B）
- 回测产物：`reports\_verify_markov.json`（`--out` 指定，未覆盖 `reports\backtest.json`）
- key 名与数量不变：`markov1` / `markov2` / `markov3` / `markov_high` 仍在，`run list` 仍是 **46** 个方法（`load_errors={}`）
- 契约：四方法均继承 `Method`、`@register`、只实现 `scores(hist, upto)`，只读 `hist.mask[:upto]`；无全局可变状态（`KAPPA_GRID` 为只读常量网格）；内部异常一律走 `_note_fallback` → `_fallback`，`fallback_hits_` 可查（本次 200 期全部为 0）

## 1. 结果表

修复前后同为 **最近 200 期**（steps=200，同一窗口、同一随机期望 5.00/20），修复前数字取自 `reports\backtest.json`（2026-12-21T16:18:39）。

| key | 修掉的缺陷 | 修法（本次实现） | 修复前 命中 / AUC | 修复后 命中 / AUC | leak max\|Δ\| | fit 秒（200 期 / 单期） |
|---|---|---|---|---|---|---|
| `markov1` | 高阶上下文被压成 1 bit；输出的是概率差，量纲不可解释 | 真一阶转移：上下文 = 该号上期状态 × 「上期全表开出数」分档（Laplace/Beta α=2 平滑，**实测该分档在所有期退化 = 1 档**，故等价于纯一阶）；输出 log-odds + Σ=20 校准 | 4.780 / 0.4938 | **5.265 / 0.5027** | 0.00e+00 | 1.07 s / 5.4 ms（修前 0.22 s） |
| `markov2` | 二阶信息丢失；固定权重 | 上下文 = 该号上两期状态（4 种）的 Beta-Binomial **后验均值**，向一阶做收缩，收缩强度 κ 由**边际似然网格**每期自选（不写死） | 4.935 / 0.4930 | **5.220 / 0.5025** | 0.00e+00 | 2.59 s / 13.0 ms（修前 0.35 s） |
| `markov3` | 同上，且缺集合/空间上下文 | 上下文 = 三阶状态模式（8）×「同区 8 格上期开出个数」3 档 = **24 格**；同样向二阶收缩（κ 网格自选） | 5.090 / 0.4966 | **5.195 / 0.5018** | 0.00e+00 | 7.35 s / 36.8 ms（修前 0.54 s） |
| `markov_high` | 自适应阶数恒停在 6（准则失效）；混合权重写死 0.75/0.25 | 真 `2^k` 联合状态，`k=1..6` 逐期算 **BIC = −2·LL + p·ln N** 定阶（存 `last_k_` / `last_bic_`）；权重改为 **`w_k ∝ exp(LL_tail_k)`**，`LL_tail` 是尾窗 200 期的 prequential 样本外对数似然（存 `last_weights_` / `last_ll_`） | 5.015 / 0.4987 | **5.260 / 0.5027** | 0.00e+00 | 14.52 s / 72.6 ms（修前 1.30 s） |

补充实测（`scripts\_verify_markov.py probe`，upto=2160）：

| key | Σp（sigmoid 后） | 分数极差 | fallback_hits_ | 内部状态 |
|---|---|---|---|---|
| markov1 | 20.000 | 6.219 | 0 | `last_bins_=1` |
| markov2 | 20.000 | 6.277 | 0 | `last_kappa_=2968.9` |
| markov3 | 20.000 | 6.207 | 0 | `last_kappa_=4096.0`（上界）、`last_kappa2_=2968.9`、`last_bins_=3` |
| markov_high | 20.000 | 6.219 | 0 | `last_k_=1`、`last_mix_k_=1`、`last_weights_={1:0.999979, 2:2.1e-05, 3..6:0}` |

`errors` 全部为 `[]`（200 期 0 异常），`fallback_notes` 全部为 `None`。

## 2. 逐条对应任务要求的五项修法

1. **markov1 真一阶转移 + 全局校准量 + Laplace 平滑 + log-odds**：已实现。上下文取「该号上期状态 × 上期全表开出数分档」；分档用历史分位（去重后实测只剩 1 档，因为**快乐8 每期恒开 20 个**，这个校准量必然退化，属数据事实不是实现缺陷）。`p = (hit + α·prior)/(cnt + α)`（α=2，prior 用窗口边际），输出 `logit(p[state_j, j])` 再 Σ=20 校准。
2. **markov2 Beta-Binomial 后验均值 + 按样本量自动收缩**：已实现。先算一阶 `p1`，再算 4 状态计数 `(cnt,hit)`，`p = (hit + κ·p1)/(cnt + κ)`；κ 不在回测里调，而是在 `KAPPA_GRID = geomspace(0.5, 4096, 29)` 上**每期**用 Beta-Binomial 边际似然选（第 17 章公式：log B(h+κp₁, n−h+κ(1−p₁)) − log B(κp₁, κ(1−p₁))）。n≈500 时 κ=2969 对应权重 `w = n/(n+κ) ≈ 0.14`，即"二阶信息只占 14%，其余按一阶"。
3. **markov3 三阶模式(8) × 同区 8 格密度(3) = 24 格 + 收缩到二阶**：已实现。同区块 = `arange(80)//8`（每块 8 格），密度 = 该块上期开出个数，按历史分位分 3 档（实测 3 档有效）；24 格计数按样本量向二阶收缩，κ₂ 用同一边际似然法选（`last_kappa2_=2968.9`）。
4. **markov_high BIC 真定阶 + 样本外似然权重 + 删掉写死权重 + `last_k_` 可查**：已实现。BIC 用非空 (状态,号码) 格子数作参数个数（稀疏状态自动被惩罚，不会总选最大 k）；权重来自尾窗 200 期 prequential 对数似然 `w_k ∝ exp(LL_tail_k)`（等先验贝叶斯模型权重）。真实数据上 `last_bic_={1:196004.7, 2:197671.0, 3:201126.4, 4:208151.9, 5:222059.2, 6:248835.4}`，`last_ll_={1:−0.562709, 2:−0.563383, …, 6:−0.576451}` —— **准则有单调递增的分辨力**（不再恒停 k=6），只是数据把答案指向 k=1（ΔLL≈10.7 nats / 16 000 obs）。
5. **Σ=20 密度校准（全部 4 个方法都做了）**：`_calibrate` 用 `p = sigmoid(s/τ + b)`，τ=std(s)，二分 b 使 Σp = 20（60 次迭代，容差 1e-9）。实测四个方法 Σp 均 = 20.000000。**该变换对 s 是单调的，不改变排序**，所以命中/AUC 与校准前完全一致，只增加"分数可读成概率"这一层。

## 3. 功效自检：这些估计器到底有没有检测能力（关键证据）

只证明"真实数据上仍是噪声"不够 —— 还要证明**修完的估计器能检出真实存在的结构**，否则"无效"可能只是又一次实现缺陷。合成数据（每期恰开 20 个，用 0/1 加权无放回抽样生成，植入已知结构，`reports\_verify_markov_synth.json` 的副本见 `%TEMP%\mk_accept\synth.json`）：

| 合成数据 | 被检方法 | 200 期命中 | AUC | 内部状态 |
|---|---|---|---|---|
| 植入二阶结构（上期开、上上期未开 → 权重 ×e^1.4） | markov2 | **9.375** | **0.6540** | κ = **9.1** |
| 同一份二阶合成数据 | markov_high | **9.380** | **0.6538** | `last_k_ = 2` |
| 植入"同区热块 × 上期未开"结构 | markov3 | **6.190** | **0.5572** | κ = **32.9** |
| 植入"三阶全开模式 × 热区"（每期约 1 个号，极稀疏） | markov3 | 5.260 | 0.5086 | κ = 1740.2 |
| 纯随机对照（无结构，同边际） | markov2 | 5.050 | 0.5097 | κ = 3587.8（≈上界） |
| 纯随机对照 | markov3 | 5.105 | 0.5094 | κ = 3142.9（≈上界） |
| 纯随机对照 | markov_high | 5.125 | 0.5098 | `last_k_ = 1` |

结论：**κ 确实是"二阶/三阶结构有无"的判据**（有结构 9.1 / 32.9，无结构 3588 / 3143），markov_high 在有二阶结构时会自己选 k=2。真实数据上 markov2/markov3 的 κ 落在 2969 / 4096（上界）—— 不是实现失效，而是**数据里检不出状态间异质**（异质小于二项抽样噪声）。

## 4. 验收命令与输出（全部实跑）

```powershell
python -m kl8pred.run backtest --methods markov1 markov2 markov3 markov_high --steps 200 --out reports\_verify_markov.json
#   1 一阶马尔可夫链   5.26  1.053  0.503  稳定0.44 覆盖56  1.1s
#   2 高阶马尔可夫链   5.26  1.052  0.503  稳定0.44 覆盖55 14.5s
#   3 二阶马尔可夫链   5.22  1.044  0.502  稳定0.42 覆盖60  2.6s
#   4 三阶马尔可夫链   5.20  1.039  0.502  稳定0.39 覆盖64  7.3s
#   共耗时 25.5s，结果写入 reports\_verify_markov.json ；load_errors={}，errors=[]×4

python -m kl8pred.run leak --methods markov1      # [OK ] max|Δ|=0.00e+00  通过 1/1
python -m kl8pred.run leak --methods markov2      # [OK ] max|Δ|=0.00e+00  通过 1/1
python -m kl8pred.run leak --methods markov3      # [OK ] max|Δ|=0.00e+00  通过 1/1
python -m kl8pred.run leak --methods markov_high  # [OK ] max|Δ|=0.00e+00  通过 1/1

python -m kl8pred.run list                        # 46 个方法（4 个 markov 家族 key 均在，无装载失败）
```

## 5. 结论

1. **四个方法都已"名实相符"**：状态空间是真的 2^k 联合状态（不再是 1 bit 压缩），阶数选择有可核对的分辨力（`last_bic_` / `last_ll_` / `last_k_` / `last_weights_`），收缩强度与混合权重都由数据定（κ 网格 / 似然权重），四个方法都做了 Σ=20 校准，契约四件套（errors=0、leak=0、非常数、fallback_hits_ 可查）全部满足。
2. **修完后仍然全部落在噪声带内，判定无效**。修复后 200 期命中 5.195–5.265（随机期望 5.00，单期 sd≈1.94，200 期均值的 se≈0.137 → z≈1.4–1.9），AUC 0.5018–0.5027。以项目门槛衡量：
   - 命中 lift 分别为 +5.3% / +4.4% / +3.9% / +5.2%，即 **每期多中 0.195–0.265 个号，远低于 0.5 的门槛**；
   - `markov1` 5.265 与 `markov_high` 5.260 略高于 200 期 95% 带的上缘 5.24，但 z≈1.9（未做多重比较校正，且本次同时比较 4 个方法 + 多个窗口），且同一窗口修复前 markov1 只有 4.780 —— **窗口内 ±0.25 的漂移本身就在噪声量级**，不能算有效；
   - AUC 0.5027 的含义是"随机取一个开出号和一个未开号，开出号排名更高的概率比 0.5 高 0.27 个百分点"，等价于 80 号里平均排名提升约 0.1 位，没有实用价值。
3. **三阶/高阶没有额外信息**：markov2/markov3 的收缩强度 κ 被边际似然推到网格上界（2969 / 4096，即"向低阶收缩到底"），markov_high 的 BIC 与样本外似然都把答案指向 k=1（权重 0.99998）。换句话说，"1/2/3 阶差异几乎为零"在修复后**依然成立**，但原因已经从"实现把上下文压成 1 bit"换成了"数据里没有可检出的高阶结构"——这次有功效自检（合成数据 9.375 命中 / κ=9.1）作为反证，结论可信度比修复前高。
4. **代价**：markov_high 单期 72.6 ms（修前 6.5 ms），200 期 14.5 s；markov3 36.8 ms/期。均在 `cost=mid` 的可接受范围内，若需提速可减小 `ks`（例如 (1,2,3)）或 `eval_tail`。

## 6. 披露与未修项

1. **`markov1` 的"上期全表开出数"校准量必然退化**：数据里每期恒开 20 个（`mask.sum(axis=1)` 全期 2161 行全等于 20），所以这一维在任何分档下都只有一个取值。代码保留了这一维（分档函数会自动把档数压到 1 并记录 `last_bins_=1`），但没有可用的全局校准信息 —— **这不是实现缺陷，是快乐8 的规则决定的**。真正起作用的校准量是最后那步 Σ=20 密度校准。
2. **`markov_high` 在真实数据上退化为 markov1**：`last_weights_={1:0.999979, …}` 且 k=1 的估计量与 markov1 的球级估计同构，故两者 200 期命中/AUC 完全相同（5.26/0.5027，覆盖 55 vs 56，仅差极小权重的二阶项）。这是准则给出的结论，不是写死；合成数据上它会选 k=2 并拿到 9.38 命中，说明机制本身有效。
3. **markov3 的 24 格上下文对"三阶×密度"交叉信号功效偏低**：合成数据里植入极稀疏交叉结构（每期约 1 个号）时命中只到 5.260（κ=1740），改为植入较密的"同区热块"结构后 κ=32.9、命中 6.190。原因清晰：24 格 × 80 号在 ~1500 期窗口里每格仅 ~50 个样本，交叉信号样本量不足。**如实记录，未做进一步改造**（继续加格只会更稀疏）。
4. **副作用文件已还原**：`run backtest` 会强制写 `reports\last_backtest_path.txt`、`run leak` 会强制写 `reports\leak_check.json`（CLI 硬编码，无法用参数绕开）。已在运行前备份到 `%TEMP%\mk_side_effects\`，验收后**原样还原**（`last_backtest_path.txt` 内容仍为 `reports\_bt46_30.json`，`leak_check.json` 仍为 16:21 的旧内容）。`reports\backtest.json` 未被触碰（mtime 仍 16:18:39）。
5. **为了不让 `markov_full.py` 挂掉，在 `markov.py` 里保留了兼容层**：`markov_full.py:19` 从本模块 import `_FallbackCounted, _codes, _current_code, _fallback, _note_fallback, _table, _window`。重写时这些名字必须继续可用，已在文件里以"兼容层"注释保留，语义与旧实现一致（旧版是按状态填表 + Laplace）。`markov_full.py` 本身一字未改。
6. **发现但不在本次职责内（未修，供 lead 决策）**：`kl8pred\methods\markov_full.py:136` 的 `tail_flag = (tails[opened.reshape(8, 10).cumsum(axis=1).argmax(axis=1)] > 0)` 是**死代码**（结果没被返回）却会抛 `IndexError: index 9 is out of bounds for axis 0 with size 8`（`tails` 长度 8，`argmax` 可返回 9）。独立复现：直接调用 `markov_full._set_context(hist.mask[-1])` 即抛错。后果是 **`markov_set` 每一期都走兜底**（`fallback_hits_=1`、`last_error_` 为该 IndexError、分数极差只有 0.56、Σp=43.9），因此 `reports\backtest.json` 里 `markov_set` 的 4.930 / 0.4961 **不是模型输出，而是兜底分数**。修法只需删掉那一行（或在返回值里真正用上它），但 `markov_full.py` 不在我可改范围内。

## 7. 产物

| 文件 | 说明 |
|---|---|
| `kl8pred\methods\markov.py` | 唯一改动的实现文件（含兼容层） |
| `reports\_backup_20261221\markov.py.orig` | 修复前备份 |
| `reports\_verify_markov.json` | 200 期回测产物（4 方法，errors=[]） |
| `reports\修复_markov.md` | 本报告 |
| `scripts\_verify_markov.py` | 自检脚本：`synth`（合成数据功效检验）/ `probe`（内部状态）/ `summary`（读 JSON 出表） |

## 8. 补充修复（主 agent，16:46）：`markov_full.py` 的 `_set_context` 越界 → `markov_set` / `markov_mix` 一直在走兜底

fix-markov 在第 6 节第 6 条发现的问题，由主 agent 就地修掉（备份 `reports\_backup_20261221\markov_full.py.orig`）。

**根因**：`_set_context` 原本写的是 `tails = opened.reshape(8, 10).sum(axis=1)`（8 段，每段 10 个号），
紧接着的死代码 `tail_flag = tails[opened.reshape(8, 10).cumsum(axis=1).argmax(axis=1)]` 用 0..9 的下标去取长度 8 的 `tails` → 只要某一期 argmax 落 ≥8 就 `IndexError`。实测 16:46 直接调
`markov_full._set_context(hist.mask[-1])` 即抛 `IndexError: index 9 is out of bounds for axis 0 with size 8`。
后果：`markov_set.scores` 进 `except` → 每期 `_fallback`；`markov_mix` 的基模型里含 `markov_set`，它的权重评估里拿到的也是兜底分数。

**修法**（两处，都在 `_set_context` 内）：
1. 删掉死代码 `tail_flag` 那一行（结果从未被返回或引用，`Select-String tail_flag` 全文件仅此一处）。
2. 把"同尾"真正按个位分组：`tail_cnt = opened.reshape(8, 10).sum(axis=0)`（按列 = 同一尾数在 8 个十位段里开出几个），
   `tail_open = np.tile((tail_cnt > 0).astype(np.int64), 8)`。旧写法把 `tails` 取成 `axis=1`（每 10 个号一段的和），
   与下一行 `zones = opened.reshape(8, 10).sum(axis=1)` **是同一个量**——"同尾"和"同区"两维其实重复，24 个上下文里有 8 个永远取不到。
   修正后两维正交：同尾（10 个尾数 × 8 号）× 同区（8 段 × 10 号）× 自身 × 邻号 = 2×2×2×3 = 24 个上下文，实测 200 期里出现 18 种。

**复验**（`reports\_verify_markovfull.json`，200 期）：

| key | 修复前 命中/AUC/coverage/秒 | 修复后 命中/AUC/coverage/秒 | fallback | leak max\|Δ\| |
|---|---|---|---|---|
| markov_k | 5.085 / 0.5013 / 62 / 1.0 | 5.085 / 0.5013 / 62 / 1.1（未受影响） | 0 | 0.00e+00 |
| markov_set | 4.930 / 0.4961 / 80 / 0.1（**全程兜底分数，不是模型输出**） | **5.070 / 0.5005 / 80 / 8.4** | 0 | 0.00e+00 |
| markov_mix | 4.880 / 0.4981 / 71 / 7.8（基模型含兜底版 set） | **5.020 / 0.5017 / 80 / 58.8** | 0 | 0.00e+00 |

- `markov_set` 现在输出的是概率（三级回退：上下文×号码 → 号码边际 → 0.25），Σp 实测 19.80 / 20.39 / 19.86（t=2000/2100/2160），范围 0.14–0.38，极差 0.21。
- 四个 key 200 期 `errors=[]`；`run leak` 三条全部 `[OK] max|Δ|=0.00e+00`。
- **结论不变：修复后仍在噪声带内（5.02–5.09，AUC 0.5005–0.5017），判无效**。但 `markov_set` 的 4.930 与 `markov_mix` 的 4.880 是"坏掉的实现"的数字，已作废——总表与 `backtest.json` 需要以本节数字为准（全量重跑后刷新）。
- 代价：`markov_mix` 200 期 58.8 s（每个桶要跑 120 期 × 4 个基模型来估权重，而 markov1/2 修后单期从 0.5–1 ms 涨到 5–13 ms）；仍 `cost=mid`。若嫌慢可把 `eval_len` 从 120 降到 60 或 `cache_bucket` 从 40 调到 80。
