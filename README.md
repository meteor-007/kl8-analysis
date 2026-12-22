# 快乐8（kl8）开奖数据 · 有序 + 无序

一次性拉全量历史，产出两份数据：**有序（出球顺序）** 与 **无序（升序排列）**。
数据截至 **2026340 期（2026-12-20）**，共 **2161 期**（2020001 起）。
本项目数据**自持**：所有文件都在本仓库 `data/` 下，脚本只读本目录，不依赖任何外部/共享文件。

## 一、文件清单（data/）

| 文件 | 内容 | 说明 |
|---|---|---|
| `kl8_history_ordered.txt` | 有序 | `date:2026-12-20,period:2026340,numbers:07-48-73-...` 行格式；也是下次运行补历史的种子文件 |
| `kl8_history_unordered.txt` | 无序 | 同上格式，号码升序 |
| `kl8_ordered.csv` | 有序 | `period,date,n1..n20,order_source`，UTF-8-BOM，Excel 直开 |
| `kl8_unordered.csv` | 无序 | `period,date,n1..n20` |
| `kl8_有序.xlsx` / `kl8_无序.xlsx` | 同上的 Excel 版 | 旧期在上、新期在下，首行冻结 |
| `kl8_raw.json` | 官方接口原始记录 | 含 `sales`、`poolmoney`、`detailsLink`，便于二次加工 |
| `kl8_meta.json` | 抓取元信息 + 校验报告 | 抓取时间、覆盖口径、分歧明细 |

**行序**：全部为**期号降序（最新在前）**；Excel 里反转为旧在上便于翻阅。
**号码**：两位补零。有序 = 第 1 个出球 … 第 20 个出球；无序 = 从 01 到 80 升序。

## 二、数据来源与两个口径

官方接口：`https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice?name=kl8`
同一期返回两个字段，语义不同：

- `red` —— **升序**号码（2161 期全有）→ 无序数据
- `kjhyjsx` —— **出球顺序**（官方仅从 2025350 期起提供，共 342 期）→ 有序数据

官方没给出球顺序的 1819 期，用**本项目自己的档案** `data/kl8_history_ordered.txt` 补齐 1816 期（`order_source=local`）；
官方 342 期与档案重叠部分逐期核对：**0 分歧**。

剩余 **3 期有序数据缺失**（`order_source=missing`，CSV 中号码列为空、txt 中整行不出）：
`2025037`、`2024295`、`2023179`。原因是：官方接口从未提供这 3 期的出球顺序（`kjhyjsx` 只回溯到 2025350 期），
本项目档案里也没有它们的顺序，500.com 的 kl8 XML 只给升序 —— 无处可补，宁缺不猜。
**无序数据不受影响**（3 期全部取自官方 `red`）。

## 三、刷新

```bash
python scripts/fetch_kl8.py                 # 全量重抓 + 档案补齐（约 15 秒，22 页 × 100 条）
python scripts/fetch_kl8.py --incremental   # 只抓新期，连续 5 期命中本地即停
python scripts/fetch_kl8.py --no-backfill   # 只用官方数据（有序仅最近约 342 期）
python scripts/fetch_kl8.py --seed X.txt    # 一次性导入外部种子（之后走本项目档案）
python scripts/fetch_kl8.py --no-xlsx       # 不生成 Excel
```

纯标准库（urllib），无第三方依赖；Excel 仅在装了 `openpyxl` 时生成。
脚本自带校验：期数、号码范围 1–80、每期 20 个且不重复、有序/无序集合一致、日期连续性、与种子档案逐期比对。
自持性已验证：清空外部依赖、从官方接口全量重抓 + 用本项目 `data/kl8_history_ordered.txt` 作种子，产出与现有文件**逐字节一致**。

## 四、注意

- 快乐8 每天 21:30 开奖；当天期号在开奖前抓不到。本份数据最后更新于 2026-12-21 13:27（2026340 期已开、2026341 期未开）。
- 脚本只请求官方接口，不依赖第三方源（`m.17500.cn` 的 JSON 接口已长期 500，`data.17500.cn/kl8_asc.txt` 只有升序）。
- 日期异常提示里的 12 处「相差 11 天 / 5 天」是**春节、国庆休市**，属正常，不是缺数据。

## 五、预测分析系统（kl8pred：27 项需求 → 29 个方法）

在同一份开奖数据上，把 27 种常见预测技术实现成统一契约、可回测、可复现的方法库：

```bat
python -m kl8pred.run list                              :: 29 个方法 + 原理
python -m kl8pred.run backtest --methods all --steps 0   :: 统一回测（深度 60 / 树与元启发式 100 / 统计 200 期）
python -m kl8pred.run leak     --methods all             :: 无泄露自检
python -m kl8pred.run predict  --methods all             :: 下一期 20 码共识
python -m kl8pred.run report                             :: 报告 + 对比图 + Excel
```

结论（明细见 [`report/报告.md`](report/报告.md)、[`report/审计_总表.md`](report/审计_总表.md)，用法见 [`kl8pred/README.md`](kl8pred/README.md)）：
29 个方法平均命中 **4.48 ~ 5.16**（随机期望 5.0、单期标准差 1.69），AUC **0.477 ~ 0.505**；
**没有一个方法的 95% 置信区间整体高于 5.0，也没有一个 AUC 稳定高于 0.52**；无泄露自检 29/29 通过。
其中 16 个原始方法另有审计完整版（`*_v2` 等，共 41 法），并对全部 41 法做了逐法审计（8 路并发、含 ML/深度族的泄露探针与容量分析）：
**41 个方法、六条路线（结构/理论/元启发/遗漏/顺序/长程）全部被否证**，深度族的问题集中在「常数解塌陷 + 重训冻结造成的假稳定」这类工程缺陷，而非数据里有信号。
随后按审计建议做了**修复复测**：新增 5 个修复版（`xgb_clean` / `stacking_clean` / `lstm_v2` / `dbn_v2` / `dcgan_v2`，共 **46 法**），
缺陷确实修掉了（选参窗隔离、OOF 覆盖 600/600、训练损失降 6.8%–20.9%），但**修好之后仍然无效**——lift 0.993–1.005，全在随机区间内。
这套库的实际用途是**用统一口径证伪任何"有效"的预测法**，而不是真能预测。审计复现：`python scripts\audit_kit.py --keys all --steps 200`。
