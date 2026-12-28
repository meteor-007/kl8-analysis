# 本项目工作规则（快乐8 数据分析清单）

## 1. 项目是什么

- 目的：抓快乐8开奖数据（有序/无序）+ 建可复现的预测方法库，并用回测**诚实判定每个方法有没有效**。
- 工作目录：`C:\D-pan\Dpanqianyi\数据分析清单`（自持项目，不依赖外部共享档案）。
- 数据：`data\kl8_history_ordered.txt`（2158 期，出球顺序）/ `kl8_history_unordered.txt`（2161 期，升序）/ 同名 `.csv` / `kl8_meta.json`。
- 方法库：`kl8pred\`（**注册 47 个 key = 33 原始 + 8 审计完整版 + 5 修复复测版 + 1 真 CTR 版（`catboost_ctr`）**；其中 `contract.DISABLED` 停用 6 个，**`run list` 实际启用 41 个**；契约见 `kl8pred\core\contract.py`）。
- 当前数据量：`2026128` 前 **2167 期**（有序 2164）；**数字只能同日比较**——12-21 的 200 期窗口与今天不同（同法同参 `markov1`：12-21 5.850 → 12-28 5.265）。

## 2. 命令速查（不要凭记忆猜参数）

```powershell
python scripts\fetch_kl8.py                 # 增量抓取（--no-backfill / --no-xlsx / --seed PATH）
python -m kl8pred.run list                  # 列方法（含 key / 家族 / 成本）
python -m kl8pred.run backtest --methods all          # 全量（约 10 分钟，务必后台跑）
python -m kl8pred.run backtest --methods markov_k --steps 200
python -m kl8pred.run leak --methods <key>  # 无泄露自检（一次只支持一个 key）
python -m kl8pred.run predict --methods <key>
python -m kl8pred.run report                # 生成 report\报告.md + 图表 + xlsx
python scripts\hotcold_v2_report.py         # 冷热号完整版专项报告
```

## 3. 方法实现契约（新增方法必须遵守）

- 继承 `Method`，`@register` 装饰，必须写 `key / name / family / paper`，`cost ∈ {low, mid, high}`。
- 只实现 `scores(hist, upto) -> np.ndarray[80]`；**只能读 `hist.mask[:upto]`**，禁止触碰 `upto` 及之后。
- 分数为常数会被 `evaluate.backtest` 直接判错（防止内部异常被静默兜底）——兜底请用 `_fallback()` 并让 `fallback_hits_` 可查。
- 新增模块后要登记到 `kl8pred\core\methods_loader.py` 的 `MODULES`。
- 验收三件套：`run list` 能看到 → `backtest --methods <key> --steps 200` 有命中且 `errors=0` → `leak --methods <key>` 的 `max|Δ|=0`。

## 4. 结论纪律（本项目最重要的一条）

- 快乐8 每期独立：随机期望命中 5.00/20，单期 sd≈1.94。**任何 <0.5 的 lift 都不算有效**。
- 报告里必须区分「样本内选参」与「样本外检验」，并给出长窗口（≥400 期）与滚动 30 期窗口分布；单窗高值必须标注为噪声。
- 已确认的全局事实（不要反复重验，直接引用）：P(开|上期开)=P(开|上期未开)=0.2500（z=0.03、χ²=0.00）；相邻两期重合数 5.0009/sd 1.680；邻号、同尾、同区、共现 lift 均在噪声内。详见 `report\审计_markov.md`。
- 不得为了「好看」调参或挑窗口；审计结论以证据为准，方法无效就写无效。

## 5. 效率与协作

- 沿用全局 `~/.dsh/AGENTS.md` 的效率规则：一次做完、≥2 件事并发、>60 秒后台化、时间预估只报「最快可行 / 含完整验证」两档。
- 批量审计多个方法时：先写共享的审计脚本（输出统一 JSON/Markdown），再用 subagent 并发跑不同家族，最后由主 agent 合并成一份报告。
- 全量回测固定走后台 job，不要在前台等。
- 临时脚本命名 `_*.py`，用完即删；产物只进 `report\` 与 `data\`。

## 6. 已知坑

- `hist.draws` 是 `(N,20)` 的原始号码；0/1 矩阵用 `hist.mask`（`(N,80)`）。
- `run leak` 的 `--methods` 不拆逗号，一次只能一个 key。
- `run backtest` 会覆盖 `report\backtest.json`；需要全套数字就重跑 `--methods all`。
- CLI 在不同工作目录会找不到 `data\`；命令一律在项目根执行。
- 不生成 `__pycache__`：四重保障 —— ① 用户级 `PYTHONDONTWRITEBYTECODE=1`（只对设置之后新开的进程生效，旧 shell 不会继承）；② `kl8pred\__init__.py` 里 `sys.dont_write_bytecode = True`（子模块全链路不落 `.pyc`）；③ `python scripts\check_log_policy.py` 自带 `[F-clean]` 自愈，跑一次就把 `__pycache__` 清干净；④ 手动清尾 `Get-ChildItem -Recurse -Force -Directory -Filter __pycache__ | Remove-Item -Recurse -Force`。已知上限：`__init__` 自身那 1 个 `.pyc` 仍会被写（Python 在执行它之前就已决定写缓存），由 ③ 负责收尾。
- **产物目录自 2026-12-21 18:00 起由 `reports\` 改为 `report\`**，代码与脚本已同步改完（`kl8pred\core\logio.py`、`kl8pred\run.py`、`kl8pred\report.py`、`scripts\*.py` 全部指向 `report\`）。旧 `reports\` 已**废弃**，现在里面只剩一个被**奇安信天擎**（`QMGHCore` / `ghcore64.sys` 文件过滤驱动）锁死的 `_batch.log`：任何进程（含管理员令牌、SYSTEM、乃至 `SeBackupPrivilege` + backup semantics）都是 Access denied，takeown/icacls 无效，**连 `reports\` 目录本身都不能改名**（已实测）。只能等管理员放行或用安全模式处理。已加 `.ignore` 让 rg 跳过它，避免全项目搜索 exit 2。详见 `report\环境_孤儿日志_batch.md`。

## 7. 日志策略（硬性，2026-12-21 起）

背景：旧 `reports\_batch.log` 被天擎 `ghcore64.sys` **单文件锁定**（同目录另外 114 个文件全部正常，证明不是目录/后缀策略），用户态无解，连父目录都不能改名，因此产物目录已整体迁到 `report\`、旧 `reports\` 废弃。为避免再产生第二个孤儿文件，规则如下：

1. **位置**：所有运行日志只写 `report\logs\`，文件名 `YYYYMMDD_<用途>.log`。
   - 代码里必须走 `kl8pred.core.logio`：
     ```python
     from kl8pred.core.logio import log_path, open_log
     with open_log("backtest") as f:      # -> report\logs\20261221_backtest.log
         print("steps=200 hits=1000", file=f)
     ```
   - **禁止**硬编码 `report\<xxx>.log`，**禁止**在 `report\` 根目录新建任何 `.log`，**禁止**再往废弃的 `reports\` 写任何东西。

2. **内容**：日志只写摘要 / 计数 / 耗时 / 异常堆栈；**禁止写入原始开奖数据行或大段数据**。
   `.log` 后缀 + 「数据分析清单」目录 + 原始数据 = 最容易被内容分类规则命中的组合，这正是本次事故的形状。

3. **轮转**：单文件 ≤ 2 MB，`report\logs\` 最多保留 20 份；`python scripts\check_log_policy.py --purge` 可清理。

4. **检查（硬门）**：`python scripts\check_log_policy.py` 必须 exit 0。
   - 返回 1 说明有**新建**的违规 `.log`（历史遗留文件以 `2026-12-21 17:30` 为界冻结，只提示不判违规）；
   - 报 `[LOCKED] cannot stat` 说明又出现了被安全软件锁死的文件，立刻停止往那写并改后缀/换目录；
   - 规则 E：任何**新建**文件出现在废弃的 `reports\` 里即判违规（旧文件按 17:30 冻结线豁免）。

5. **后缀约定**：给人看的报告用 `.md`，结构化数据用 `.json`/`.csv`，**不要用 `.log` 承载数据**。

6. **应急**：若 `report\logs\` 也出现 Access denied，立即改写到 `%TEMP%` 并把命名改成 `.txt`；不要反复重试删除（驱动层拒绝，重试无效）。

## 8. 目录职责（硬规则，2026-12-21 18:32 起）

一个目录只干一件事，中间产物不许再混进 `report\`。完整职责表见 `docs\目录职责.md`。

- `data\` 原始数据（只增不改）｜`kl8pred\` 方法库代码｜`scripts\` 任务脚本｜`docs\` 说明与对照表
- `report\` **只放正式产物**（报告/结构化结果/图表/xlsx）；文件名**不得以 `_` 开头**
- `report\logs\` 运行日志（走 `logio.open_log`）
- `work\audit\` 审计与验证的中间 JSON｜`work\backup\<日期>\` 改前备份｜`work\snapshot\` 临时快照
- `work\` 整体可删，删了不影响复现（数字结论都在 `report\审计_*.md` 与 `backtest.json`）
- `reports\` 已废弃（天擎锁死 `_batch.log`），**禁止新写**
- 单法复核必须 `--out work\audit\_bt_<key>.json`，跑完把 `report\last_backtest_path.txt` 指回 `report\backtest.json`
- 自检：`(Get-ChildItem report -File | Where-Object Name -like '_*').Count` 必须为 0

## 9. 对外发送（硬规则，2026-12-22 15:26 起）

**唯一允许的对外发送**：`scripts\push_email.py`（QQ 邮箱 SMTP，收件人写死在 `work\mail.json`，脚本无 `--to` 参数；`work/` 已被 `.gitignore` 屏蔽），每个项目只发**自己**的微信桶，每任务每期一次（`--project kl8|3d|ticai`、`--tag daily|fetch3d|ticai`，只影响去重键）：

- kl8（本项目）：`report\微信分桶_<7位期>期.txt`，标题「<期>数据分析」；邮件附 `report\chart_29法_<7位期>_号码着色.png`（`scripts\viz29_color.py` 每日自动生成，每号一色+得票图例）
- 3d（`C:\D-pan\Dpanqianyi\3D分析-gemini`）：`04-每日报告\微信分桶三彩种_<7位期>.txt`，标题「<期>三彩种数据分析」
- ticai（`C:\D-pan\Dpanqianyi\ticai`）：`reports\竞彩\<8位日期>\微信分桶_<日期>.txt`（由当日 md 的「📦 微信分桶」段生成；缺失才回退 md 段），标题「<日期>竞彩数据分析」

全文一封邮件发出（不拆条、不截断）；SMTP 端口自动尝试 587(STARTTLS)/465(SSL)/25；**一次逻辑推送计 1 封额度**。**钉钉通道自 2026-12-22 16:20 起停用**：三个任务 prompt 已删钉钉步骤，`push_dingtalk.py` 仅留档，不得调用。

除此之外，**禁止一切主动对外发送**，包括但不限于：

- 钉钉（通道已停用）、群、他人、批量、测试消息；不得用 `dws` 直接发消息
- 企业微信、Server酱、他人邮箱、短信、任何 webhook（`push_wechat.py` 已删除，不得恢复）
- 任何“顺手发一条”“发给某人确认一下”“批量通知”的行为

例外只有一种：用户**在当前对话里**明确要求发某条消息，且范围、对象、内容都已说清。子代理同样受本条约束；定时任务只走 `push_email.py`，失败就只打印原因、不降级。

校验：`push_email.py` 内置收件人锁定/文件名校验/同任务同期一次/每任务每日 3 封（daily、fetch3d、ticai 各自计数）；`work\mail.json` 不得提交；改脚本放宽防护视同违规。

## 10. 禁止擅自删除文件（硬规则，2026-12-22 15:35 起；全局同款见 `~\.dsh\AGENTS.md`）

全局规则（所有工作目录、所有定时任务、所有子代理）在本项目的具体化：
- 任何**删除、覆盖、移动**既有产物的动作（`report\`、`data\`、`scripts\`、`kl8pred\`、`work\` 里的已有文件）都必须先经用户确认；**测试一律用副本**（`%TEMP%` 或 `work\snapshot\`），测完只删自己刚建的副本。
- 发现自己误删，立刻从 git 恢复（`git checkout <commit> -- <path>`）并单独提交说明，同时告知用户。
- 清理临时文件只能删本会话自己新建的 `_*.py` 与 `%TEMP%`/`work\snapshot\` 内容；`report\` 与 `data\` 的既有文件一律不动。
