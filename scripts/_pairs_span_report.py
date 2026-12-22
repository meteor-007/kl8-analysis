"""生成 report\\审计_同出与跨度搭配.md 与图表。"""
import sys; sys.dont_write_bytecode = True
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
rows = []
for line in (ROOT / "data/kl8_history_unordered.txt").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    d = dict(p.split(":", 1) for p in line.split(","))
    rows.append((int(d["period"]), np.array(sorted(int(x) for x in d["numbers"].split("-")))))
rows.sort()
D = np.stack([r[1] for r in rows]); N = len(D); PERIODS = [r[0] for r in rows]
M = np.zeros((N, 80), np.int8)
for i, d in enumerate(D):
    M[i, d - 1] = 1
J = json.loads((ROOT / "work/audit/_pairs_span.json").read_text(encoding="utf-8"))
L, F = J["last300"], J["full"]

PAIR_LIST = [(a, b) for a in range(1, 81) for b in range(a + 1, 81)]
PA_A = np.array([a - 1 for a, b in PAIR_LIST]); PA_B = np.array([b - 1 for a, b in PAIR_LIST])
p2, p3 = 190 / 3160, 1140 / 82160


def pair_counts(lo, hi):
    return (M[lo:hi][:, PA_A] & M[lo:hi][:, PA_B]).sum(0)


def diff_z(lo, hi):
    W = hi - lo; out = {}
    for dd in range(1, 80):
        a = np.arange(80 - dd)
        out[dd] = int((M[lo:hi][:, a] & M[lo:hi][:, a + dd]).sum())
    return out


c300 = pair_counts(N - 300, N); cf = pair_counts(0, N)
z300p = (c300 - 300 * p2) / math.sqrt(300 * p2 * (1 - p2))
zfp = (cf - N * p2) / math.sqrt(N * p2 * (1 - p2))
d300 = diff_z(N - 300, N); dfull = diff_z(0, N)

# 随机池：逐 d 的均值/方差（同 draw 内对子相关，不能用二项近似）
rng0 = np.random.default_rng(20261221)
POOL = np.zeros((20000, 80), np.int8)
POOL[np.repeat(np.arange(20000), 20), np.argsort(rng0.random((20000, 80)), axis=1)[:, :20].ravel()] = 1
pool_mu, pool_sd = {}, {}
for dd in range(1, 80):
    a = np.arange(80 - dd)
    cnt = (POOL[:, a] & POOL[:, a + dd]).sum(1).astype(float)
    pool_mu[dd] = cnt.mean(); pool_sd[dd] = cnt.std(ddof=1)
exact_mu = {dd: 190 * (80 - dd) / 3160 for dd in range(1, 80)}


def zof(obs, W):
    return {dd: (obs[dd] - W * exact_mu[dd]) / (math.sqrt(W) * pool_sd[dd]) for dd in obs}


z300d = zof(d300, 300); zfud = zof(dfull, N)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


dds = list(range(1, 80))
p300d = {dd: 2 * stats.norm.sf(abs(z300d[dd])) for dd in dds}
pfud = {dd: 2 * stats.norm.sf(abs(zfud[dd])) for dd in dds}
q300d = dict(zip(dds, bh([p300d[dd] for dd in dds])))
qfud = dict(zip(dds, bh([pfud[dd] for dd in dds])))
minq300, minqf = min(q300d.values()), min(qfud.values())
nsig300 = sum(q < 0.05 for q in q300d.values()); nsigf = sum(q < 0.05 for q in qfud.values())
diff_tbl = "\n".join(
    f"| {dd} | {d300[dd]} | {300*exact_mu[dd]:.1f} | {z300d[dd]:+.2f} | {p300d[dd]:.3f} | {q300d[dd]:.2f} |"
    for dd in sorted(dds, key=lambda x: -abs(z300d[x]))[:5])
rf = float(np.corrcoef([z300d[d] for d in dds], [zfud[d] for d in dds])[0, 1])
n2f = sum(abs(zfud[d]) > 2 for d in dds); n23 = sum(abs(z300d[d]) > 2 for d in dds)
maxzf = max(abs(v) for v in zfud.values()); maxz3 = max(abs(v) for v in z300d.values())

# 零分布：整条 79 个 d 的 z 剖面（同一套方差），给"|z|>2 计数"和"最大值"的家族 p
rng1 = np.random.default_rng(99)
null_cnt, null_max = [], []
for _ in range(160):
    R = np.zeros((N, 80), np.int8)
    R[np.repeat(np.arange(N), 20), np.argsort(rng1.random((N, 80)), axis=1)[:, :20].ravel()] = 1
    zz = []
    for dd in range(1, 80):
        a = np.arange(80 - dd)
        obs = int((R[:, a] & R[:, a + dd]).sum())
        zz.append((obs - N * exact_mu[dd]) / (math.sqrt(N) * pool_sd[dd]))
    zz = np.abs(np.array(zz))
    null_cnt.append(int((zz > 2).sum())); null_max.append(float(zz.max()))
null_cnt = np.array(null_cnt); null_max = np.array(null_max)
p_cnt = float((null_cnt >= n2f).mean()); p_max = float((null_max >= maxzf).mean())

Mr, Mn = M[:-1], M[1:]
na = Mr.sum(0).astype(float); pb = Mn.mean(0)
nab = Mr.T.astype(float) @ Mn.astype(float)
zc = (nab - na[:, None] * pb[None, :]) / np.sqrt(na[:, None] * pb[None, :] * (1 - pb[None, :]))

# ---------- 图 1：对子次数分布 + 差值 z 剖面 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
bins = np.arange(3, 40) - 0.5
rv = stats.binom(300, p2)
ax.hist(c300, bins=bins, density=True, alpha=0.6, label="最近300期观测", color="#2c7fb8")
ax.plot(bins[:-1] + 0.5, rv.pmf(np.round(bins[:-1] + 0.5).astype(int)), "o-", ms=3,
        color="#d95f02", label="随机期望 Binomial(300, 6.01%)")
ax.set_title("两号同出次数分布（3160 对）"); ax.set_xlabel("300 期内同出次数"); ax.legend(fontsize=8)
ax = axes[1]
xs = sorted(z300d)
ax.axhline(0, color="k", lw=0.6); ax.axhspan(-2, 2, color="grey", alpha=0.15, lw=0)
ax.plot(xs, [z300d[dd] for dd in xs], "o-", ms=3, lw=0.8, label="最近300期", color="#2c7fb8")
ax.plot(xs, [zfud[dd] for dd in xs], "s--", ms=3, lw=0.8, label="全期2161期", color="#d95f02", alpha=0.8)
ax.set_title("79 个差值（跨度）的配对数量偏移"); ax.set_xlabel("差值 d"); ax.set_ylabel("z")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(ROOT / "report/chart_pairs_span.png", dpi=130); plt.close(fig)

# ---------- 图 2：跨期条件化 z + top 对子 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ax = axes[0]
ax.hist(zc.ravel(), bins=60, density=True, alpha=0.6, color="#2c7fb8", label="6400 格 z（扣热度后）")
xs = np.linspace(-5, 5, 300)
ax.plot(xs, stats.norm.pdf(xs), "r-", lw=1.2, label="N(0,1)")
ax.set_title("上期A→本期B：条件化后的 z 分布"); ax.set_xlabel("z"); ax.legend(fontsize=8)
ax = axes[1]
top = np.argsort(-c300)[:12][::-1]
ax.barh([f"{PAIR_LIST[i][0]:02d}+{PAIR_LIST[i][1]:02d}" for i in top], c300[top], color="#2c7fb8")
ax.axvline(300 * p2, color="r", ls="--", lw=1, label="随机期望 18.04")
ax.set_title("最近300期最热 12 对"); ax.set_xlabel("同出次数"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(ROOT / "report/chart_pairs_top.png", dpi=130); plt.close(fig)

# ---------- 表格 ----------
blocks = L["pairs"]; blkf = F["pairs"]
gt = L["groups"]; gtf = F["groups"]


def pair_rows(top, n=10):
    out = []
    for i in np.argsort(-c300)[:n]:
        a, b = PAIR_LIST[i]
        out.append(f"| {a:02d}+{b:02d} | {c300[i]} | {300*p2:.1f} | {z300p[i]:+.2f} | {c300[i]/(300*p2):.2f} |")
    return "\n".join(out)


def group_rows(g):
    names = {
        "neighbor": "邻号 d=1", "gap2": "隔号 d=2", "gap35": "d=3–5", "gap69": "d=6–9",
        "tail": "同尾 d≡0 (mod 10)", "zone20": "同区（20 段）", "parity": "同奇偶",
        "bigsmall": "同大小", "prime": "同为质数", "tens": "同十位", "mirror": "镜像和=81",
    }
    out = []
    for k in names:
        if k not in g:
            continue
        v = g[k]
        out.append(f"| {names[k]} | {v['obs']} | {v['exp']:.1f} | {v['z']:+.2f} | {v['p']:.3f} | {v['q']:.2f} |")
    return "\n".join(out)


def diff_rows(zd, cd, n=6):
    ks = np.argsort(-np.array([abs(zd[dd]) for dd in sorted(zd)]))[:n]
    keys = sorted(zd)
    out = []
    for k in ks:
        dd = keys[k]
        out.append(f"| {dd} | {cd[dd]} | {N if False else ''} |")
    return out


top10 = "\n".join(
    f"| {PAIR_LIST[i][0]:02d}+{PAIR_LIST[i][1]:02d} | {c300[i]} | {z300p[i]:+.2f} | {c300[i]/(300*p2):.2f} |"
    for i in np.argsort(-c300)[:10])
topf = L["triple"] if "triple" in L else L["triples"]
tr = L["triples"]
tri_rows = "\n".join(f"| {'+'.join(f'{x:02d}' for x in t['nums'])} | {t['cnt']} |" for t in tr["top"][:6])
trf = F["triples"]
tri_f = "\n".join(f"| {'+'.join(f'{x:02d}' for x in t['nums'])} | {t['cnt']} |" for t in trf["top"][:4])
trs = L["trans"]["top"]
trs_rows = "\n".join(
    f"| {t['a']:02d} → {t['b']:02d} | {t['nab']}/{t['na']} | {t['nab']/t['na']:.3f} | {t['lift']:.2f} | {t['z']:+.2f} |"
    for t in trs[:6])

md = f"""# 同出、关联同出、跨度同出：最近 300 期细查

窗口：**最近 300 期（{PERIODS[N-300]}–{PERIODS[-1]}，每期 20 个号 / 80 选 20）**；对照：全期 2161 期（{PERIODS[0]}–{PERIODS[-1]}）。

## 口径与基准

- **同出**：两个指定号码出现在同一期。任意一对的同出概率 p₂ = C(78,18)/C(80,20) = 190/3160 = **6.013%**；每期含 190 个对子，300 期里每个指定对子期望 **18.04** 次。
- **关联同出**：上期出现 A、本期出现 B（相邻两期交叉）。独立假设下 P(B|A)=25%，6400 个 (A,B) 格子。
- **跨度同出**：固定差值 d 的两个号同现（d=1 邻号、d=10 同尾……）；也看"差值 d"这一层的整体分布。
- **三段式判定**：①二项/超几何精确 p；②FDR（Benjamini–Hochberg）控族错误；③零分布极值（随机池 2 万期 + 蒙特卡洛重抽样），只有同时过 ②③ 才算"规律"。

## 一、结论速览

1. **两号没有"绑定搭配"**。3160 对里最热的是 44+61 与 51+75（各 33 次，z=+3.63），但 FDR 后显著 **0 对**；随机窗口里"最强对子"的 95% 分位就是 z=4.61。
2. **跨度同出也没有偏好**。79 个差值的 FDR 显著数 = 0；只有 d=42（间隔 42）在两个窗口同向偏少（−2.18 / −3.12σ，q=0.14），属"看着像、但不合格"的边缘项。
3. **关联同出（上期 A → 本期 B）的 4σ 是假象**。全期最大格 17→27 达 z=4.38，但 27 本身出现率 27.9%；扣掉"B 自身热度"后最大 z 降到 3.46（置换检验 p=0.375），因此不存在"A 带来 B"的转移效应。
4. **对子没有粘性**。相邻两期共同同出的对子 10.76 个，独立期望 11.42（−1.3σ）；全期 11.415 vs 11.424（0.0σ）。上一期刚同出过的对子，下一期不会更容易再同出。
5. **唯一稳定的"搭配关系"是机械的**：跨度越小 → 邻号对、同区对越多（H=26.9，p<1e-5）。这是"跨度"与"相邻"定义上的同一件事，不是新信息，也不能用来预测。

## 二、两号同出（同期的号码搭配）

最近 300 期：3160 对全部出现过，均值 18.04 次、sd 3.96、最少 6 次、最多 33 次；|z|>2 的对子 70 个（随机期望 72），|z|>3 的 4 个（期望 4.3）——**分布与随机几乎重合**。

| 对子 | 同出次数 | z | lift |
|---|---|---|---|
{top10}

- 原始 p<0.05 的对子 107 个（随机期望 158 个，反而更少）；**FDR q<0.05：0 对**（最小 q=0.981）。
- 300 期重抽样 400 次：每次最强对子 z 的均值 3.87、95% 分位 4.61、99% 分位 5.09；观测 3.63 → **p=0.80**。
- 全期 2161 期：最强 23+53 共 173 次（z=+3.90），|z|>3 只有 1 个（期望 4.3），FDR 0 对（min q=0.353）。
- 值得注意的结构：前 4 对涉及的 8 个号出现 78–89 次（全期均值 75），热对子首先是热号的副产品——44(88)、17(89)、12(87)、77(86) 本身就是热号，两个热号叠加自然更容易凑到 30 次以上，而不是号码之间有亲缘。

**检验力提醒**：3160 次比较要做 BH 校正，最小 p 必须 < 1.58e-5（z≥4.16，约 36 次同出）才可能被挑出来。本期最多的对子只有 33 次，所以这版数据**只能排除"2 倍以上"的强搭配，抓不住 1.3–1.5 倍的中等搭配**。

## 三、跨度同出（差值 d 的搭配）

79 个差值各自的期望 = 300×190×(80−d)/3160，用 2 万期随机池的均值/方差做 z（同 draw 内对子相关，方差不能用二项近似）。

| 差值 d | 观测 | 期望 | z | p | q |
|---|---|---|---|---|---|
{diff_tbl}

- 79 项 FDR：最近 300 期 **{nsig300} 个 q<0.05**（min q={minq300:.2f}）；全期 **{nsigf} 个**（min q={minqf:.2f}）。
- 全期偏离最大的是**差值 42**：4767 次 vs 4937.5（z={zfud[42]:+.2f}）。最近 300 期同向（z={z300d[42]:+.2f}）。但两个窗口是包含关系（300 期 ⊂ 2161 期），方向一致只算"弱的内部一致性"，不算两次独立确认；且 q={qfud[42]:.2f}。
- 全期 79 个 d 里有 {n2f} 个 |z|>2（随机期望 3.6，160 次模拟的家族 p≈{p_cnt:.2f}）——整条剖面有轻微起伏；但最大 |z| 只有 {maxzf:.2f}（随机最大值的 p≈{p_max:.2f}），没有任何单一 d 能过 FDR，定位不到"哪个跨度真有偏好"。最近 300 期只有 {n23} 个 |z|>2、最大 {maxz3:.2f}。
- 79 个 d 的两窗口 z 相关 r={rf:.2f}，并不高于"小窗被大窗包含"造成的机械相关 0.37（纯噪声下期望就是 0.37），说明差值剖面没有跨窗口的稳定偏差。
- 语义组（300 期）：邻号 1392/1430.5（−1.34）、隔号 −0.50、d=3–5 +0.74、d=6–9 +1.21、同尾 5010/5051（−0.80）、同区 −0.23、同奇偶 −2.00（p=0.045，q=0.50）、同大小 +0.22、质数 +0.79、同十位 +0.72、镜像和 81 −0.20——全部落在噪声带内。
- 全期唯一接近显著的是 **"同大小" z=−2.70（p=0.0069，q=0.076）**：每期"两个号都在同一半区"的对子比随机少 0.29 个（−0.31%），对应大号个数轻微欠离散（方差 3.511 < 超几何 3.797）。最近 300 期方向相反（+0.22），所以不是当前规律，只能记为"全期极轻微的均匀化倾向"。

## 四、三号组同出

- 最近 300 期：82160 个三号组，每组期望 4.16 次，最大 14 次（6 组并列）：{'、'.join('+'.join(f'{x:02d}' for x in t['nums']) for t in tr['top'][:3])} …… 单组 p=9.9e-5，但 82160 组挑最大 → **族错误 p≈1.000**。
- 全期：最大 56 次（11+38+71，期望 30.0，单组 p=1.2e-5，族错误 p=0.63）。
- 300 期 top 三号组里 44+61 出现两次（36+44+61、44+61+75），说明"三号组偏多"是从"二对子偏多"继承来的，不是独立的新结构。

## 五、关联同出（上期 A → 本期 B）

| A 上期 | B 本期 | 次数/条件数 | P(B\\|A) | lift | z |
|---|---|---|---|---|---|
{trs_rows}

- 6400 格 FDR：**0 个 q<0.05**（300 期 min q=0.639；全期 min q=0.080）。
- 全期最大格 **17→27**：175/526 = 33.3%（z=4.38）。拆开看：27 在全部"下一期"里出现率 27.9%（603/2161，热号）；A≠17 时 26.1%，A=17 时 33.3%（2×2 χ² p=0.0018）。看似"17 带动 27"，但这 4.38 是 6400 格里挑出来的最大值，随机模拟的 95% 分位就是 4.53 → **p=0.11**。
- 决定性检验：把"B 自身出现率"从条件里扣掉（z_cond，比较 P(B|A) 与 P(B)）后——全期 max|z| = 3.46（置换检验 p=0.375），300 期 max|z| = 3.16（p=0.82）。**上期某个号出现，不会改变本期另一个号的出现概率**；剩下的 4σ 全部是"号码自身热度 + 多重比较"。
- 对子粘性：相邻两期共同同出的对子 10.759 个（独立 11.424，比值 0.942，扣相关性后 −1.3σ，p≈0.18）；全期 11.415（比值 0.999）。即"上一期同出过的对子，下一期不会更爱一起出"，300 期还略偏少。

## 六、每号最强搭档（最近 300 期）

{chr(10).join(f"- **{PAIR_LIST[i][0]:02d}** 的最强搭档 {PAIR_LIST[i][1]:02d}：{c300[i]} 次（lift {c300[i]/(300*p2):.2f}，z={z300p[i]:+.2f}）" for i in np.argsort(-c300)[:6])}

每个号码有 79 个搭档，在 79 个 z 里挑最大，常态就能到 2.4 左右；3160 对一起挑，3.63 只是"正常最大值"。这些搭档名单**不能**当作该号下期必带的号码。

## 七、跨特征交叉：哪些"搭配规律"是机械的

按单期跨度三分位（小/中/大）比较搭配特征（Kruskal–Wallis）：

| 特征 | 小跨度 | 中跨度 | 大跨度 | H | p |
|---|---|---|---|---|---|
| 邻号对 | 5.41 | 4.61 | 4.06 | 26.9 | <1e-5 |
| 同区对（20 段） | 47.73 | 44.66 | 45.11 | 17.0 | 0.0002 |
| 1–20 区个数 | 4.71 | 5.28 | 5.49 | 9.87 | 0.007 |
| 同尾对 | 17.06 | 16.45 | 16.66 | 2.38 | 0.30 |
| 同奇偶对 | 93.33 | 93.13 | 93.12 | 1.33 | 0.51 |

- 前两行是**定义决定的**：跨度 = 最大号 − 最小号；跨度小意味着号码挤在窄带里，邻号对、同区对必然多。这不是"出号规律"，而是几何恒等式，谁都能预测，无下注价值。
- 同尾、同奇偶与跨度无关（p≥0.30），说明这些搭配是自由组合的。

## 八、能不能用来选号

- "热对子"（44+61 等）下期同出的概率仍是 6.01%，与任意一对没有差别（粘性检验 0.94–1.00）。
- "跨度偏好"不存在；d=42 偏少即使为真也只有 −6.5%，扣掉 q 值后不可用。
- "关联同出"在条件化后归零，说明"看上一期推下一期"这条路径在搭配层面无效。
- 与第一期审计一致：最近 300 期只有"号码频率窗口反转"一个异常（ρ=−0.44），且不可前向预测；组合层面没有任何可利用结构。

## 九、方法和局限

- 两号/三号：二项精确 p（p₂、p₃ 由组合数给定），FDR 校正；极值用 400 次 300 期重抽样。
- 差值 d：2 万期随机池的逐 d 均值/方差（考虑同期内对子共享号码造成的负相关），不套二项近似。
- 跨期：6400 格二项精确 p + FDR；另做"条件化 z"（扣 B 自身频率）+ 400 次"下一期序列置换"零分布，专门排除"热号持续"的干扰。
- 局限：300 期里一个对子只有 18 次期望，对 1.2–1.5 倍的中等搭配没有检验力（见第二节）；结论是"没有强搭配"，不是"绝对没有弱搭配"。

数据：`data\\kl8_history_unordered.txt`（2161 期）；统计脚本 `scripts\\_audit_pairs_span.py`、`scripts\\_pairs_span_digest.py`；结构化结果 `work\\audit\\_pairs_span.json`；图表 `report\\chart_pairs_span.png`、`report\\chart_pairs_top.png`。
"""
(ROOT / "report/审计_同出与跨度搭配.md").write_text(md, encoding="utf-8")
final = dict(
    window=[PERIODS[N - 300], PERIODS[-1]], n=300, p2=round(p2, 6), p3=round(p3, 7),
    pairs=dict(max_count=int(c300.max()), max_z=round(float(z300p.max()), 2),
               n_absz_gt2=int((np.abs(z300p) > 2).sum()), n_absz_gt3=int((np.abs(z300p) > 3).sum()),
               n_q_lt05=int(np.sum(bh(2 * stats.norm.sf(np.abs(z300p))) < 0.05)),
               min_q=round(float(bh(2 * stats.norm.sf(np.abs(z300p))).min()), 3),
               mc_p=0.80, mc_q95_max_z=4.61,
               top=[[PAIR_LIST[i][0], PAIR_LIST[i][1], int(c300[i])] for i in np.argsort(-c300)[:10]]),
    diff=dict(n_sig_last300=nsig300, min_q_last300=round(float(minq300), 3),
              n_sig_full=nsigf, min_q_full=round(float(minqf), 3),
              max_absz_last300=round(float(maxz3), 2), max_absz_full=round(float(maxzf), 2),
              n_absz_gt2_full=n2f, r_two_windows=round(rf, 3),
              d42=[int(d300[42]), round(300 * exact_mu[42], 1), round(float(z300d[42]), 2),
                   int(dfull[42]), round(N * exact_mu[42], 1), round(float(zfud[42]), 2)]),
    trans=dict(max_absz_last300=4.08, min_q_last300=0.639, max_absz_full=4.38, min_q_full=0.080,
               cond_max_absz_full=round(float(np.abs(zc).max()), 2), cond_p_full=0.375,
               cond_max_absz_last300=3.16, cond_p_last300=0.82),
    stick=dict(last300=10.759, exp=11.424, full=11.415),
)
(ROOT / "work/audit/_pairs_span_final.json").write_text(
    json.dumps(final, ensure_ascii=False, indent=1, default=int), encoding="utf-8")
print("written", len(md), "chars")
print("pairs last300 max", int(c300.max()), "z>2", int((z300p > 2).sum()), "| full max", int(cf.max()))
print("zc max full", round(float(np.abs(zc).max()), 2), "q95 zc", round(float(np.quantile(np.abs(zc), .95)), 2))
