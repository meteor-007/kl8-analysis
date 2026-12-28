# -*- coding: utf-8 -*-
"""深度学习方法族（PyTorch CPU）：LSTM / DCGAN / Attention-LSTM / DBN / Transformer+GAN。

统一任务定义
-----------
输入：最近 L=30 期的 80 维 0/1 序列（30×80）；输出：80 个"开出概率"分数（越大越看好）。
标签：下一期 80 维 0/1。监督损失：多标签 BCEWithLogitsLoss；
GAN 类：L_G = BCE(D(fake),1) + λ·BCEWithLogitsLoss(G(z,cond), Y)，λ=1.0。
训练只读 hist.mask[:upto]，第 upto 行及之后（含标签）永不出现。

2026-12-21 修复（对应 report\\审计_深度.md 的 S1–S15）
-----------------------------------------------------
* S1  _train_gan：生成器加监督项（λ=1.0），G 不再只被"骗过 D"驱动；
      D 仍不参与打分 —— 分数只由 G(z, cond) 出，D 只在训练期当对手。
* S2  _gan_samples：k 个 z 各用 seed+i 生成（互异），对 sigmoid 概率取平均（不再平均 raw logits）。
* S3  _calib20：p = sigmoid(s/τ + b)，二分 b 使 Σp = DRAW_SIZE(20)，保序、0<p<1、无 NaN。
* S4/S5/S7 DBN：CD-1 重建 mse 逐 epoch 回传并记录；rbm1 训完冻结后再训 rbm2；
      宽度 2400→128→32；CD lr 1e-3；微调 lr 3e-4 / 8 epoch；
      rbm1 重建 mse 判负（不优于常数基线 p(1-p)）时弃用该层预训练权重。
* S6  CD-1 不再用全局 torch.set_grad_enabled，改 with torch.no_grad()。
* S8  缓存按 upto // retrain_gap 分桶（训练集只到桶边界），结果与调用顺序无关。
* S9  兜底计数 self.fallback_hits_ / 最后异常文本 self.last_error_，接口仍绝不抛出。
* S11 LSTM/Attention 参数压缩：hidden 64→32、LSTM 2 层→1 层（75,856 → 17,232）。
* 线程数 4→2（机器同时跑别的任务）。

工程约束（CPU 无 GPU，单方法 20/30 期回测都要压进预算）
------------------------------------------------------
* 训练窗口 ≤600、batch 128、Adam 1e-3（GAN 2e-4）、早停只用训练集内部最后 10%。
* 固定种子 torch.manual_seed(67) / np.random.default_rng(67)，回测可复现。
* 任何异常都在 scores() 内兜底成频次分数，绝不冒出接口。
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, register, sanitize
from ..core.features import recent

# CPU 上 2 线程即可（4 线程会与同时在跑的任务抢上下文）
N_THREADS = 2
try:  # pragma: no cover - 环境相关
    torch.set_num_threads(N_THREADS)
except Exception:  # noqa: BLE001
    pass

L_SEQ = 30             # 输入序列长度（30 × 80）
SEED = 67              # 全局固定随机种子
_BALLS = NUM_BALLS     # 80
GAN_LAMBDA = 1.0       # GAN 监督项权重 λ（S1）
GAN_K = 8              # GAN 推理采样数（S2）
DEEP_REV = 2           # 修复版本号，验证脚本据此区分 before/after


def _t(a) -> torch.Tensor:
    """numpy → float32 张量（连续内存）。"""
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


# ---------------------------------------------------------------------------
# S3：基数校准（把任意实数分数变成"期望开出 20 个"的概率）
# ---------------------------------------------------------------------------
def _calib20(s, target: float = float(DRAW_SIZE), iters: int = 60) -> np.ndarray:
    """温度 + 偏置校准：p_i = sigmoid(s_i / τ + b)，二分 b 使 Σp = target。

    * τ = std(s) > 0 → 变换严格单调，**排序与原始分数完全一致**（不改变命中）。
    * sigmoid 严格落在 (0, 1)，输入先做 nan/inf→0，故无 NaN。
    * 分数全等（std≈0）时退化为常数，交给 backtest 的"常数分数"检查暴露，不静默兜底。
    """
    s = np.asarray(s, dtype=np.float64).reshape(-1)
    s = np.where(np.isfinite(s), s, 0.0)
    sd = float(s.std())
    if not np.isfinite(sd) or sd < 1e-12:
        return np.full(_BALLS, float(target) / _BALLS)
    a = 1.0 / sd                        # 1/τ
    lo, hi = -200.0, 200.0              # Σ p(b) 严格递增：b→-∞ 得 0，b→+∞ 得 80
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        tot = float(np.sum(1.0 / (1.0 + np.exp(-(a * s + mid)))))
        if tot < target:
            lo = mid
        else:
            hi = mid
    b = 0.5 * (lo + hi)
    p = 1.0 / (1.0 + np.exp(-(a * s + b)))
    return np.clip(p, 1e-12, 1.0 - 1e-12)


def _fit_bce(model: nn.Module, X: np.ndarray, Y: np.ndarray, epochs: int,
             lr: float = 1e-3, batch: int = 128, val_frac: float = 0.10,
             patience: int = 3, seed: int = SEED) -> nn.Module:
    """监督训练 + 内部早停。

    "验证集" = 训练集按时间切出的最后 val_frac（600 窗时 = 60 窗）。
    它只用于早停监测，**不是**独立验证集：与训练同源，不能用来选超参（审计 S10）。
    n < 40 窗时 n_val = 0 → 不早停、跑满 epochs（审计 S15）。
    """
    torch.manual_seed(seed)
    Xt, Yt = _t(X), _t(Y)
    n = int(Xt.shape[0])
    n_val = max(1, int(round(n * val_frac))) if n >= 40 else 0
    n_tr = n - n_val
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad = None, None, 0
    for _ in range(int(epochs)):
        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch):
            sel = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(Xt[sel]), Yt[sel])
            loss.backward()
            opt.step()
        if n_val:
            model.eval()
            with torch.no_grad():
                vl = float(lossf(model(Xt[n_tr:]), Yt[n_tr:]))
            if best is None or vl < best - 1e-6:
                best, bad = vl, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= patience:      # 内部早停（不碰真实未来）
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _train_gan(G: nn.Module, D: nn.Module, X: np.ndarray, Y: np.ndarray,
               epochs: int, batch: int = 128, lr: float = 2e-4,
               lam: float = GAN_LAMBDA, seed: int = SEED) -> nn.Module:
    """通用对抗训练 + 监督项（S1）。

        L_D = BCE(D(Y,cond),1) + BCE(D(sigmoid(G(z,cond))),0)
        L_G = BCE(D(sigmoid(G(z,cond))),1) + λ·BCEWithLogitsLoss(G(z,cond), Y)   # λ=1.0

    为什么必须加监督项：D 只看到"这是不是一张 0/1、个数≈20 的图"，一个平凡统计量就能赢，
    G 的最优响应于是退化成"与条件弱相关的平均开奖向量"（审计 §3）——与"下一期开什么"无关。
    监督项让 G 直接以 Y 为目标，对抗项只剩"让输出分布更像真实开奖图"的正则作用。
    **D 不参与打分**：推理只用 G 的 sigmoid 概率，D 不进入 scores 链路。
    """
    torch.manual_seed(seed)
    Xt, Yt = _t(X), _t(Y)
    n = int(Xt.shape[0])
    g_opt = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    d_opt = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    sup = nn.BCEWithLogitsLoss()
    adv_hist: list[float] = []
    sup_hist: list[float] = []
    for _ in range(int(epochs)):
        G.train()
        D.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            sel = perm[i:i + batch]
            xb, yb = Xt[sel], Yt[sel]
            m = int(xb.shape[0])
            # --- 生成器前向只做一次，D 步与 G 步共用（控制成本：S1 不该让训练翻倍）---
            z = torch.randn(m, int(G.z))
            logit_fake = G(z, xb)
            # --- 判别器一步 ---
            d_real = D(yb, xb)
            d_fake = D(torch.sigmoid(logit_fake).detach(), xb)
            d_loss = bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake))
            d_opt.zero_grad(set_to_none=True)
            d_loss.backward()                 # detach 过，G 的图不会被释放
            d_opt.step()
            # --- 生成器一步：对抗项 + λ·监督项（S1）---
            g_adv = bce(D(torch.sigmoid(logit_fake), xb), torch.ones(m, 1))
            g_sup = sup(logit_fake, yb)
            g_loss = g_adv + float(lam) * g_sup
            g_opt.zero_grad(set_to_none=True)
            g_loss.backward()
            g_opt.step()
            adv_hist.append(float(g_adv.detach()))
            sup_hist.append(float(g_sup.detach()))
    # 训练后的诊断：G 对 Y 的 BCE（0.5623 = 恒输出 p=0.25 的熵基线，越低越好）
    with torch.no_grad():
        k = n
        zt = torch.randn(k, int(G.z))
        sup_full = float(sup(G(zt, Xt[:k]), Yt[:k]))
    G.eval()
    D.eval()
    G.train_stats = {                                   # type: ignore[attr-defined]
        "adv_first": float(np.mean(adv_hist[:max(1, len(adv_hist) // 10)])),
        "adv_last": float(np.mean(adv_hist[-max(1, len(adv_hist) // 10):])),
        "sup_first": float(np.mean(sup_hist[:max(1, len(sup_hist) // 10)])),
        "sup_last": float(np.mean(sup_hist[-max(1, len(sup_hist) // 10):])),
        "sup_bce_full": sup_full,
        "lambda": float(lam),
    }
    return G


def _gan_samples(G: nn.Module, x1: np.ndarray, k: int = GAN_K,
                 seed: int = SEED) -> np.ndarray:
    """GAN 推理采样（S2）：第 i 个样本用 Generator(seed+i) 的独立 z，(k, 80) sigmoid 概率。

    修复前是 "一个 Generator(67) 采 k 行" —— 每次调用都是同一批 z，8 次采样名存实亡；
    且平均的是 raw logits（量纲混淆）。现在 z 互异、平均的是概率。
    """
    with torch.no_grad():
        arr = np.asarray(x1, dtype=np.float32)
        while arr.ndim > 2:                      # 容忍 (1,30,80) / (1,1,30,80) 这类多余批次维
            arr = arr[0]
        xb = _t(arr.reshape(1, *arr.shape[-2:]))
        rows = []
        for i in range(int(k)):
            g = torch.Generator().manual_seed(int(seed) + i)
            z = torch.randn(1, int(G.z), generator=g)
            rows.append(torch.sigmoid(G(z, xb)).reshape(-1))
        return torch.stack(rows, 0).numpy().astype(np.float64)


def _gan_infer(G: nn.Module, x1: np.ndarray, k: int = GAN_K,
               seed: int = SEED) -> np.ndarray:
    """GAN 推理：k 个互异 z 的 sigmoid 概率均值（不再是 8 个同 z 的 logits 均值）。"""
    return _gan_samples(G, x1, k, seed).mean(axis=0)


# ---------------------------------------------------------------------------
# 基类：统一缓存 / 兜底 / 泄露防护
# ---------------------------------------------------------------------------
class _DeepBase(Method):
    family = "deep"
    cost = "high"
    L = L_SEQ
    max_windows = 600
    epochs = 12
    batch = 128
    lr = 1e-3
    retrain_gap = 20          # 缓存网格宽度：同桶复用、跨桶重训（S8）
    calibrate = True          # 输出做 Σp=20 的基数校准（S3）

    def __init__(self, **params):
        super().__init__(**params)
        self._cache = None        # (bucket, upto, infer_fn)
        self.fallback_hits_ = 0   # 兜底次数（S9，AGENTS.md 要求可查）
        self.last_error_ = None   # 最后一条异常文本（S9）
        self.diag_: dict = {}     # 诊断信息（Σp、GAN 采样 std、DBN mse 轨迹…）
        self._gan_probe_ = None   # GAN 子类挂上 (x1,k,seed)->(k,80) 采样矩阵

    # -- 数据（严格只用 [0, upto) 行）------------------------------------
    def _windows(self, hist, upto: int):
        m = np.asarray(hist.mask[:upto], dtype=np.float32)
        if m.shape[0] <= self.L:
            return None, None
        idx = np.arange(self.L, m.shape[0])[-self.max_windows:]
        X = np.stack([m[t - self.L:t] for t in idx], axis=0)   # (S, 30, 80)
        Y = m[idx].copy()                                      # (S, 80) 下一期标签
        return X, Y

    def _infer_window(self, hist, upto: int) -> np.ndarray:
        m = np.asarray(hist.mask[:upto], dtype=np.float32)
        return m[-self.L:].copy()

    def _fallback(self, hist, upto: int) -> np.ndarray:
        """短历史/异常兜底：最近 30 期出现率（确定性、无未来信息）。"""
        m = recent(hist, upto, 30)
        if m.size == 0:
            return np.zeros(_BALLS)
        return sanitize(np.asarray(m, dtype=np.float64).mean(axis=0))

    def _train(self, X, Y, hist, upto):  # pragma: no cover - 子类实现
        raise NotImplementedError

    # -- 对外接口 -------------------------------------------------------
    def scores(self, hist, upto: int) -> np.ndarray:
        upto = int(upto)
        try:
            if upto < self.L + 50:
                return self._fallback(hist, upto)
            bucket = upto // int(self.retrain_gap)
            # S8：模型只由桶决定 —— 训练集截到桶边界 bucket*gap（≤ upto，绝不越界）;
            # 于是"同 upto 同结果"成立，与调用顺序无关；upto 回退（截断历史自检）仍强制重训。
            if (self._cache is None or self._cache[0] != bucket
                    or upto < self._cache[1]):
                t_end = bucket * int(self.retrain_gap)
                X, Y = self._windows(hist, t_end)
                if X is None or X.shape[0] < 60:
                    return self._fallback(hist, upto)
                self._cache = (bucket, upto, self._train(X, Y, hist, t_end))
            fn = self._cache[2]
            raw = np.asarray(fn(self._infer_window(hist, upto)[None, ...]),
                             dtype=np.float64).reshape(-1)
            self.diag_["sum_p_raw"] = round(float(np.sum(raw)), 4)
            out = _calib20(raw) if self.calibrate else raw
            self.diag_["sum_p"] = round(float(np.sum(out)), 6)
            return sanitize(out)
        except Exception as exc:  # noqa: BLE001 - 接口契约：绝不抛出
            self.fallback_hits_ += 1                       # S9
            self.last_error_ = f"{type(exc).__name__}: {exc}"
            try:
                return self._fallback(hist, upto)
            except Exception:  # noqa: BLE001
                return np.zeros(_BALLS)


# ---------------------------------------------------------------------------
# 1) LSTM 序列预测（hidden 32 / 单层：75,856 → 17,232 参数）
# ---------------------------------------------------------------------------
class _LSTMNet(nn.Module):
    """单层 LSTM(hidden=32) → Linear(80)；取最后时间步的隐状态汇总整段序列。"""

    def __init__(self, hidden: int = 32, layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(_BALLS, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, _BALLS)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1, :])


@register
class LSTMMethod(_DeepBase):
    """LSTM 预测法：30×80 的 0/1 序列 → 单层 LSTM(hidden=32) → Linear(80) logits。

    训练：最近 ≤600 个窗口（每窗口 = 连续 30 期），BCEWithLogitsLoss，
    12 epoch / batch 128 / Adam 1e-3，早停用训练集内最后 10% 按时间切。
    输出经 _calib20 校准为"Σp=20"的开出概率（保序，不改变命中）。
    泄露防护：窗口与标签全部取自 mask[:t_end]，t_end = (upto//20)*20 ≤ upto。
    """

    key = "lstm"
    name = "LSTM预测法"
    paper = "长短期记忆网络对 80 维开奖序列做多标签时序建模"

    def _train(self, X, Y, hist, upto):
        torch.manual_seed(SEED)
        model = _fit_bce(_LSTMNet(), X, Y, self.epochs, self.lr, self.batch)
        self.diag_["params"] = int(sum(p.numel() for p in model.parameters()))

        def fn(x1):
            with torch.no_grad():
                return model(_t(x1)).numpy()
        return fn


# ---------------------------------------------------------------------------
# 2) DCGAN（1D 卷积版）
# ---------------------------------------------------------------------------
def _cond5(cond: torch.Tensor) -> torch.Tensor:
    """(B, T, 80) 序列 → 最近 5 期展平 (B, 400)，DCGAN 的条件输入。"""
    return cond[:, -5:, :].reshape(cond.shape[0], -1)


class _DCGen1d(nn.Module):
    """生成器：z(16) ⊕ 条件(最近 5 期 ×80=400) → Linear → 2 层 ConvTranspose1d → 80 维 logits。

    原版 DCGAN 用 2D 转置卷积生成图像；本任务数据是 80 维二值序列（1 维、无 2D 空间结构），
    因此把 2D ConvTranspose 全部换成一维 ConvTranspose1d/Conv1d。
    通道/隐宽比初版减半（256→128、ch 64→32、z 32→16）：fatal 修复后每步多算一次监督项，
    必须把单步 FLOPs 压下来才不超 25 s/200 步预算（审计 §5）。
    """

    def __init__(self, z: int = 16, ch: int = 32):
        super().__init__()
        self.z = z
        self.fc = nn.Linear(z + 5 * _BALLS, 128 * 20)
        self.net = nn.Sequential(
            nn.ConvTranspose1d(128, 64, 4, 2, 1), nn.BatchNorm1d(64), nn.ReLU(True),   # 20→40
            nn.ConvTranspose1d(64, ch, 4, 2, 1), nn.BatchNorm1d(ch), nn.ReLU(True),     # 40→80
            nn.Conv1d(ch, 1, 3, 1, 1),
        )

    def forward(self, z, cond):
        h = self.fc(torch.cat([z, _cond5(cond)], dim=1)).view(-1, 128, 20)
        return self.net(h).squeeze(1)


class _DCDisc1d(nn.Module):
    """判别器：2 通道（候选 80 维 + 5 期条件均值）→ 2 层 Conv1d 降采样 → 1 个真伪 logit。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, 4, 2, 1), nn.LeakyReLU(0.2, True),      # 80→40
            nn.Conv1d(32, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),     # 40→20
            nn.Flatten(), nn.Linear(64 * 20, 1),
        )

    def forward(self, x, cond):
        c = _cond5(cond).view(cond.shape[0], 5, _BALLS).mean(dim=1)
        return self.net(torch.stack([x, c], dim=1))


def _disc_contrib(D, arr) -> np.ndarray:
    """判别器逐号贡献：翻转当前 80 维状态里第 i 号后，D 真伪 logit 的下降量（80 变体一次前向）。

    修复（2026-12-28，对应审计 §六「D 不参与打分」）：v1 的 D 只在训练期当对手，
    分数全由 G 出，方法名里的 "GAN" 与打分路径不符。本函数让 D 真正进入排序，
    与 `dcgan_v2` 同构：贡献越大 = 该号越让 D 觉得"像真的"。
    """
    x0 = np.asarray(arr[0, -1, :], dtype=np.float32)
    with torch.no_grad():
        base = float(D(_t(x0[None, :]), _t(arr))[0, 0])
        variants = np.repeat(x0[None, :], _BALLS, axis=0)
        variants[np.arange(_BALLS), np.arange(_BALLS)] = 1.0 - x0
        cond = np.repeat(arr, _BALLS, axis=0)
        dv = D(_t(variants), _t(cond)).numpy().reshape(-1)
    return base - dv


def _z(v) -> np.ndarray:
    """逐号 z 标准化（80 维，和为 0、标准差 1）。"""
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean()) / (v.std() + 1e-9)


@register
class DCGANMethod(_DeepBase):
    """GAN (DCGAN)：条件式 1D-DCGAN，G(z16, 最近5期) 生成 80 维开出概率当分数。

    数据是 80 维二值序列（一维、无 2D 空间结构），故把 DCGAN 的 2D 转置卷积换成 1D ConvTranspose1d；
    D 用 2 通道 Conv1d 判真伪。12 epoch / batch 128 / Adam 2e-4(0.5,0.999)。
    损失 = 对抗项 + 1.0 × BCE(G(z,cond), Y)（S1：没有这一项，G 与"下一期"无关）。
    推理：8 个互异 z 的平均 sigmoid 概率（S2）+ 判别器逐号贡献（S3），z 标准化后各占一半，
    再校准到 Σp=20（S4）。

    名实说明（2026-12-21 审计 §六 → 2026-12-28 修复）：生成器仍以 λ=1 的正监督项
    BCE(G(z,cond), Y) 主导目标函数（纯无监督 GAN 在 25% 稀疏的 80 维 0/1 数据上会模式坍塌成
    "平均号池"，且给不出可比的逐号分数），但**判别器 D 现在真进排序**：
    ``score = 0.5·z(G 采样均值) + 0.5·z(D 逐号贡献)``，D 贡献的 ptp 记在 `diag_["dcgan_d"]`。
    这正是 dcgan_v2 的相对 v1 修复点，现回填到 v1 本体；历史 4.900 为"D 不进排序"口径，两者可对照。
    """

    key = "dcgan"
    name = "GAN (DCGAN)"
    paper = "条件 DCGAN 学习开奖分布，用生成器的开出概率作排序分数（对抗正则的监督生成模型）"

    def _train(self, X, Y, hist, upto):
        torch.manual_seed(SEED)
        G = _DCGen1d()
        D = _DCDisc1d()
        G = _train_gan(G, D, X, Y, self.epochs, self.batch, lr=2e-4)
        self.diag_["gan"] = dict(getattr(G, "train_stats", {}))
        self.diag_["params"] = {"G": int(sum(p.numel() for p in G.parameters())),
                                "D": int(sum(p.numel() for p in D.parameters()))}
        self._gan_probe_ = lambda x1, k=GAN_K, seed=SEED: _gan_samples(G, x1, k, seed)

        def fn(x1):
            arr = np.asarray(x1, dtype=np.float32)
            while arr.ndim > 3:
                arr = arr[0]
            arr = arr.reshape(1, L_SEQ, NUM_BALLS)
            p = np.asarray(_gan_infer(G, arr), dtype=np.float64).reshape(-1)
            contrib = _disc_contrib(D, arr)
            self.diag_["dcgan_d"] = {
                "d_contrib_ptp": round(float(np.ptp(contrib)), 6),
                "d_contrib_mean": round(float(contrib.mean()), 6),
                "w_g": 0.5, "w_d": 0.5,
            }
            return 0.5 * _z(p) + 0.5 * _z(contrib)

        return fn


# ---------------------------------------------------------------------------
# 3) Attention-LSTM（hidden 32：42,641 → 17,265 参数）
# ---------------------------------------------------------------------------
class _AttnLSTMNet(nn.Module):
    """LSTM(hidden=32) → 单头加性注意力池化（对 30 个时间步加权）→ Linear(80)。"""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(_BALLS, hidden, num_layers=1, batch_first=True)
        self.att = nn.Linear(hidden, 1)
        self.head = nn.Linear(hidden, _BALLS)

    def forward(self, x):
        h, _ = self.lstm(x)                                   # (B, T, 32)
        a = torch.softmax(self.att(h).squeeze(-1), dim=1)     # (B, T)
        ctx = torch.bmm(a.unsqueeze(1), h).squeeze(1)         # (B, 32)
        return self.head(ctx)


@register
class AttentionLSTMMethod(_DeepBase):
    """Attention-LSTM：LSTM(32) 输出 30 个隐状态，用学习到的注意力权重池化后再出 80 个 logits。

    相比只取最后一步，注意力能自己决定"看最近几期还是看更早"。
    12 epoch / batch 128 / Adam 1e-3，内部 10% 早停；输出经 _calib20 校准到 Σp=20。
    """

    key = "attention_lstm"
    name = "Attention-LSTM"
    paper = "LSTM + 注意力池化，自适应选择关键历史窗口"

    def _train(self, X, Y, hist, upto):
        torch.manual_seed(SEED)
        model = _fit_bce(_AttnLSTMNet(), X, Y, self.epochs, self.lr, self.batch)
        self.diag_["params"] = int(sum(p.numel() for p in model.parameters()))

        def fn(x1):
            with torch.no_grad():
                return model(_t(x1)).numpy()
        return fn


# ---------------------------------------------------------------------------
# 4) 深度信念网络（RBM 逐层预训练 + 线性头微调）
# ---------------------------------------------------------------------------
class _RBM(nn.Module):
    """Bernoulli-Bernoulli RBM，CD-1 对比散度（负相位用概率均值场，降方差）。"""

    def __init__(self, n_vis: int, n_hid: int, seed: int = SEED):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = nn.Parameter(torch.randn(n_vis, n_hid, generator=g) * (1.0 / np.sqrt(n_vis)))
        self.vb = nn.Parameter(torch.zeros(n_vis))
        self.hb = nn.Parameter(torch.zeros(n_hid))

    def prop_h(self, v):
        return torch.sigmoid(v @ self.W + self.hb)

    def prop_v(self, h):
        return torch.sigmoid(h @ self.W.t() + self.vb)

    def cd1(self, v, lr: float = 1e-3, wd: float = 1e-4) -> float:
        """一步 CD-1，返回本批重建 MSE（S5：返回值必须被回传/记录，不能丢）。"""
        with torch.no_grad():                       # S6：局部关闭梯度，异常安全
            ph = self.prop_h(v)                     # 正相位
            vr = self.prop_v(ph)                    # 一步 Gibbs 重构
            nh = self.prop_h(vr)                    # 负相位
            m = float(v.shape[0])
            dW = (v.t() @ ph - vr.t() @ nh) / m - wd * self.W
            dvb = (v - vr).mean(dim=0)
            dhb = (ph - nh).mean(dim=0)
            self.W.add_(lr * dW)
            self.vb.add_(lr * dvb)
            self.hb.add_(lr * dhb)
            return float(((v - vr) ** 2).mean())


def _reset_rbm(rbm: _RBM, data: torch.Tensor, seed: int) -> None:
    """方差匹配初始化：让 v@W 的 std ≈ 1（h 有真实方差），并把偏置清零。

    为什么需要：2400 维输入 × 0.01 尺度初始化时预激活 std ≈ 0.25、深层 h2 直接退化成常数
    （审计 §4 实测 h2 std 0.00605）。这里按输入实际方差定尺度，深层不再塌缩。
    """
    n_vis, n_hid = int(rbm.W.shape[0]), int(rbm.W.shape[1])
    var = float(data.var()) if int(data.numel()) > 1 else 1.0
    scale = 1.0 / max(float(np.sqrt(n_vis * max(var, 1e-6))), 1e-9)
    g = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        rbm.W.copy_(torch.randn(n_vis, n_hid, generator=g) * scale)
        rbm.vb.zero_()
        rbm.hb.zero_()


class _DBNNet(nn.Module):
    """两层 RBM 权重初始化成 2 个 sigmoid 隐层，再接 Linear(80) 分类头。"""

    def __init__(self, rbm1: _RBM, rbm2: _RBM):
        super().__init__()
        self.fc1 = nn.Linear(rbm1.W.shape[0], rbm1.W.shape[1])
        self.fc2 = nn.Linear(rbm2.W.shape[0], rbm2.W.shape[1])
        with torch.no_grad():
            self.fc1.weight.copy_(rbm1.W.t())
            self.fc1.bias.copy_(rbm1.hb)
            self.fc2.weight.copy_(rbm2.W.t())
            self.fc2.bias.copy_(rbm2.hb)
        self.head = nn.Linear(rbm2.W.shape[1], _BALLS)

    def forward(self, x):
        h = torch.sigmoid(self.fc1(x.flatten(1)))
        h = torch.sigmoid(self.fc2(h))
        return self.head(h)


@register
class DBNMethod(_DeepBase):
    """深度信念网络(DBN)：30×80 展平成 2400 维，两层 RBM（2400→128→32）逐层 CD-1 预训练 8 epoch，
    再接 Linear(32→80) 用 BCE 微调 8 epoch（lr 3e-4）。

    修复要点（S4/S5/S7）：
    * CD-1 的重建 MSE 逐 epoch 回传到 self.diag_["dbn"]["mse1"/"mse2"]，不再被丢弃；
    * rbm1 训完**冻结**（之后只读 prop_h）再训 rbm2，两层不再交替更新；
    * rbm2 宽度 64→32（深层不再过宽塌缩）；
    * rbm1 的最终重建 mse 必须优于常数基线 p(1-p)（数据密度 0.25 → 0.1875），
      否则**弃用该层预训练权重**、回退为方差匹配随机初始化（记录在 diag_["dbn"]["pretrain_ok"]）。
      注：iid 0/1 数据上常数基线就是理论最优重构，预训练只能靠"记忆训练批"勉强低于它 ——
      这正是本项目要如实披露的结论。
    """

    key = "dbn"
    name = "深度信念网络(DBN)"
    paper = "RBM 逐层无监督预训练 + 有监督微调的经典深度信念网络"

    epochs = 8            # 微调 epoch（原 12）
    lr = 3e-4             # 微调 lr（原 1e-3）
    pretrain_epochs = 8   # 每层 CD-1 epoch
    cd_lr = 1e-3          # CD-1 lr（原 0.01，2400 维上过冲）
    h1 = 128
    h2 = 32

    def _pretrain(self, rbm: _RBM, data: torch.Tensor, base_mse: float,
                  seed: int, tag: str) -> tuple[list[float], bool]:
        """逐 epoch 的 CD-1，返回 (每 epoch 平均重建 mse, 是否优于常数基线)。"""
        n = int(data.shape[0])
        trace: list[float] = []
        for ep in range(int(self.pretrain_epochs)):
            g = torch.Generator().manual_seed(int(seed) + 1009 * ep)
            perm = torch.randperm(n, generator=g)
            tot, cnt = 0.0, 0
            for i in range(0, n, self.batch):
                sel = perm[i:i + self.batch]
                if int(sel.numel()) < 8:
                    continue
                tot += rbm.cd1(data[sel], lr=self.cd_lr)     # S5：不再丢弃返回值
                cnt += 1
            trace.append(round(tot / max(cnt, 1), 6))
        ok = bool(trace and trace[-1] < base_mse - 1e-6)
        if not ok:      # 预训练判负 → 弃用该层权重（回退方差匹配随机初始化）
            _reset_rbm(rbm, data, seed + 7)
        self.diag_.setdefault("dbn", {}).setdefault(f"{tag}_trace", trace)
        return trace, ok

    def _train(self, X, Y, hist, upto):
        torch.manual_seed(SEED)
        V = X.reshape(X.shape[0], -1)                    # (S, 2400)
        Vt = _t(V)
        p1 = float(Vt.mean())
        base1 = p1 * (1.0 - p1)                          # 常数基线 MSE = 0.1875 (p=0.25)
        rbm1 = _RBM(V.shape[1], self.h1, seed=SEED)
        _reset_rbm(rbm1, Vt, SEED)
        _, ok1 = self._pretrain(rbm1, Vt, base1, SEED, "rbm1")
        with torch.no_grad():                            # rbm1 冻结，只读
            H1 = rbm1.prop_h(Vt)
        p2 = float(H1.mean())
        base2 = p2 * (1.0 - p2)
        rbm2 = _RBM(int(H1.shape[1]), self.h2, seed=SEED + 1)
        _reset_rbm(rbm2, H1, SEED + 1)
        _, ok2 = self._pretrain(rbm2, H1, base2, SEED + 1, "rbm2")
        model = _DBNNet(rbm1, rbm2)
        with torch.no_grad():                            # 微调前的隐层活跃度（判断是否是"构造即塌缩"）
            h2_init = torch.sigmoid(model.fc2(torch.sigmoid(model.fc1(Vt))))
            h2_init_std = float(h2_init.std(dim=0).mean())
        model = _fit_bce(model, X, Y, self.epochs, self.lr, self.batch)
        with torch.no_grad():
            h1 = torch.sigmoid(model.fc1(Vt))
            h2 = torch.sigmoid(model.fc2(h1))
            self.diag_["dbn"] = {
                **self.diag_.get("dbn", {}),
                "base_mse1": round(base1, 6),
                "mse1_final": self.diag_.get("dbn", {}).get("rbm1_trace", [None])[-1],
                "mse2_final": self.diag_.get("dbn", {}).get("rbm2_trace", [None])[-1],
                "pretrain_ok": bool(ok1),
                "pretrain_ok2": bool(ok2),
                "h1_mean": round(float(h1.mean()), 6),
                "h1_std": round(float(h1.std(dim=0).mean()), 6),
                "h2_mean": round(float(h2.mean()), 6),
                "h2_std": round(float(h2.std(dim=0).mean()), 6),
                "h2_std_init": round(h2_init_std, 6),
                "epochs_finetune": int(self.epochs),
                "lr_finetune": float(self.lr),
                "params": int(sum(p.numel() for p in model.parameters())),
            }

        def fn(x1):
            with torch.no_grad():
                return model(_t(x1)).numpy()
        return fn


# ---------------------------------------------------------------------------
# 5) Transformer + GAN
# ---------------------------------------------------------------------------
class _TFGen(nn.Module):
    """生成器：序列(30×80) ⊕ 每步广播的 z(16) → Linear(96→64) + 位置编码
    → 2 层 4 头 TransformerEncoder(d_model=64) → 末步 Linear(64→80)。

    **forward 返回 raw logits，不是概率**（S12：原 docstring 说 sigmoid 概率，实际没有 sigmoid）；
    sigmoid 只在 _train_gan 的对抗项与 _gan_samples 里显式做。
    """

    def __init__(self, d: int = 64, heads: int = 4, layers: int = 2, z: int = 16, T: int = L_SEQ):
        super().__init__()
        self.z = z
        self.inp = nn.Linear(_BALLS + z, d)
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=128,
                                           dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, _BALLS)

    def forward(self, z, cond):
        b, t, _ = cond.shape
        h = self.inp(torch.cat([cond, z.unsqueeze(1).expand(b, t, self.z)], dim=-1))
        h = self.enc(h + self.pos[:, :t])
        return self.head(h[:, -1, :])          # raw logits


class _MLPDisc(nn.Module):
    """小判别器：对 80 维候选向量做 MLP(80→64→32→1) 真伪判别。

    cond 参数保留但**不参与计算**（S13）：TF-GAN 的 D 实际是"无条件"判真伪。
    这是刻意的 —— 条件信息已经全部由 G 吃下，D 只负责让输出更接近真实开奖图的形态；
    若要真正 conditional-D 需要重做条件链路，超出本次修复范围，已在报告里标注。
    """

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(_BALLS, hidden), nn.LeakyReLU(0.2, True),
            nn.Linear(hidden, hidden // 2), nn.LeakyReLU(0.2, True),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x, cond=None):
        return self.net(x)


@register
class TransformerGANMethod(_DeepBase):
    """Transformer+GAN：2 层 4 头 d_model=64 的 TransformerEncoder 当生成器（带 z16 潜码），
    配 80→64→32→1 的小判别器做对抗训练；生成器 sigmoid 输出即 80 个开出概率。

    条件输入是最近 30 期的完整 0/1 序列，位置编码让注意力能区分期次远近；
    12 epoch / batch 128 / Adam 2e-4(0.5,0.999)；
    损失 = 对抗项 + 1.0 × BCE(G(z,cond), Y)（S1）；推理 8 个互异 z 的平均 sigmoid 概率（S2）
    + 判别器逐号贡献（S3）+ Σp=20 校准（S4）。

    名实说明（2026-12-21 审计 §六 → 2026-12-28 修复）：与 dcgan 同源，生成器由 λ=1 的正监督项主导，
    **判别器 D 现在真进排序**：``score = 0.5·z(G 采样均值) + 0.5·z(D 逐号贡献)``，
    D 贡献 ptp 记在 `diag_["transformer_gan_d"]`。历史 5.160 为"D 不进排序"口径，可对照。
    """

    key = "transformer_gan"
    name = "Transformer+GAN"
    paper = "Transformer 编码器作生成器 + 轻量判别器的对抗式序列建模（对抗正则的监督生成模型）"

    def _train(self, X, Y, hist, upto):
        torch.manual_seed(SEED)
        G = _TFGen()
        D = _MLPDisc()
        G = _train_gan(G, D, X, Y, self.epochs, self.batch, lr=2e-4)
        self.diag_["gan"] = dict(getattr(G, "train_stats", {}))
        self.diag_["params"] = {"G": int(sum(p.numel() for p in G.parameters())),
                                "D": int(sum(p.numel() for p in D.parameters()))}
        self._gan_probe_ = lambda x1, k=GAN_K, seed=SEED: _gan_samples(G, x1, k, seed)

        def fn(x1):
            arr = np.asarray(x1, dtype=np.float32)
            while arr.ndim > 3:
                arr = arr[0]
            arr = arr.reshape(1, L_SEQ, NUM_BALLS)
            p = np.asarray(_gan_infer(G, arr), dtype=np.float64).reshape(-1)
            contrib = _disc_contrib(D, arr)
            self.diag_["transformer_gan_d"] = {
                "d_contrib_ptp": round(float(np.ptp(contrib)), 6),
                "d_contrib_mean": round(float(contrib.mean()), 6),
                "w_g": 0.5, "w_d": 0.5,
            }
            return 0.5 * _z(p) + 0.5 * _z(contrib)

        return fn


__all__ = ["LSTMMethod", "DCGANMethod", "AttentionLSTMMethod", "DBNMethod",
           "TransformerGANMethod"]
