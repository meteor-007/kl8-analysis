# -*- coding: utf-8 -*-
"""深度族 · 修复版（对应审计发现的 3 个深度缺陷；不动 deep.py 的任何既有行为）。

三个新 key
----------
``lstm_v2``
    修「塌陷到 0.25 常数解」：旧版训练集 BCE 0.56208–0.56351 与"恒输出 0.25"的地板
    0.56234 无法区分 → 模型没学到东西。修法四条全上：
      ① BCE 辅助项加 pos_weight=3（正例 20/80 稀缺）；
      ② 主损失换成 **listwise CE**：对 80 号做 softmax，目标分布 q=y/20（每期恰开 20 个），
         CE 地板 = ln80 = 4.38203；
      ③ 容量提高：hidden 32→64、epochs 100、Adam 1e-3 + 余弦退火；
      ④ 输入按列 z-score（统计量只取自训练窗）。
    验收：训练集 CE 必须显著低于 4.38203、BCE 必须低于 0.56234，首末 epoch 损失写入 diag。

``dbn_v2``
    修「RBM 预训练失效」：旧版 CD-1 重建 MSE 0.2485 > 常数基线 0.1875，
    pretrain_ok=false 却仍把（方差匹配随机初始化的）权重当预训练权重用 → 实为随机 MLP。
    修法：① CD-k（k=5）+ 逐 epoch 学习率衰减 + 每轮重建 MSE 监控；
          ② **只有 MSE < 0.1875 才采用**预训练权重，否则 pretrain_ok=False 且
             **显式降级为单层有监督网络**（不再偷偷用未训练权重）；
          ③ recon_mse_ / recon_trace_ 供查。

``dcgan_v2``
    修「判别器不参与打分」：旧版 scores 只用 G 的采样频率，D 只在训练期当对手。
    修法：scores = 0.5·z(G 的 k 采样概率均值) + 0.5·z(D 的逐号贡献) − 0.5·z(逐号采样 std)，
    其中 D 的逐号贡献 = D(x) − D(把第 i 号翻转后的 x)（80 号一次批量前向），
    采样方差大的号被降权 —— 让 D 与采样不确定性都真正进入排序链路。

契约（与 deep.py 的 _DeepBase 一致）
------------------------------------
* 继承 ``_DeepBase``（family="deep"、cost="high"、按 upto//retrain_gap 分桶缓存、异常兜底计数）；
* 只实现 ``_train``，``scores(hist, upto)`` 由基类提供，只读 ``hist.mask[:upto]``；
* 分数不是常数（listwise/加权组合保证），异常走 ``_fallback()`` 并累加 ``fallback_hits_``。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..core.contract import DRAW_SIZE, NUM_BALLS, register
from .deep import (  # 只复用工具与基类，不修改 deep.py
    GAN_K,
    L_SEQ,
    SEED,
    _DBNNet,
    _DCGen1d,
    _DCDisc1d,
    _DeepBase,
    _RBM,
    _fit_bce,
    _gan_samples,
    _reset_rbm,
    _t,
    _train_gan,
)

CE_FLOOR = float(np.log(NUM_BALLS))     # 4.38203：80 号均匀 softmax 的 CE 地板
BCE_FLOOR = 0.56234                     # 恒输出 p=0.25 的 BCE 地板


def _calib_rows_bce(logits: np.ndarray, Y: np.ndarray, target: float = float(DRAW_SIZE),
                    iters: int = 60) -> tuple[np.ndarray, float]:
    """逐期 Σp=target 校准后的概率与 BCE（复刻 _calib20 的打分链路，矢量化）。"""
    s = np.asarray(logits, dtype=np.float64)
    sd = s.std(axis=1, keepdims=True)
    a = 1.0 / (sd + 1e-12)
    lo = np.full((s.shape[0], 1), -200.0)
    hi = np.full((s.shape[0], 1), 200.0)
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        tot = (1.0 / (1.0 + np.exp(-(a * s + mid)))).sum(axis=1, keepdims=True)
        lo = np.where(tot < target, mid, lo)
        hi = np.where(tot < target, hi, mid)
    b = 0.5 * (lo + hi)
    p = np.clip(1.0 / (1.0 + np.exp(-(a * s + b))), 1e-12, 1.0 - 1e-12)
    y = np.asarray(Y, dtype=np.float64)
    bce = float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean())
    return p, bce


# ---------------------------------------------------------------------------
# 1) lstm_v2：z-score + pos_weight + listwise CE + hidden 64 + 余弦退火
# ---------------------------------------------------------------------------
class _LSTMV2Net(nn.Module):
    """单层 LSTM(hidden=64) → Linear(80) logits（容量约为旧版 3.9 倍）。"""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(NUM_BALLS, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, NUM_BALLS)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1, :])


def _fit_listwise(model: nn.Module, Xn: np.ndarray, Y: np.ndarray, epochs: int = 100,
                  lr: float = 1e-3, batch: int = 128, pos_weight: float = 3.0,
                  seed: int = SEED) -> tuple[nn.Module, dict]:
    """listwise CE（主）+ pos_weight BCE（辅）训练，余弦退火，返回 (model, 损失证据)。

    listwise 的目标：每期 80 号做 softmax，真实开出的 20 号均分全部概率质量（q=y/20）。
    这直接把「一期恰开 20 个」的结构写进目标，比逐号独立 BCE 强（BCE 下 80 个 sigmoid
    各自为战，最优解就是常数 0.25）。

    另加基数项 ((Σp−20)²/80)：softmax 结构不会自动让 sigmoid 之和等于 20，
    没有它 p 的均值会漂到 0.48，BCE 就失去可比性（Σp=20 校准后的 BCE 才是打分实际用的量）。
    """
    torch.manual_seed(seed)
    Xt, Yt = _t(Xn), _t(Y)
    n = int(Xt.shape[0])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1))
    log_softmax = nn.LogSoftmax(dim=1)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
    q = Yt / Yt.sum(dim=1, keepdim=True).clamp_min(1.0)
    ce_hist: list[float] = []
    bce_hist: list[float] = []
    for _ep in range(int(epochs)):
        model.train()
        perm = torch.randperm(n)
        ce_sum = bce_sum = 0.0
        n_b = 0
        for i in range(0, n, batch):
            sel = perm[i:i + batch]
            xb, yb, qb = Xt[sel], Yt[sel], q[sel]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            l_ce = -(qb * log_softmax(logits)).sum(dim=1).mean()
            l_bce = bce(logits, yb)
            p = torch.sigmoid(logits)
            l_card = ((p.sum(dim=1) - float(DRAW_SIZE)) ** 2).mean() / float(NUM_BALLS)
            loss = l_ce + 0.25 * l_bce + 0.02 * l_card   # 主 listwise，辅 BCE，基数项
            loss.backward()
            opt.step()
            ce_sum += float(l_ce.detach())
            bce_sum += float(l_bce.detach())
            n_b += 1
        sched.step()
        ce_hist.append(ce_sum / max(n_b, 1))
        bce_hist.append(bce_sum / max(n_b, 1))
    # 训练集全量损失（无梯度、无增广）：报告用证据
    model.eval()
    with torch.no_grad():
        logits = model(Xt)
        ce_full = float(-(q * log_softmax(logits)).sum(dim=1).mean())
        bce_full = float(nn.functional.binary_cross_entropy_with_logits(
            logits, Yt, pos_weight=torch.tensor(float(pos_weight))))
        p = torch.sigmoid(logits)
        p_mean = float(p.mean())
        p_std_cols = float(p.std(dim=0).mean())
    p_cal, bce_cal = _calib_rows_bce(logits.numpy(), Yt.numpy())
    stats = {
        "epochs": int(epochs),
        "lr": float(lr),
        "lr_final": float(sched.get_last_lr()[0]),
        "pos_weight": float(pos_weight),
        "hidden": 64,
        "loss": "listwise_ce + 0.25*pos_weight_bce",
        "ce_first_epoch": round(ce_hist[0], 5),
        "ce_last_epoch": round(ce_hist[-1], 5),
        "ce_train_full": round(ce_full, 5),
        "ce_floor_ln80": round(CE_FLOOR, 5),
        "ce_gain_vs_floor": round(CE_FLOOR - ce_full, 5),
        "bce_first_epoch": round(bce_hist[0], 6),
        "bce_last_epoch": round(bce_hist[-1], 6),
        "bce_train_full": round(bce_full, 6),
        "bce_floor": BCE_FLOOR,
        "bce_gain_vs_floor": round(BCE_FLOOR - bce_full, 6),
        "bce_calib_full": round(bce_cal, 6),
        "bce_calib_gain_vs_floor": round(BCE_FLOOR - bce_cal, 6),
        "p_mean": round(p_mean, 6),
        "p_cal_mean": round(float(p_cal.mean()), 6),
        "p_col_std_mean": round(p_std_cols, 6),
        "learned": bool(ce_full < CE_FLOOR - 0.05 and bce_cal < BCE_FLOOR - 5e-4),
        "params": int(sum(pp.numel() for pp in model.parameters())),
    }
    return model, stats


@register
class LSTMV2Method(_DeepBase):
    """LSTM 修复版：列 z-score → 单层 LSTM(hidden=64) → listwise CE 训练 → Σp=20 校准。"""

    key = "lstm_v2"
    name = "LSTM预测法·修复版"
    family = "deep"
    cost = "high"
    paper = "对 80 号做 listwise 交叉熵（每期恰开 20）的 LSTM 时序模型，带正例加权与余弦退火"

    epochs = 100
    batch = 128
    lr = 1e-3

    def _train(self, X, Y, hist, upto):
        torch.manual_seed(SEED)
        mu = X.mean(axis=(0, 1), keepdims=True)              # (1,1,80)
        sd = X.std(axis=(0, 1), keepdims=True) + 1e-6
        Xn = (X - mu) / sd
        model, stats = _fit_listwise(_LSTMV2Net(64), Xn, Y, self.epochs, self.lr,
                                     self.batch, pos_weight=3.0)
        self.diag_["lstm_v2"] = stats

        def fn(x1):
            arr = np.asarray(x1, dtype=np.float32)
            while arr.ndim > 3:
                arr = arr[0]
            arr = ((arr - mu) / sd).astype(np.float32)
            with torch.no_grad():
                return model(_t(arr)).numpy()
        return fn


# ---------------------------------------------------------------------------
# 2) dbn_v2：CD-k（k=5）+ lr 衰减 + MSE 门槛 + 明确降级
# ---------------------------------------------------------------------------
class _RBMv2(nn.Module):
    """Bernoulli-Bernoulli RBM，CD-k（默认 k=5，均值场 Gibbs，降方差）。"""

    def __init__(self, n_vis: int, n_hid: int, seed: int = SEED):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.W = nn.Parameter(torch.randn(n_vis, n_hid, generator=g) * (1.0 / np.sqrt(n_vis)))
        self.vb = nn.Parameter(torch.zeros(n_vis))
        self.hb = nn.Parameter(torch.zeros(n_hid))

    def prop_h(self, v):
        return torch.sigmoid(v @ self.W + self.hb)

    def prop_v(self, h):
        return torch.sigmoid(h @ self.W.t() + self.vb)

    def cd_k(self, v, k: int = 5, lr: float = 1e-3, wd: float = 1e-4) -> float:
        """CD-k 一步，返回本批重建 MSE（k 步 Gibbs 后的重建，不再是一步 CD-1）。"""
        with torch.no_grad():
            p_h0 = self.prop_h(v)
            h = p_h0
            vr = self.prop_v(h)
            for _ in range(int(k)):
                vr = self.prop_v(h)
                h = self.prop_h(vr)
            p_hk = h
            vr = self.prop_v(p_hk)
            m = float(v.shape[0])
            dW = (v.t() @ p_h0 - vr.t() @ p_hk) / m - wd * self.W
            dvb = (v - vr).mean(dim=0)
            dhb = (p_h0 - p_hk).mean(dim=0)
            self.W.add_(lr * dW)
            self.vb.add_(lr * dvb)
            self.hb.add_(lr * dhb)
            return float(((v - vr) ** 2).mean())


class _DBN1Net(nn.Module):
    """单层有监督网络（预训练被判负时的降级形态）：2400 → sigmoid(128) → 80。"""

    def __init__(self, n_vis: int, h1: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(n_vis, h1)
        self.head = nn.Linear(h1, NUM_BALLS)

    def forward(self, x):
        return self.head(torch.sigmoid(self.fc1(x.flatten(1))))


@register
class DBNV2Method(_DeepBase):
    """DBN 修复版：CD-5 + lr 衰减 + 重建 MSE 门槛；不达标就降级为单层有监督。"""

    key = "dbn_v2"
    name = "深度信念网络(DBN)·修复版"
    family = "deep"
    cost = "high"
    paper = "CD-k 逐层预训练并做重建 MSE 验收的 DBN；预训练无效时降级为单层有监督网络"

    epochs = 20            # 有监督微调 epoch（旧 8）
    lr = 1e-3              # 微调 lr（旧 3e-4）
    pretrain_epochs = 12   # 每层 CD-k epoch
    cd_lr = 1e-3
    cd_k = 5
    h1 = 128
    h2 = 32

    def _pretrain(self, rbm, data, base_mse: float, seed: int, tag: str):
        """逐 epoch CD-k + lr 衰减，返回 (mse 轨迹, 是否达标)。"""
        n = int(data.shape[0])
        trace: list[float] = []
        lr0 = float(self.cd_lr)
        for ep in range(int(self.pretrain_epochs)):
            lr = lr0 * (0.9 ** ep)                       # 学习率衰减
            g = torch.Generator().manual_seed(int(seed) + 1009 * ep)
            perm = torch.randperm(n, generator=g)
            tot, cnt = 0.0, 0
            for i in range(0, n, self.batch):
                sel = perm[i:i + self.batch]
                if int(sel.numel()) < 8:
                    continue
                tot += rbm.cd_k(data[sel], k=self.cd_k, lr=lr)
                cnt += 1
            trace.append(round(tot / max(cnt, 1), 6))
        ok = bool(trace and trace[-1] < base_mse - 1e-4)
        self.diag_.setdefault("dbn_v2", {})[f"{tag}_trace"] = trace
        return trace, ok

    def _train(self, X, Y, hist, upto):
        torch.manual_seed(SEED)
        V = X.reshape(X.shape[0], -1)
        Vt = _t(V)
        p1 = float(Vt.mean())
        base1 = p1 * (1.0 - p1)                          # 0.1875（密度 0.25 的常数基线）
        rbm1 = _RBMv2(V.shape[1], self.h1, seed=SEED)
        _reset_rbm(rbm1, Vt, SEED)
        trace1, ok1 = self._pretrain(rbm1, Vt, base1, SEED, "rbm1")
        self.recon_mse_ = float(trace1[-1]) if trace1 else float("nan")
        self.recon_trace_ = list(trace1)
        self.pretrain_ok_ = bool(ok1)

        if ok1:                                          # 预训练达标 → 两层 DBN
            with torch.no_grad():
                H1 = rbm1.prop_h(Vt)
            p2 = float(H1.mean())
            base2 = p2 * (1.0 - p2)
            rbm2 = _RBMv2(int(H1.shape[1]), self.h2, seed=SEED + 1)
            _reset_rbm(rbm2, H1, SEED + 1)
            trace2, ok2 = self._pretrain(rbm2, H1, base2, SEED + 1, "rbm2")
            model = _DBNNet(rbm1, rbm2)
            mode = "dbn_pretrained"
        else:                                            # 明确降级，不用未训练权重
            ok2, trace2 = False, []
            model = _DBN1Net(V.shape[1], self.h1)
            mode = "single_layer_supervised"
        model = _fit_bce(model, X, Y, self.epochs, self.lr, self.batch)
        self.diag_["dbn_v2"] = {
            **self.diag_.get("dbn_v2", {}),
            "mode": mode,
            "pretrain_ok": bool(ok1),
            "pretrain_ok2": bool(ok2),
            "base_mse1": round(base1, 6),
            "recon_mse_final": round(self.recon_mse_, 6),
            "recon_mse_beats_baseline": bool(ok1),
            "cd_k": int(self.cd_k),
            "pretrain_epochs": int(self.pretrain_epochs),
            "epochs_finetune": int(self.epochs),
            "lr_finetune": float(self.lr),
            "params": int(sum(p.numel() for p in model.parameters())),
        }

        def fn(x1):
            arr = np.asarray(x1, dtype=np.float32)
            while arr.ndim > 3:
                arr = arr[0]
            with torch.no_grad():
                return model(_t(arr)).numpy()
        return fn


# ---------------------------------------------------------------------------
# 3) dcgan_v2：判别器真的参与打分（逐号贡献）+ 采样方差降权
# ---------------------------------------------------------------------------
@register
class DCGANV2Method(_DeepBase):
    """DCGAN 修复版：scores 里 G 与 D 各占一半，采样方差大的号降权。

    名实说明（2026-12-21 审计，见 report\审计_总表.md §六）：与 dcgan 同属「带对抗正则的监督生成模型」——
    生成器仍以 λ=1 的正监督项 BCE(G(z,cond), Y) 主导目标函数，D 只提供对抗正则项。
    相对 v1 的修复点：v2 把 **D 的逐号贡献显式并入排序**，
    score = 0.5·z(G 采样均值) + 0.5·z(D 逐号贡献) − 0.5·z(采样 std)，D 贡献 ptp=0.2154 真进排序。
    之所以保留这个 key：v1→v2 的对照（4.900 → 4.970）本身就是"实现缺陷不是无效判定的原因"的证据，
    且不破坏历史报告与回测记录。
    """

    key = "dcgan_v2"
    name = "GAN (DCGAN)·修复版"
    family = "deep"
    cost = "high"
    paper = "DCGAN 生成概率与判别器逐号贡献加权融合的条件对抗建模；对抗训练 + 监督项（对抗正则的监督生成模型，D 进排序）"

    epochs = 20            # 旧 12
    batch = 128
    k_samples = 16         # 推理采样数（旧 8）

    def _train(self, X, Y, hist, upto):
        torch.manual_seed(SEED)
        G = _DCGen1d()
        D = _DCDisc1d()
        G = _train_gan(G, D, X, Y, self.epochs, self.batch, lr=2e-4)
        self.diag_["gan"] = dict(getattr(G, "train_stats", {}))

        def fn(x1):
            arr = np.asarray(x1, dtype=np.float32)
            while arr.ndim > 3:
                arr = arr[0]
            arr = arr.reshape(1, L_SEQ, NUM_BALLS)
            smp = _gan_samples(G, arr, self.k_samples, SEED)          # (k,80) 概率
            p = smp.mean(axis=0)
            sd = smp.std(axis=0)
            # D 的逐号贡献：把第 i 号翻转后 D 真伪分数的变化（80 个变体一次批量前向）
            with torch.no_grad():
                x0 = arr[0, -1, :]                                    # 当前 80 维状态
                base = float(D(_t(x0[None, :]), _t(arr))[0, 0])
                variants = np.repeat(x0[None, :], NUM_BALLS, axis=0)
                variants[np.arange(NUM_BALLS), np.arange(NUM_BALLS)] = 1.0 - x0
                cond = np.repeat(arr, NUM_BALLS, axis=0)
                dv = D(_t(variants), _t(cond)).numpy().reshape(-1)
            contrib = base - dv                                        # 该号对"真实感"的贡献

            def z(v):
                v = np.asarray(v, dtype=np.float64)
                return (v - v.mean()) / (v.std() + 1e-9)

            score = 0.5 * z(p) + 0.5 * z(contrib) - 0.5 * z(sd)         # 方差大 → 降权
            self.diag_["dcgan_v2"] = {
                "k_samples": int(self.k_samples),
                "gan_mean_p": round(float(p.mean()), 6),
                "gan_sample_std_mean": round(float(sd.mean()), 6),
                "d_contrib_ptp": round(float(contrib.max() - contrib.min()), 6),
                "w_g": 0.5, "w_d": 0.5, "w_var": -0.5,
                "score_ptp": round(float(score.max() - score.min()), 6),
            }
            return score
        return fn


__all__ = ["LSTMV2Method", "DBNV2Method", "DCGANV2Method"]
