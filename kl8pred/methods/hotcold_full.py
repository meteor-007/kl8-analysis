# -*- coding: utf-8 -*-
"""冷热号分析法 · 完整版（hot_cold_v2）。

与基线 `hot_cold`（两个信号线性相加成一维分数）的区别，是四件"完整版"才做的事：

1. **分组**：按 10/30/100 期加权热度分位 + 遗漏阈值，把 80 个号分成
   极热 / 热 / 温 / 冷 / 极冷 五档，出名单（不是只给一串分数）。
2. **双策略 + 配比**：追热（延续）与抄底（回补）是两套相反假设，分别出名单，
   再按 `ratio_hot : 20-ratio_hot` 配比选号 —— 而不是把两个分数加权相加自我对冲。
3. **轮动检测**：`rate5 - rate10`（近 5 期出现率减去近 10 期）作为动量，
   抓"冷转热"（动量高但热度低）与"热转冷"（热度高但动量负）。
4. **分区均衡**：把 1-80 切成 8 个区（每区 10 号），选号时限制每区最多 `zone_cap`
   个、至少 `zone_min` 个，避免 20 个号全挤在热区。

契约一致性：`scores()` 仍返回 80 维分数，但**分数即最终选号结果**——
被选中的 20 个号拿到 9.0 起步的名次分，未选中的按原始热度压缩到 [0,1]。
这样回测的命中数（命中/期）统计的就是"分组+配比+分区"这套完整策略，
而不是一个未被约束的排序。AUC 因此反映的是"该策略的选号排序"，含义需按其定义理解。
"""
from __future__ import annotations

import numpy as np

from ..core import features as F
from ..core.contract import DRAW_SIZE, NUM_BALLS, Method, register

ZONES = 8
ZONE_SIZE = NUM_BALLS // ZONES          # 每区 10 个号
GROUP_NAMES = ["极热", "热", "温", "冷", "极冷"]


def _z(x) -> np.ndarray:
    """稳健 z 分数（中位数/MAD），退化时退回标准差。"""
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    scale = 1.4826 * float(np.median(np.abs(x - med)))
    if scale < 1e-9:
        scale = float(x.std())
    if scale < 1e-9:
        return np.zeros_like(x)
    return (x - med) / scale


@register
class HotColdFull(Method):
    """冷热号完整版：分组 + 双策略配比 + 轮动 + 分区均衡。"""

    key = "hot_cold_v2"
    name = "冷热号分析法（完整版）"
    family = "statistical"
    cost = "low"
    paper = ("多窗口热度分组 + 追热/抄底双策略配比 + 冷热轮动动量 + 分区均衡约束"
             "（Mahmoud 冷热分组、遗漏回补与分区平衡的工程化合并）")

    # ── 参数 ────────────────────────────────────────────────────────────
    def _p(self, name: str, default: float) -> float:
        return float(self.params.get(name, default))

    # ── 组件 1：三窗口热度 ──────────────────────────────────────────────
    def _heat(self, hist, upto: int) -> np.ndarray:
        w10, w30, w100 = self._p("w10", 0.5), self._p("w30", 0.3), self._p("w100", 0.2)
        return (w10 * _z(F.frequency_rate(hist, upto, 10))
                + w30 * _z(F.frequency_rate(hist, upto, 30))
                + w100 * _z(F.frequency_rate(hist, upto, 100)))

    # ── 组件 3：轮动动量 ────────────────────────────────────────────────
    def _momentum(self, hist, upto: int) -> np.ndarray:
        r5 = F.frequency_rate(hist, upto, 5)
        r10 = F.frequency_rate(hist, upto, 10)
        return r5 - r10

    # ── 组件 1b：遗漏压力 ──────────────────────────────────────────────
    def _rebound(self, hist, upto: int) -> np.ndarray:
        om = F.omission(hist, upto)
        gap = np.clip(F.gap_mean(hist, upto), 1.0, None)
        return np.log1p((om + 1.0) / (gap + 1.0))

    # ── 分组：五档名单 ─────────────────────────────────────────────────
    def classify(self, hist, upto: int) -> dict:
        """返回 {"heat","momentum","rebound","groups":{档名:[号…]},"picks":[…]}=。"""
        heat = self._heat(hist, upto)
        mom = self._momentum(hist, upto)
        reb = self._rebound(hist, upto)
        om = F.omission(hist, upto)
        gap = np.clip(F.gap_mean(hist, upto), 1.0, None)
        overdue_ratio = (om + 1.0) / (gap + 1.0)

        # 分档：热度分位 5 档；"极冷"再按遗漏是否 > 2×期望间隔 强制归入
        order = np.argsort(-heat)
        groups = {g: [] for g in GROUP_NAMES}
        per = NUM_BALLS // len(GROUP_NAMES)
        for rank, idx in enumerate(order):
            g = GROUP_NAMES[min(rank // per, len(GROUP_NAMES) - 1)]
            groups[g].append(int(idx) + 1)
        extreme_cold = [i + 1 for i in range(NUM_BALLS) if overdue_ratio[i] >= self._p("extreme_ratio", 2.0)]
        # 极冷档并入"极冷"名单（去重），并从其它档移除，保证五档互斥且并集为 1..80
        for num in extreme_cold:
            for g in GROUP_NAMES[:-1]:
                if num in groups[g]:
                    groups[g].remove(num)
            if num not in groups["极冷"]:
                groups["极冷"].append(num)

        picks = self._select(heat, mom, reb, overdue_ratio)
        return {
            "heat": heat, "momentum": mom, "rebound": reb,
            "overdue_ratio": overdue_ratio, "groups": groups, "picks": picks,
        }

    # ── 组件 2+4：配比 + 分区均衡选号 ──────────────────────────────────
    def _select(self, heat, mom, reb, overdue_ratio) -> list[int]:
        ratio_hot = int(self._p("ratio_hot", 12))
        ratio_hot = max(0, min(DRAW_SIZE, ratio_hot))
        n_cold = DRAW_SIZE - ratio_hot

        cold_gate = self._p("cold_gate", 1.0)     # 冷号只从"遗漏≥中位数"的池里挑
        pick: list[int] = []
        used = set()

        def take(ranked, need, pool_gate=None):
            for idx in ranked:
                if len(pick) >= DRAW_SIZE or need <= 0:
                    return
                num = int(idx) + 1
                if num in used:
                    continue
                if pool_gate is not None and not pool_gate[idx]:
                    continue
                pick.append(num)
                used.add(num)
                need -= 1

        # A. 追热：热度最高，且动量不低于中位数（正在变热的号，不是衰减中的热号）
        mom_hi = mom >= np.median(mom)
        take(np.argsort(-heat), ratio_hot, pool_gate=mom_hi)

        # B. 抄底：遗漏压力最大，且热度不在前 1/4（真冷），动量不低于中位数（在回补）
        cold_pool = (overdue_ratio >= cold_gate) & (heat <= np.quantile(heat, 0.75))
        cold_rank = np.argsort(-(reb + self._p("mom_weight", 0.5) * _z(mom)))
        take(cold_rank, n_cold, pool_gate=cold_pool)

        # C. 兜底：还缺就按综合分补（热度 + 回补），保证 20 个
        if len(pick) < DRAW_SIZE:
            combo = _z(heat) + self._p("rebound_weight", 0.5) * _z(reb)
            take(np.argsort(-combo), DRAW_SIZE - len(pick))

        # D. 分区均衡：每区最多 zone_cap 个，超出则把排位靠后的挤到别的区
        cap = int(self._p("zone_cap", 4))
        zmin = int(self._p("zone_min", 1))
        final = self._rebalance(pick, heat, reb, cap, zmin)
        return final

    def _zone(self, num: int) -> int:
        return (num - 1) // ZONE_SIZE

    def _rebalance(self, pick: list[int], heat, reb, cap: int, zmin: int) -> list[int]:
        combo = _z(heat) + 0.5 * _z(reb)
        rank = {int(i) + 1: float(combo[i]) for i in range(NUM_BALLS)}
        chosen = list(dict.fromkeys(pick))[:DRAW_SIZE]
        candidates = [i + 1 for i in range(NUM_BALLS) if i + 1 not in chosen]
        candidates.sort(key=lambda n: -rank[n])

        def counts(sel):
            c = [0] * ZONES
            for n in sel:
                c[self._zone(n)] += 1
            return c

        # ① 溢出裁剪：每区最多 cap 个，按"区内最弱"剔除
        for _ in range(NUM_BALLS):
            c = counts(chosen)
            over = [z for z in range(ZONES) if c[z] > cap]
            if not over:
                break
            z = max(over, key=lambda zz: c[zz])
            in_zone = [n for n in chosen if self._zone(n) == z]
            worst = min(in_zone, key=lambda n: rank[n])
            chosen.remove(worst)
            candidates.append(worst)
            candidates.sort(key=lambda n: -rank[n])

        # ② 补齐到 20 个（裁掉的位子用全局最强者填，若与 cap 冲突则跳过）
        while len(chosen) < DRAW_SIZE:
            c = counts(chosen)
            nxt = next((n for n in candidates if n not in chosen and c[self._zone(n)] < cap), None)
            if nxt is None:
                nxt = next((n for n in candidates if n not in chosen), None)
            if nxt is None:
                break
            chosen.append(nxt)

        # ③ 保证每区至少 zmin 个：从超额区换人（不改变总数）
        for _ in range(NUM_BALLS):
            c = counts(chosen)
            short = [z for z in range(ZONES) if c[z] < zmin]
            if not short:
                break
            tgt = min(short, key=lambda zz: c[zz])
            backfill = next((n for n in candidates if n not in chosen and self._zone(n) == tgt), None)
            if backfill is None:
                break
            donators = [n for n in chosen if c[self._zone(n)] > max(zmin, 1)]
            if not donators:
                break
            donor = min(donators, key=lambda n: rank[n])
            chosen.remove(donor)
            chosen.append(backfill)
            candidates.append(donor)
            candidates.sort(key=lambda n: -rank[n])

        return sorted(set(chosen))[:DRAW_SIZE]

    # ── 契约入口 ────────────────────────────────────────────────────────
    def scores(self, hist, upto: int) -> np.ndarray:
        upto = int(upto)
        if upto < 10:
            return np.zeros(NUM_BALLS)
        heat = self._heat(hist, upto)
        mom = self._momentum(hist, upto)
        reb = self._rebound(hist, upto)
        om = F.omission(hist, upto)
        gap = np.clip(F.gap_mean(hist, upto), 1.0, None)
        picks = self._select(heat, mom, reb, (om + 1.0) / (gap + 1.0))

        # 选中的 20 个号排前列（保持区内相对强弱），未选中压缩到 [0,1]
        base = _z(heat) * 0.5 + _z(reb) * 0.5
        sel_rank = sorted(picks, key=lambda n: -base[n - 1])
        out = np.empty(NUM_BALLS, dtype=np.float64)
        lo = base.min() - 1.0
        span = max(base.max() - lo, 1e-9)
        for i in range(NUM_BALLS):
            out[i] = (base[i] - lo) / span * 0.9          # 未选中：0~0.9
        for j, num in enumerate(sel_rank):
            out[num - 1] = 9.0 - j * 0.01                  # 选中：9.0 递减
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
