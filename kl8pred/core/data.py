# -*- coding: utf-8 -*-
"""历史数据加载：只读本项目 data/ 目录下的两份自有档案。

行格式  date:2026-12-20,period:2026340,numbers:07-48-73-...
  - kl8_history_unordered.txt  2161 期（01→80 升序）
  - kl8_history_ordered.txt    2158 期（出球顺序；3 期官方从未提供）

约定：数组一律**时间正序**（索引 0 = 最旧一期），因此 `upto` 天然表示
"只能看到第 0..upto-1 期"，回测里 upto=t 即用第 t 期之前的数据预测第 t 期。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date as _date
from pathlib import Path

import numpy as np

NUM_BALLS = 80
DRAW_SIZE = 20
NUMBERS = np.arange(1, NUM_BALLS + 1)

ROOT = Path(__file__).resolve().parents[2]   # 本文件在 kl8pred/core/ 下，项目根是上两级
DATA = ROOT / "data"
UNORDERED_FILE = DATA / "kl8_history_unordered.txt"
ORDERED_FILE = DATA / "kl8_history_ordered.txt"

LINE_RE = re.compile(r"^date:(\d{4}-\d{2}-\d{2}),period:(\d+),numbers:([0-9\-]+)\s*$")


@dataclass
class History:
    """一次性载入的全量历史（不可变，供所有方法只读）。"""

    periods: np.ndarray        # (N,) int  期号，升序
    dates: list[str]           # (N,) ISO 日期
    ordinals: np.ndarray       # (N,) int  日期的 ordinal，用于间隔/休市分析
    draws: np.ndarray          # (N,20) 升序号码
    ordered: np.ndarray        # (N,20) 出球顺序；未知期整行为 -1
    order_known: np.ndarray    # (N,) bool 该期有出球顺序
    mask: np.ndarray           # (N,80) float 0/1，号 n 是否开出（1-based 列 = 号码）

    # -- 便捷视图 -------------------------------------------------------
    @property
    def n(self) -> int:
        return self.periods.shape[0]

    def slice_until(self, upto: int) -> "History":
        upto = max(0, min(int(upto), self.n))
        return History(
            periods=self.periods[:upto],
            dates=self.dates[:upto],
            ordinals=self.ordinals[:upto],
            draws=self.draws[:upto],
            ordered=self.ordered[:upto],
            order_known=self.order_known[:upto],
            mask=self.mask[:upto],
        )

    def latest_period(self) -> int:
        return int(self.periods[-1])

    # -- 序列工具 -------------------------------------------------------
    def ordered_rows(self) -> np.ndarray:
        """只有"有出球顺序"的期，按时间正序。"""
        idx = np.flatnonzero(self.order_known)
        return self.ordered[idx]

    def draw_sets(self, upto: int | None = None) -> list[np.ndarray]:
        m = self.mask if upto is None else self.mask[:upto]
        return [np.flatnonzero(row > 0) + 1 for row in m]


def _parse_file(path: Path) -> dict[int, tuple[str, list[int]]]:
    if not path.exists():
        return {}
    out: dict[int, tuple[str, list[int]]] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE_RE.match(raw.strip())
        if not m:
            continue
        nums = [int(t) for t in m.group(3).split("-") if t.strip().isdigit()]
        if len(nums) == DRAW_SIZE and len(set(nums)) == DRAW_SIZE and all(1 <= v <= NUM_BALLS for v in nums):
            out[int(m.group(2))] = (m.group(1), nums)
    return out


def load(data_dir: Path | None = None) -> History:
    """载入并交叉校验两份档案，返回按时间正序的 History。"""
    global UNORDERED_FILE, ORDERED_FILE
    unord_path = (Path(data_dir) / "kl8_history_unordered.txt") if data_dir else UNORDERED_FILE
    ord_path = (Path(data_dir) / "kl8_history_ordered.txt") if data_dir else ORDERED_FILE

    base = _parse_file(unord_path)
    if not base:
        raise FileNotFoundError(
            f"未找到无序档案：{unord_path}\n"
            f"（数据应位于项目根 data/ 目录；若确实缺失，先跑 "
            f"`python scripts/fetch_kl8.py --incremental` 生成）")
    ordered_map = _parse_file(ord_path)

    periods = np.array(sorted(base), dtype=np.int64)
    n = periods.shape[0]
    draws = np.zeros((n, DRAW_SIZE), dtype=np.int16)
    ordered = np.full((n, DRAW_SIZE), -1, dtype=np.int16)
    known = np.zeros(n, dtype=bool)
    dates: list[str] = []
    ordinals = np.zeros(n, dtype=np.int64)

    for i, p in enumerate(periods):
        d, nums = base[int(p)]
        dates.append(d)
        ordinals[i] = _date.fromisoformat(d).toordinal()
        draws[i] = np.array(sorted(nums), dtype=np.int16)
        o = ordered_map.get(int(p))
        if o is not None:
            cand = np.array(o[1], dtype=np.int16)
            # 出球顺序必须与升序集合一致，否则视为未知，不猜
            if np.array_equal(np.sort(cand), draws[i]):
                ordered[i] = cand
                known[i] = True

    mask = np.zeros((n, NUM_BALLS), dtype=np.float32)
    for i in range(n):
        mask[i, draws[i] - 1] = 1.0

    return History(periods=periods, dates=dates, ordinals=ordinals, draws=draws,
                   ordered=ordered, order_known=known, mask=mask)


def load_history(data_dir: Path | None = None) -> History:
    return load(data_dir)


if __name__ == "__main__":  # 自检
    h = load()
    print(f"期数={h.n}  最新={h.latest_period()}  有序期数={int(h.order_known.sum())}")
    print("末 3 期升序:", h.draws[-1].tolist())
    print("末 3 期顺序:", h.ordered[-1].tolist() if h.order_known[-1] else "(未知)")
