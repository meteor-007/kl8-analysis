"""统一的日志路径规范（见 AGENTS.md §7 日志策略）。

为什么存在
----------
旧目录 `reports\\_batch.log`（`reports\\` 自 2026-12-21 起整体废弃）被终端安全软件
（奇安信天擎 `ghcore64.sys`）单独锁死：能看大小/时间，但读取、改名、删除全部
ACCESS_DENIED —— 连提权管理员、SYSTEM、以及能绕过任何 ACL 的
`SeBackupPrivilege` + backup semantics 都被拒。同目录另外 114 个文件完全正常，
说明是"单文件级"策略命中（不是目录/后缀/命名规则）。
最可能的触发组合是：`.log` 后缀 + 「数据分析」目录 + 原始数据内容。
后果：该文件删不掉，连其父目录 `reports\\` 也无法改名，所以产物目录已整体迁到 `report\\`。

因此本项目规定（硬性）：
1. 所有运行日志只写 `report\\logs\\`，文件名 `YYYYMMDD_<用途>.log`；
2. 日志只写摘要/计数/耗时/异常，**不写原始开奖数据行**；
3. 单文件 ≤ 2 MB，目录最多保留 20 份。

用法
----
    from kl8pred.core.logio import log_path, open_log

    p = log_path("backtest")            # -> <项目>\\report\\logs\\20261221_backtest.log
    with open_log("backtest") as f:     # 自动轮转，超过 2MB 先把旧的存成 .old
        print("steps=200 hits=1000", file=f)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "report" / "logs"

MAX_BYTES = 2 * 1024 * 1024   # 单个日志上限
KEEP = 20                     # 目录内最多保留份数


def log_dir() -> Path:
    """返回（并确保存在）规范日志目录 report\\logs。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return LOG_DIR


def log_path(name: str, suffix: str = ".log") -> Path:
    """生成规范日志路径：report\\logs\\<YYYYMMDD>_<name>.log。

    name 只允许字母/数字/下划线/短横线，防止写出目录外。
    """
    if not name or any(c in name for c in '\\/:*?"<>| ') or ".." in name:
        raise ValueError(f"非法的日志名: {name!r}（只允许字母数字下划线短横线）")
    stamp = time.strftime("%Y%m%d")
    return log_dir() / f"{stamp}_{name}{suffix}"


def rotate_if_needed(path: Path) -> None:
    """超过 MAX_BYTES 就把当前日志改名为 <name>.old（覆盖旧的 .old）。"""
    try:
        if path.is_file() and path.stat().st_size > MAX_BYTES:
            old = path.with_suffix(path.suffix + ".old")
            if old.exists():
                old.unlink()
            path.rename(old)
    except OSError:
        # 轮转失败不影响主流程（例如被安全软件占用）
        pass


def open_log(name: str, mode: str = "a"):
    """打开规范日志，返回文本句柄（UTF-8），自动轮转。"""
    p = log_path(name)
    if mode.startswith("a"):
        rotate_if_needed(p)
    return open(p, mode, encoding="utf-8", errors="replace")


def purge_old(keep: int = KEEP) -> list[Path]:
    """删除 report\\logs 里最新的 keep 份之外的文件，返回被删列表。"""
    d = log_dir()
    files = sorted(
        (f for f in d.glob("*.log*") if f.is_file()),
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    removed: list[Path] = []
    for f in files[keep:]:
        try:
            f.unlink()
            removed.append(f)
        except OSError:
            pass
    return removed
