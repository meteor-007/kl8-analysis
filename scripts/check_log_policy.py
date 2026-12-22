#!/usr/bin/env python
"""日志策略检查器（AGENTS.md §7）。exit 0 = 合规，exit 1 = 有违规。

规则
----
A. 项目内除 `report\\logs\\` 外，不允许出现**新建**的 `*.log`。
   2026-12-21 17:30 之前的文件视为历史遗留（冻结），只提示不判违规。
B. `report\\` 根目录禁止新建 `.log`（单独报，便于一眼定位）。
C. `report\\logs\\` 必须存在且可写。
D.（警告，不算失败）代码里硬编码 `report\\xxx.log`，应改用 `kl8pred.core.logio`。
E. 旧目录 `reports\\` 已于 2026-12-21 废弃：里面只剩一个被天擎 `ghcore64.sys`
   锁死的 `_batch.log`（动不了，等管理员放行）。禁止再往 `reports\\` 写新文件。

用法
----
    python scripts\\check_log_policy.py            # 检查
    python scripts\\check_log_policy.py --verbose  # 列出所有历史遗留文件
    python scripts\\check_log_policy.py --purge    # 顺带把 logs\\ 清到只剩 20 份
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "report" / "logs"          # 当前规范目录
DEPRECATED_DIR = ROOT / "reports"           # 2026-12-21 起废弃（仅剩被锁死的 _batch.log）
FREEZE = datetime(2026, 12, 21, 17, 30)     # 历史遗留分界点

# .dsh-meow / .dsh 是 DSH 插件（meow-memory）自己的状态目录，不属于本项目产物；
# 跳过它们，避免插件写的 dream-debug.log 把本项目日志门判红。
SKIP_DIRS = {".git", "__pycache__", ".worktrees", ".dsh-meow", ".dsh"}
CODE_GLOBS = ("kl8pred/**/*.py", "scripts/*.py", "*.py")
BAD_PATH_RE = re.compile(r"report[s]?[\\/]+[^\\/\"']+\.log", re.IGNORECASE)


def _clean_pycache() -> list[str]:
    """规则 F：顺手删掉 __pycache__ / .pytest_cache / .mypy_cache（自愈，不判违规）。"""
    junk_dirs = {"__pycache__", ".pytest_cache", ".mypy_cache"}
    removed: list[str] = []
    for dirpath, dirnames, _ in os.walk(ROOT):
        for d in list(dirnames):
            if d not in junk_dirs:
                continue
            p = Path(dirpath) / d
            try:
                shutil.rmtree(p)
                removed.append(str(p.relative_to(ROOT)))
            except OSError:
                pass
            dirnames.remove(d)
    return removed


def _walk_logs() -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            if fn.lower().endswith(".log"):
                out.append(Path(dirpath) / fn)
    return out


def check() -> tuple[list[str], list[str], list[str]]:
    """返回 (problems, warnings, frozen)。"""
    problems: list[str] = []
    warnings: list[str] = []
    frozen: list[str] = []

    # F. 自愈：清掉 __pycache__。kl8pred\__init__.py 里的 sys.dont_write_bytecode
    #    对子模块生效，但 __init__ 自己的 .pyc 在执行前就已判定要写，所以会漏 1 个。
    for d in _clean_pycache():
        warnings.append(f"[F-clean] removed {d}")

    # C. 规范目录存在且可写
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        probe = LOG_DIR / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        problems.append(f"[C] report\\logs not writable: {exc}")

    # A / B / E. .log 位置
    for p in _walk_logs():
        rel = p.relative_to(ROOT)
        if LOG_DIR in p.parents:
            continue
        try:
            mtime = datetime.fromtimestamp(p.stat().st_mtime)
        except OSError:
            problems.append(f"[LOCKED] cannot stat (blocked by security driver?): {rel}")
            continue
        if mtime <= FREEZE:
            frozen.append(f"{rel}  ({mtime:%Y-%m-%d %H:%M})")
            continue
        if DEPRECATED_DIR in p.parents:
            problems.append(
                f"[E] reports\\ is deprecated (locked orphan left there); "
                f"do not write new files there: {rel}  ({mtime:%Y-%m-%d %H:%M})"
            )
            continue
        tag = "[B]" if p.parent == ROOT / "report" else "[A]"
        problems.append(f"{tag} new .log outside report\\logs: {rel}  ({mtime:%Y-%m-%d %H:%M})")

    # D. 代码硬编码（警告）
    for pattern in CODE_GLOBS:
        for py in ROOT.glob(pattern):
            if py.name in {"check_log_policy.py", "logio.py"}:
                continue
            try:
                text = py.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if BAD_PATH_RE.search(line) and "logio" not in line:
                    warnings.append(
                        f"{py.relative_to(ROOT)}:{i} hard-codes a log path "
                        f"(use kl8pred.core.logio.log_path) -> {line.strip()[:90]}"
                    )
    return problems, warnings, frozen


def main() -> int:
    ap = argparse.ArgumentParser(description="Log policy check (AGENTS.md sec.7)")
    ap.add_argument("--purge", action="store_true", help="purge old files in report\\logs")
    ap.add_argument("--verbose", action="store_true", help="list every frozen legacy file")
    args = ap.parse_args()

    problems, warnings, frozen = check()

    if args.purge:
        sys.path.insert(0, str(ROOT))
        from kl8pred.core.logio import purge_old  # noqa: E402

        removed = purge_old()
        print(f"[purge] removed {len(removed)} old log file(s)")

    if frozen:
        print(f"[frozen] {len(frozen)} legacy .log file(s) before {FREEZE:%Y-%m-%d %H:%M} ignored")
        if args.verbose:
            for f in frozen:
                print("    " + f)

    for w in warnings:
        print("[D-warn] " + w)

    if problems:
        print("\nLog policy check: FAIL")
        for p in problems:
            print("  " + p)
        return 1

    print("\nLog policy check: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
