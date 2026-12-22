# -*- coding: utf-8 -*-
"""方法装载：import 所有 methods 子模块，让 @register 生效。

单个模块 import 失败不会拖垮整体（例如某台机器没装 torch），
失败信息记入 LOAD_ERRORS，报告里会明确写出来。
"""
from __future__ import annotations

import importlib
import sys

MODULES = [
    "kl8pred.methods.statistical",
    "kl8pred.methods.hotcold_full",
    "kl8pred.methods.markov",
    "kl8pred.methods.markov_full",
    "kl8pred.methods.metaheuristic",
    "kl8pred.methods.ml",
    "kl8pred.methods.deep",
    # 审计完整版（2026-12-21，逐法审计阶段产出；见 report\审计_*.md）
    "kl8pred.methods.audit_omission_full",
    "kl8pred.methods.audit_theory_full",
    "kl8pred.methods.audit_meta_full",
    "kl8pred.methods.audit_structure_full",
    # 修复复测版（2026-12-21 16:09–16:16；见 report\修复复测_ML.md / 修复复测_深度.md）
    "kl8pred.methods.ml_next",
    "kl8pred.methods.deep_next",
]

LOAD_ERRORS: dict[str, str] = {}


def load_all(force: bool = False) -> dict[str, str]:
    if LOAD_ERRORS and not force:
        return LOAD_ERRORS
    LOAD_ERRORS.clear()
    for mod in MODULES:
        try:
            importlib.import_module(mod)
        except Exception as exc:  # noqa: BLE001
            LOAD_ERRORS[mod] = f"{type(exc).__name__}: {exc}"
            print(f"[methods] 跳过 {mod}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return LOAD_ERRORS
