# -*- coding: utf-8 -*-
"""快乐8 预测分析系统（46 种方法统一接口 + 走查回测）。

只读本项目 data/ 下的自有档案，不依赖任何外部/共享文件。
"""

import sys as _sys

# 不生成 __pycache__/*.pyc（见 AGENTS.md §6）。用户级 PYTHONDONTWRITEBYTECODE=1 只对
# 设置之后新开的进程生效，旧 shell 或环境被清洗时会重新写盘；包入口再兜一道，
# 且这行在导入任何子模块之前执行，所以 kl8pred.* 全链路都不落 .pyc。
_sys.dont_write_bytecode = True

__version__ = "1.0.0"
