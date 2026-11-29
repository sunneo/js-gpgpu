# -*- coding: utf-8 -*-
"""
numba 墊片（GPU 相容層）：只提供 numba.cuda 的子集，見 cuda.py。
真的 numba 存在時 fa_gpu 會優先用真的，這個墊片不會遮蔽它。
"""
from . import cuda  # noqa: F401
# 與真的 numba 相同：型別別名可以直接從 numba 匯入（from numba import float32）
from numpy import (float16, float32, float64, int8, int16, int32, int64,  # noqa: F401
                   uint8, uint16, uint32, uint64)

__version__ = "0.0.0+fa-gpu-shim"
