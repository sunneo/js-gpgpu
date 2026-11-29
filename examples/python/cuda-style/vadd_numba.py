"""CUDA 風格（numba.cuda）向量加法：c = a + b，印出前幾個值與是否全部正確。

複製即用。執行前先把 js-gpgpu 的 python/ 放進路徑（下一行做這件事）。
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "python"))
import numpy as np
from numba import cuda


@cuda.jit
def vadd(a, b, c):
    i = cuda.grid(1)
    if i < c.size:
        c[i] = a[i] + b[i]


n = 1 << 16
a = np.arange(n, dtype=np.float32)
b = (2 * np.arange(n)).astype(np.float32)
d_a, d_b = cuda.to_device(a), cuda.to_device(b)
d_c = cuda.device_array(n, dtype=np.float32)
threads = 256
blocks = (n + threads - 1) // threads
vadd[blocks, threads](d_a, d_b, d_c)
c = d_c.copy_to_host()
ok = np.allclose(c, a + b)
print("c[:5] =", c[:5].tolist(), " c[-1] =", float(c[-1]))
print("全部正確" if ok else "不符！")
