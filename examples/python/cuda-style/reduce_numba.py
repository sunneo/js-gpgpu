"""CUDA 風格（numba.cuda）歸約：每個區塊用共享記憶體加總一段，再把區塊和加總成總和。

複製即用。示範 cuda.shared.array、cuda.syncthreads 與 cuda.grid。
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "python"))
import numpy as np
from numba import cuda, float32


@cuda.jit
def block_sum(x, partial):
    tile = cuda.shared.array(256, float32)
    t = cuda.threadIdx.x
    i = cuda.grid(1)
    tile[t] = x[i] if i < x.size else 0.0
    cuda.syncthreads()
    s = 128
    while s > 0:
        if t < s:
            tile[t] += tile[t + s]
        cuda.syncthreads()
        s //= 2
    if t == 0:
        partial[cuda.blockIdx.x] = tile[0]


n = 1 << 16
x = np.ones(n, dtype=np.float32) * 0.5
threads = 256
blocks = (n + threads - 1) // threads
d_x = cuda.to_device(x)
d_partial = cuda.device_array(blocks, dtype=np.float32)
block_sum[blocks, threads](d_x, d_partial)
total = float(d_partial.copy_to_host().sum())
print("總和 =", total, " 應為 =", float(x.sum()))
print("全部正確" if abs(total - float(x.sum())) < 1e-2 else "不符！")
