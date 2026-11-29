"""cupy 風格矩陣乘：C = A @ B（16×16×16 與 128×128×128），與 numpy 參考比對。

複製即用。示範 cupy.asarray、cupy.cuda 裝置資訊與 cupy.asnumpy。
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "python"))
import numpy as np
import cupy as cp

for n in (16, 128):
    a = np.random.default_rng(1).standard_normal((n, n)).astype(np.float32)
    b = np.random.default_rng(2).standard_normal((n, n)).astype(np.float32)
    # 用 cp.matmul（會走 GPU 橋接）；`@` 在這個墊片裡是 numpy 的 CPU 乘法，不是 GPU
    c = cp.asnumpy(cp.matmul(cp.asarray(a), cp.asarray(b)))
    err = float(np.abs(c - a @ b).max())
    print("%dx%d 最大誤差 = %.2e %s" % (n, n, err, "（正確）" if err < 1e-2 else "（不符）"))
