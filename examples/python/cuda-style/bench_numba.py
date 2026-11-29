"""CUDA 風格（numba.cuda 墊片）的 GPU 路徑 與 CPU（numpy）對照。

每個量測點：
- gpu_ms：上傳 + 核心在 WebGPU 執行 + 讀回（墊片的 kernel 路徑）。layer 欄位記錄墊片實際用的層（WebGPU 或 CPU），沒有 GPU 時不會假裝。
- cpu_ms：同一演算法的 numpy 向量化寫法（不含 Python 墊片的逐執行緒模擬，那個慢到無法當基準）。
- err：GPU 結果與 numpy 結果的最大絕對誤差。

用法：python bench_numba.py vadd 65536 1048576 ...   # 每個參數是 n；或 nbody 1024 ；或 reduce ...
輸出每行一個 JSON。
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "python"))
import numpy as np
from numba import cuda, float32
import fa_gpu


@cuda.jit
def vadd(a, b, c):
    i = cuda.grid(1)
    if i < c.size:
        c[i] = a[i] + b[i]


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


@cuda.jit
def nbody_acc(pos, acc, eps):
    i = cuda.grid(1)
    if i >= pos.shape[0]:
        return
    ax = ay = az = 0.0
    for j in range(pos.shape[0]):
        dx = pos[j, 0] - pos[i, 0]
        dy = pos[j, 1] - pos[i, 1]
        dz = pos[j, 2] - pos[i, 2]
        r2 = dx * dx + dy * dy + dz * dz + eps
        inv = 1.0 / (r2 * (r2 ** 0.5))
        ax += dx * inv; ay += dy * inv; az += dz * inv
    acc[i, 0] = ax; acc[i, 1] = ay; acc[i, 2] = az


def timed(f, reps=1):
    f()  # 暖機（含 shader 編譯）
    best = None
    for _ in range(reps):
        t0 = time.perf_counter(); r = f(); ms = (time.perf_counter() - t0) * 1000
        best = ms if best is None or ms < best else best
    return best, r


def layer_now():
    return fa_gpu.STATS.get("layer") or "未知"


def bench_vadd(n):
    a = np.arange(n, dtype=np.float32); b = (2 * np.arange(n)).astype(np.float32)
    def gpu():
        fa_gpu.STATS["layer"] = None
        d_a, d_b = cuda.to_device(a), cuda.to_device(b); d_c = cuda.device_array(n, dtype=np.float32)
        vadd[(n + 255) // 256, 256](d_a, d_b, d_c)
        return d_c.copy_to_host()
    gms, c = timed(gpu)
    cms, ref = timed(lambda: a + b, reps=3)
    return {"bench": "vadd", "n": n, "gpu_ms": gms, "cpu_ms": cms, "err": float(np.abs(c - ref).max()), "layer": layer_now()}


def bench_reduce(n):
    x = (np.arange(n, dtype=np.float32) % 7) * 0.25
    blocks = (n + 255) // 256
    def gpu():
        fa_gpu.STATS["layer"] = None
        d_x = cuda.to_device(x); d_p = cuda.device_array(blocks, dtype=np.float32)
        block_sum[blocks, 256](d_x, d_p)
        return float(d_p.copy_to_host().sum())
    gms, total = timed(gpu)
    cms, ref = timed(lambda: float(x.sum(dtype=np.float64)), reps=3)
    return {"bench": "reduce", "n": n, "gpu_ms": gms, "cpu_ms": cms, "err": abs(total - ref), "layer": layer_now()}


def bench_nbody(n):
    rng = np.random.default_rng(0)
    pos = rng.standard_normal((n, 3)).astype(np.float32)
    def gpu():
        fa_gpu.STATS["layer"] = None
        d_pos = cuda.to_device(pos); d_acc = cuda.device_array((n, 3), dtype=np.float32)
        nbody_acc[(n + 127) // 128, 128](d_pos, d_acc, 1e-3)
        return d_acc.copy_to_host()
    gms, acc = timed(gpu)
    def cpu():
        out = np.empty((n, 3), dtype=np.float64); p = pos.astype(np.float64)
        for s in range(0, n, 512):
            d = p[None, :, :] - p[s:s + 512, None, :]
            r2 = (d ** 2).sum(-1) + 1e-3
            out[s:s + 512] = (d * (1.0 / (r2 * np.sqrt(r2)))[:, :, None]).sum(1)
        return out
    cms, ref = timed(cpu)
    return {"bench": "nbody", "n": n, "gpu_ms": gms, "cpu_ms": cms, "err": float(np.abs(acc - ref).max()), "layer": layer_now()}


def bench_matmul(n):
    import cupy as cp
    a = np.random.default_rng(1).standard_normal((n, n)).astype(np.float32)
    b = np.random.default_rng(2).standard_normal((n, n)).astype(np.float32)
    def gpu():
        fa_gpu.STATS["layer"] = None
        return cp.asnumpy(cp.matmul(cp.asarray(a), cp.asarray(b)))
    gms, c = timed(gpu)
    cms, ref = timed(lambda: a @ b, reps=3)
    return {"bench": "matmul", "n": n, "gpu_ms": gms, "cpu_ms": cms, "err": float(np.abs(c - ref).max()), "layer": layer_now()}


if __name__ == "__main__":
    kind = sys.argv[1]
    fn = {"vadd": bench_vadd, "reduce": bench_reduce, "nbody": bench_nbody, "matmul": bench_matmul}[kind]
    for v in sys.argv[2:]:
        print(json.dumps(fn(int(v))), flush=True)
