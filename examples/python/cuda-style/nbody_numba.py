"""CUDA 風格（numba.cuda）n-body：每個粒子累加其他粒子的重力，再積分一步；印出每步耗時（ms）與 CPU 參考比對。

複製即用。N 預設 256，可改成 1024（建議先小再大）。
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "python"))
import numpy as np
from numba import cuda

N, STEPS, DT, EPS = 256, 3, 0.01, 1e-3


@cuda.jit
def step(pos, vel, dt, eps):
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
    vel[i, 0] += ax * dt; vel[i, 1] += ay * dt; vel[i, 2] += az * dt


def cpu_step(pos, vel, dt, eps):
    d = pos[None, :, :] - pos[:, None, :]
    r2 = (d ** 2).sum(-1) + eps
    inv = 1.0 / (r2 * np.sqrt(r2))
    vel += (d * inv[:, :, None]).sum(1) * dt


rng = np.random.default_rng(0)
pos = rng.standard_normal((N, 3)).astype(np.float64)
vel = np.zeros((N, 3), dtype=np.float64)
ref_pos, ref_vel = pos.copy(), vel.copy()
threads = 128
blocks = (N + threads - 1) // threads
d_pos, d_vel = cuda.to_device(pos), cuda.to_device(vel)
for s in range(STEPS):
    t0 = time.perf_counter()
    step[blocks, threads](d_pos, d_vel, DT, EPS)
    cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    cpu_step(ref_pos, ref_vel, DT, EPS)
    print("step %d: %.2f ms" % (s, ms))
vel_gpu = d_vel.copy_to_host()
print("與 CPU 參考的最大誤差 =", float(np.abs(vel_gpu - ref_vel).max()))
