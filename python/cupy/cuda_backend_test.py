# -*- coding: utf-8 -*-
"""cupy.cuda 的後端名稱必須依宿主實際回報，不能寫死。

執行：python python/cupy/cuda_backend_test.py   （結束碼 0 即通過）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fa_gpu  # noqa: E402
from cupy import cuda  # noqa: E402

failed = []


def check(name, cond, extra=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else " " + extra))
    if not cond:
        failed.append(name)


# 1) 沒有宿主（CPython 直接跑）：info() 丟例外 → 必須標示 CPU
lbl = cuda.backend_label()
check("沒有宿主時標示 CPU", lbl.startswith("CPU"), lbl)
check("沒有宿主時不寫 webgpu", "webgpu" not in lbl.lower(), lbl)

# 2) 宿主回報 deviceReady=True → WebGPU 與轉接器名稱
fa_gpu.info = lambda: {"hasWebGPU": True, "hasAdapter": True, "deviceReady": True, "adapter": "TEST-ADAPTER", "probeReason": ""}
check("WebGPU 就寫 WebGPU", cuda.backend_label() == "WebGPU TEST-ADAPTER", cuda.backend_label())
check("Device.compute_capability 跟著變", cuda.Device(0).compute_capability == "WebGPU TEST-ADAPTER", cuda.Device(0).compute_capability)

# 3) deviceReady=False → CPU 並附宿主給的原因
fa_gpu.info = lambda: {"hasWebGPU": False, "hasAdapter": False, "deviceReady": False, "probeReason": "沒有轉接器"}
lbl3 = cuda.backend_label()
check("無 GPU 時標示 CPU 並附原因", lbl3.startswith("CPU") and "沒有轉接器" in lbl3, lbl3)

if failed:
    print("未通過：", failed)
    sys.exit(1)
print("全部通過")
