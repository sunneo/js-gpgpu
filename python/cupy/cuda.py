# -*- coding: utf-8 -*-
"""cupy.cuda 墊片：Device 與 runtime 的最小介面，裝置資訊來自 GPU 相容層的 info()。"""
import fa_gpu


def is_available():
    try:
        info = fa_gpu.info()
    except Exception:
        return False
    return bool(info.get("hasAdapter")) if isinstance(info, dict) else False


def backend_label():
    """依宿主實際回報的後端命名；沒有 GPU 時明確寫 CPU（不假裝是 WebGPU）。"""
    try:
        info = fa_gpu.info()
    except Exception as e:
        return "CPU（沒有 GPU：%s）" % str(e)[:120]
    if isinstance(info, dict) and info.get("deviceReady"):
        return "WebGPU" + ((" " + str(info.get("adapter"))) if info.get("adapter") else "")
    reason = (info or {}).get("probeReason") if isinstance(info, dict) else ""
    return "CPU（沒有 GPU：%s）" % (reason or "宿主沒有回報原因")[:120]


class Device(object):
    def __init__(self, device_id=0):
        self.id = int(device_id)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def use(self):
        return self

    def synchronize(self):
        fa_gpu.synchronize_all()

    @property
    def compute_capability(self):
        return backend_label()


# stream／event：與 CUDA 相同的介面，實作在 fa_gpu（見 fa_gpu.Stream、fa_gpu.Event）
Stream = fa_gpu.Stream
Event = fa_gpu.Event


class _Runtime(object):
    def getDeviceCount(self):
        return 1 if is_available() else 0


runtime = _Runtime()
