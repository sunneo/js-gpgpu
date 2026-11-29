# js-gpgpu 的 Python（CUDA 風格前端）盤點

來源：FloatingAssistant `desktop-app/renderer/src/pybridge/`、`renderer/src/examples/python/`、設計文件。
盤點日期：2026-11-29。判定依據：檔案的職責（GPU 運算前端或其相容層）與實際 import 關係。

## 一、搬入 js-gpgpu（python/）

| 來源（FA） | 目的地（js-gpgpu） | 說明 |
|---|---|---|
| `pybridge/fa_gpu.py` | `python/fa_gpu.py` | GPU 相容層核心（numba／cupy／torch／pycuda 墊片的共用核心）。**依賴 FA 的 `fa_bridge`（桌面 RPC）**：目前在四處 `import fa_bridge`（包在例外處理內）。搬移時改為注入點（`set_bridge(...)`），FA 端在啟動時注入，行為不變。 |
| `pybridge/cudaweb.py` | `python/cudaweb.py` | Pyodide 內的 cudaweb 最小核心（WebGPU）。 |
| `pybridge/cupy/` | `python/cupy/` | cupy 墊片（`__init__.py`、`cuda.py`）。 |
| `pybridge/numba/` | `python/numba/` | numba.cuda 墊片與轉譯：`cuda.py`、`wgsl.py`（→ WGSL）、`openclc.py`（→ OpenCL C）、`openclc_test.py`、`__init__.py`。 |
| `pybridge/pycuda/` | `python/pycuda/` | pycuda 墊片（`driver.py`、`compiler.py`、`autoinit.py`、`__init__.py`）。 |
| `pybridge/torch/` | `python/torch/` | torch 風格 API 墊片（`__init__.py`、`cuda.py`、`optim.py`、`nn/`）。 |
| `pybridge/pyopencl_backend/` | `python/pyopencl_backend/` | pyopencl 後端（`_cl.py` 約 2465 行、`gen_cl_enums.py`、`verify_enums.py`、測試 `_cl_test.py`、`_cl_cache_test.py`、`_cl_image_test.py`、`_real_layer_test.py`、`test_support/`、`fixtures/`）。 |
| `pybridge/fa_pyopencl.py` | `python/fa_pyopencl.py` | 標準 pyopencl 的安裝期鉤子（GL 共享上下文的網頁替代）。依賴 `fa_opengl_platform`，見「需決定」第 3 項。 |
| `renderer/src/examples/python/gpgpu/` | `examples/python/gpgpu/` | `fluid3d.py`、`nbody3d.py`、`nbody3d_cl.py`、`swap_stream.py`。 |
| `renderer/src/examples/python/opencl/` | `examples/python/opencl/` | 14 個 OpenCL 範例（`array_ops`、`matmul_tiled`、`nbody_float4`、`local_memory_reduction`、`spirv_vector_add` 等）。`gl_interop.py`、`gl_texture_interop.py` 依賴 GL，見「需決定」第 4 項。 |
| `DESIGN.pyopencl.md`、`DESIGN.webgpu-cuda.md`、`DESIGN.gpgpu.md` | `docs/`（複製，FA 原檔保留） | GPU 運算的設計文件。 |

## 二、需決定（預設值已寫明，以預設執行，之後可改）

1. **`fa_bridge.py`（FA 桌面 RPC）**：預設**留 FA**。`fa_gpu` 只透過注入使用它。
2. **`pyexamples` 的來源**：不是獨立來源。`scripts/embed-code-ui.js` 把 `renderer/src/examples/python/` 整個嵌成 `FA_PY_EXAMPLES`（`web-lazy/chunks/pyexamples.js` 是其產物）。預設：搬 `gpgpu/`、`opencl/` 兩個子資料夾，`game/`、`gui/`、`llc/` 與 `_harness.py`、`README.md` 留 FA。
3. **`fa_opengl_platform.py`（GL 共享上下文）**：預設**留 FA**（與 SDL／GL 視窗有關，不屬於運算層）。`fa_pyopencl.py` 搬入時，對它的 import 改為注入點；沒有注入時，GL 相關功能不可用（非 GL 的 pyopencl 功能不受影響）。
4. **`gl_interop.py`、`gl_texture_interop.py`**：預設**留 FA**（需要 GL 視窗）。
5. **`renderer/src/examples/llc/gpgpu/*.ll`、`_gen/*.py`**（LLVM IR 的 n-body）：預設**留 FA**（依賴 FA 的 llc 工具鏈，不屬於 js-gpgpu 的 Python 前端）。
6. **`renderer/src/uml/nbody3d_cl.test.js`**：預設**留 FA**（測的是 FA 的 uml 產生器）。
7. **`scripts/bench/calibration/nbody_*`、`docs/BENCH.calibration-nbody*.json`**：預設**留 FA**（校正數據屬於 FA 的效能紀錄）。
8. **`scripts/eval/*nbody*.eval.js`、`fluid3d_cl_timing.eval.js`、`gl3d_real.eval.js`**：預設**留 FA**（FA 的真 Electron 評估）。

## 三、留 FA（非 gpgpu，不搬）

`fa_audio.py`、`fa_fs.py`、`fa_http.py`、`fa_llm.py`、`fa_net.py`、`fa_sqlite.py`、`fa_swap.py`（與 `swap_stream.py` 不同）、`fa_swap_test.py`、`fa_ws.py`、`fa_pygame.py`、`fa_pygame_test.py`、`fa_present.py`、`fa_sim.py`（助理模擬）、`fa_run.py`（啟動器）、`fa_bridge.py`、`fa_opengl_platform.py`、`fa_opengl_test.py`、`gl3d.py`、`gui.py`、`guitpl.py`、`guitpl_studio.py`、`guitpl_yaml.py`、`anthropic/`、`openai/`、`playwright/`、`__pycache__/`。

`examples/python/game/`、`gui/`、`llc/`、`_harness.py`、`README.md`：留 FA（見第二節第 2 項）。

## 四、實際 import 關係（搬移的依據）

- `cupy/__init__.py`、`cupy/cuda.py`、`numba/cuda.py`、`pycuda/driver.py`、`torch/__init__.py`、`torch/cuda.py` 都 `import fa_gpu`：搬入後一起移，相對 import 不變（同一個 `python/` 根目錄）。
- `fa_gpu.py` 的 `import fa_bridge`：改為注入（見第一節）。
- `fa_bridge.py:197` 的 `import fa_pyopencl`：FA 留在 FA，改由 FA 的 `fa_bridge` 從子模組路徑載入（見 FA 端 embed 的改動）。
- `fa_run.py` 的 `import fa_gpu`：FA 留在 FA，改由 FA 的 `fa_run` 把子模組的 `python/` 加入 `sys.path` 後載入。
