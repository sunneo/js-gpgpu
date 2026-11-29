# js-gpgpu

瀏覽器與桌面端的 GPU 通用運算層。

**狀態**：程式已搬入本 repo（core、ops、opencl、cudaweb、platform）。`examples/browser/` 的範例已在 Electron 真瀏覽器實跑（見「怎麼用」）。

## 範圍

- 基礎層（core）：WebGPU 裝置、管線、緩衝區池、核函式選擇與競速、KIR。
- 運算層（ops）：矩陣乘、卷積、注意力、正規化、融合運算、CPU 分流。
- 前端：OpenCL（經 KIR）、cudaweb。
- 平台轉接（platform）：瀏覽器與 Node 的 GPU 取得方式集中在這裡。
- 不含訓練程式（訓練屬於 js-offline-training-studio）。

## 支援的後端

| 後端 | 來源 | 驗證狀態 |
|---|---|---|
| WebGPU | core、ops | 已在 Electron 實跑（經 cudaweb 與 OpenCL 範例） |
| WebGL2 | core（KIR） | 未驗證 |
| OpenCL | opencl（經 KIR） | 已在 Electron 實跑（WebGPU 路徑） |
| cudaweb | cudaweb | 已在 Electron 實跑（矩陣乘，層級 T1） |
| CPU | ops（cpu_gemm、cpu_share） | 未在本 repo 驗證 |

各後端更完整的設計與歷次實測，以 FloatingAssistant repo 的設計文件為準（`DESIGN.gpgpu.md`、`DESIGN.webgpu-cuda.md`、`DESIGN.pyopencl.md`）。

## 怎麼用

範例都在 `examples/browser/`，每個都是單一 HTML，複製即用：

| 檔案 | 內容 | 開法 |
|---|---|---|
| `opencl-min.html` | 最小版：OpenCL C 向量加法（約 30 行） | 直接以瀏覽器開（file://） |
| `opencl-vadd-matmul.html` | OpenCL：向量加法（N=1000）與 16×16×16 矩陣乘，印出數值並比對參考值 | 直接開（file://） |
| `cudaweb-min.html` | 最小版：cudaweb 矩陣乘（2×3×2） | 需本機伺服器（見下） |
| `cudaweb-matmul.html` | cudaweb：16×16×16 矩陣乘，印出數值並比對參考值 | 需本機伺服器（見下） |

cudaweb 範例用 `fetch` 讀取模組，`file://` 不行，要在本 repo 根目錄啟動伺服器：

```powershell
python -m http.server 8080
```

再開 `http://localhost:8080/examples/browser/cudaweb-matmul.html`。OpenCL 範例不需要伺服器。

**實測**（2026-11-29，Electron 44，本機 GPU NVIDIA GeForce GT 720，WebGPU 可用）：
- `opencl-vadd-matmul.html`：後端 webgpu，向量加法不符 0 筆，矩陣乘不符 0 筆，結果「通過」。
- `opencl-min.html`：後端 webgpu，輸出 `0, 11, 22, 33, 44, 55, 66, 77`。
- `cudaweb-matmul.html`：WebGPU 可用，層級 T1，矩陣乘不符 0 筆，結果「通過」。
- `cudaweb-min.html`：輸出 `58, 64, 139, 154`，層級 T1。
- 未驗證：GT 720 以外的 GPU；OpenCL 範例的 JS 參考驅動退路（這次 WebGPU 可用，沒有觸發）。
- cudaweb 的 runtime 目前只公開矩陣乘（`rt.matmul`），沒有向量加法，所以 cudaweb 範例只有矩陣乘。

## CUDA 風格（numba／cupy）怎麼用

Python 前端在 `python/`（`fa_gpu.py` 相容層、`numba/`、`cupy/`、`pycuda/`、`torch/` 墊片、`pyopencl_backend/`、`cudaweb.py`）。搬移盤點與留在 FloatingAssistant 的檔案見 [docs/INVENTORY.python-gpgpu.md](docs/INVENTORY.python-gpgpu.md)。

範例在 `examples/python/cuda-style/`，每個都能直接執行（會自動把 `python/` 放進路徑）：

| 檔案 | 內容 |
|---|---|
| `vadd_numba.py` | numba.cuda 向量加法（65536 個元素），與 numpy 比對 |
| `reduce_numba.py` | 區塊歸約（共享記憶體＋`syncthreads`），總和與參考值比對 |
| `nbody_numba.py` | n-body 速度更新（256 粒子，3 步），每步 ms，與 CPU 參考比對 |
| `matmul_cupy.py` | cupy 風格矩陣乘（16 與 128），與 numpy 比對 |

```powershell
python examples/python/cuda-style/vadd_numba.py
```

**實測**（2026-11-29，本機 CPython 3.10，沒有可用的 GPU 與真的 numba／cupy；`FA_GPU_FORCE_SHIM=1` 強制墊片）：
- `vadd_numba.py`：全部正確（c[-1] = 196605）。墊片回報「沒有 GPU 可用」，改在 CPU 執行，**沒有用到 GPU**。
- `reduce_numba.py`：總和 32768.0 與參考相同。同樣是 CPU 執行。
- `nbody_numba.py`：每步約 160–187 ms（CPU 執行），與 CPU 參考的最大誤差 2.2e-16。
- `matmul_cupy.py`：16 與 128 的誤差為 0。同樣是 CPU 執行。
- 未驗證：GPU 執行（需要宿主提供 GPU 呼叫）、Pyodide／網頁版執行（本機沒有 Pyodide，且網頁版的 `_fa_gpu` 宿主目前在 FloatingAssistant 端）。

## 注入範例（node）

尚未提供。

## 授權

MIT，見 [LICENSE](LICENSE)。第三方元件見 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
