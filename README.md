# js-gpgpu

**我拿到這個，我可以得到 GPU 加速，我知道我怎麼寫 CUDA 就可以在這套上面取到好處。**

下面的「你會寫 CUDA，就這樣寫」列出現在能用的寫法、每種寫法怎麼跑、以及實測結果；沒有實測或不支援的，明確寫在表格裡。

## 驗證你的環境

1. 取得程式：`git clone https://github.com/sunneo/js-gpgpu.git`，然後進入資料夾。
2. 在資料夾裡起一個靜態伺服器（任何靜態伺服器都可以；這裡用 Python 內建的）：
   ```powershell
   python -m http.server 8081
   ```
3. 用支援 WebGPU 的瀏覽器（Chrome、Edge）開啟：`http://127.0.0.1:8081/examples/verify/verify.html`
4. 等它跑完（Python 部分首次要從 CDN 載入 Pyodide 與 numpy，約 4 秒，之後量測會花數分鐘）。最下方的文字框是可複製的結果摘要。

預期輸出的形狀（數字會依機器不同）：

```
✔ 通過 JS 向量加法 N=2^20 | CPU 5.10 ms | GPU 12.70 ms | 倍數 CPU÷GPU 0.40 | 誤差 0.00e+0（容許 0）| 實際層：WebGPU（…）
…
✔ 通過 Python 範例 vadd_numba.py（…）
    全部正確
…
通過 11 / 11 項量測；範例 4 / 4；整體：全部通過
```

怎麼讀這個結果：

- **「通過」只代表正確性**：誤差在容許值內，而且實際執行層是 WebGPU 或 cudaweb。它不代表 GPU 比 CPU 快。速度看「倍數」欄。
- **沒有 GPU 時**，頁面會印出「沒有 GPU（…）」，「GPU」欄實際是 JS 參考驅動，不是 GPU；WebGPU 相關的項目會標成失敗，這是預期的。
- 在我們自己的紀錄裡，矩陣乘與 n-body 的 GPU 比 CPU 快，向量加法與歸約在掃描範圍（2^16 到 2^24）內沒有比 CPU 快。完整數字與紀錄見 `docs/VERIFY.acceptance-2026-11-29.md`。

## 你會寫 CUDA，就這樣寫

### 第一個範例（瀏覽器，看到加速倍數）

檔案：`examples/browser/gpu-vs-cpu-bench.html`。它用 OpenCL C 核心跑向量加法、歸約、矩陣乘、n-body，以及 cudaweb 矩陣乘，每項同時跑 GPU 與 CPU，印出耗時、倍數與誤差。

```powershell
git clone https://github.com/sunneo/js-gpgpu.git
cd js-gpgpu
python -m http.server 8080
```

然後用支援 WebGPU 的瀏覽器開 `http://localhost:8080/examples/browser/gpu-vs-cpu-bench.html`。（目前只在 Electron 44 實跑過；Chrome、Edge 未實測。）

實測數字與機器見 [docs/BENCH.gpu-vs-cpu.2026-11-29.md](docs/BENCH.gpu-vs-cpu.2026-11-29.md)。

### 寫法對照

| 你寫的 | 怎麼跑 | 狀態（有證據才標「能跑」） | 證據 |
|---|---|---|---|
| numba `@cuda.jit` 核心，`cuda.grid(1)`、`to_device`、`device_array`、`kernel[blocks, threads](...)`、`copy_to_host` | `python/numba/`（墊片；真 numba 存在時會優先用真的） | **能跑，但這台機器上是 CPU 執行**（墊片回報沒有 GPU 可用） | `examples/python/cuda-style/vadd_numba.py`：全部正確 |
| `threadIdx`、`blockIdx`、`blockDim` | 同上 | 能跑（CPU 執行） | `reduce_numba.py` 使用 `threadIdx.x`、`blockIdx.x` |
| 共用記憶體 `cuda.shared.array` | 同上 | 能跑（CPU 執行） | `reduce_numba.py`：總和 32768.0 與參考相同 |
| 同步 `cuda.syncthreads()` | 同上 | 能跑（CPU 執行） | `reduce_numba.py` |
| n-body（每粒子對所有粒子） | 同上 | 能跑（CPU 執行） | `nbody_numba.py`：誤差 2.2e-16，每步約 160–187 ms |
| 原子操作 `cuda.atomic.add` | 同上 | **未實測** | 墊片有 `_Atomic`，沒有跑過 |
| cupy 風格陣列運算（`cupy.asarray`、`@`、`cupy.asnumpy`） | `python/cupy/`（墊片，底層 numpy） | 能跑（CPU 執行） | `matmul_cupy.py`：誤差 0 |
| OpenCL C 核心（`__kernel`、`get_global_id`，經 `cl_*` 載入器） | `opencl/`（KIR → WebGPU） | **能跑，在 GPU 上**（有實測） | `examples/browser/gpu-vs-cpu-bench.html` |
| 直接 JS 呼叫 cudaweb（`rt.matmul`） | `cudaweb/`（WebGPU） | **能跑，在 GPU 上**（有實測，層級 T1） | `examples/browser/cudaweb-matmul.html` 與 bench 頁 |
| CUDA C 原始碼（`.cu`、`nvcc` 語法） | — | **目前沒有**（未來擴充，見下） | — |
| Pyodide／網頁版的 numba、cupy | `python/fa_gpu.py` 的 Pyodide 分支需要 `_fa_gpu` 宿主 | **未驗證**：本機沒有 Pyodide，`_fa_gpu` 宿主目前在 FloatingAssistant 端 | — |

明確不支援、或已知會失敗的，目前沒有列出逐條的錯誤訊息清單（未實測）；遇到墊片不認得的語法，請以本表為準，把它當作「未驗證」。

### 沒有 GPU 時的行為

- **Python（numba／cupy 墊片）**：墊片會輸出一行說明「這台機器沒有 GPU 可用，此核心在 CPU 執行，沒有用到 GPU」，然後在 CPU 執行。這行說明是實際看過的輸出（CPython 3.10，本機）。
- **瀏覽器（OpenCL、cudaweb）**：`gpu-vs-cpu-bench.html` 會在開頭印出後端名稱；沒有 WebGPU 時印出「沒有 GPU，退回 JS 參考驅動，以下 GPU 欄其實不是 GPU」並說明原因。**這個分支沒有在本機實跑過**（本機有 WebGPU）。

## 實測（GPU 與 CPU）

機器：GPU NVIDIA GeForce GT 720，WebGPU 可用，Electron 44。完整表格與原始輸出在 [docs/BENCH.gpu-vs-cpu.2026-11-29.md](docs/BENCH.gpu-vs-cpu.2026-11-29.md)。

| 項目 | CPU（ms） | GPU（ms） | 倍數 | 最大絕對誤差 |
|---|---|---|---|---|
| 向量加法 N=2^20 | 3.40 | 13.80 | 0.25（GPU 較慢） | 0 |
| 歸約（分段加總）N=2^20 | 1.70 | 8.70 | 0.20（GPU 較慢） | 0 |
| 矩陣乘 512×512×512 | 558.20 | 221.20 | 2.52 | 0 |
| n-body 加速度 N=1024 | 14.20 | 4.90 | 2.90 | 6.7e-4 |
| n-body 加速度 N=3072 | 129.30 | 5.00 | 25.86 | 3.3e-3 |
| n-body 加速度 N=4096 | 230.40 | 5.90 | 39.05 | 5.3e-3 |
| cudaweb 矩陣乘 256×256×256 | 57.30 | 30.70 | 1.87 | 0 |

**誠實的結論**：加速要工作量夠大。n-body 與矩陣乘在這台機器上有明顯加速；小向量的加法與歸約比 CPU 慢。這個數字只來自一次計時，不是效能保證。

## 擴散轉換器的反向與時間步嵌入（1.3.0 驗證紀錄）

- `ops/nn_bwd_gpu.js`：反向核心（線性、SiLU、GELU tanh、無仿射 LayerNorm、調變、非因果多頭注意力）與正弦時間步嵌入的 WGSL 版本。
- 驗證：`node ops/nn_bwd_gpu_test.js`（靜態綁定檢查＋CPU 退路對 PyTorch）；Chrome 實機 `examples/nn_bwd_gpu/index.html`，七個 op 全部在 WGSL（layer＝T1）執行、對 PyTorch 逐元素通過（最大絕對誤差 1.8e-6 以內，時間步嵌入 6.1e-5）。
- 未量：效能（沒有計時數字）；整步訓練的 GPU 版尚未做。

## 範圍與目前能力

- 基礎層（core）：WebGPU 裝置、管線、緩衝區池、核函式選擇與競速、KIR。
- 運算層（ops）：矩陣乘、卷積、注意力、正規化、融合運算、CPU 分流。
- 前端：OpenCL（經 KIR）、cudaweb、Python 墊片（numba、cupy、pycuda、torch）。
- 平台轉接（platform）：瀏覽器與 Node 的 GPU 取得方式集中在這裡。
- 不含訓練程式（訓練屬於 js-offline-training-studio）。

## 未來擴充（目前沒有，不承諾時程）

- CUDA C 原始碼寫法的前端（`.cu`）。目前沒有，使用者要的是「現有能力為準」，所以不列入現在的承諾。

## 其他範例（較舊）

- `examples/browser/opencl-min.html`：最小版 OpenCL 向量加法（約 30 行），直接以瀏覽器開。
- `examples/browser/opencl-vadd-matmul.html`：OpenCL 向量加法與 16×16×16 矩陣乘，比對參考值。
- `examples/browser/cudaweb-matmul.html`、`cudaweb-min.html`：cudaweb 矩陣乘，需要本機伺服器。
- `examples/python/cuda-style/`：numba 與 cupy 風格範例（在本機為 CPU 執行，見上）。

各後端更完整的設計與歷次實測，以 FloatingAssistant repo 的設計文件為準（`DESIGN.gpgpu.md`、`DESIGN.webgpu-cuda.md`、`DESIGN.pyopencl.md`，本 repo 的 `docs/` 有複本）。搬移盤點見 [docs/INVENTORY.python-gpgpu.md](docs/INVENTORY.python-gpgpu.md)。

## 授權

MIT，見 [LICENSE](LICENSE)。第三方元件見 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
