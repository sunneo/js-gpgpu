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

## 注入範例（node／python）

尚未提供。`examples/python/` 目前只有佔位檔。

## 授權

MIT，見 [LICENSE](LICENSE)。第三方元件見 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
