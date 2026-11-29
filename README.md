# js-gpgpu

瀏覽器與桌面端的 GPU 通用運算層（骨架，尚未搬入程式）。

**狀態**：只有目錄與授權骨架。程式還在 FloatingAssistant repo（`renderer/src/gpu/`），搬移尚未進行。

## 範圍（規劃）

- 基礎層（core）：WebGPU 裝置、管線、緩衝區池、核函式選擇與競速、KIR。
- 運算層（ops）：矩陣乘、卷積、注意力、正規化、融合運算、CPU 分流。
- 前端：OpenCL（經 KIR）、cudaweb。
- 平台轉接（platform）：瀏覽器與 Node 的 GPU 取得方式集中在這裡。
- 不含訓練程式（訓練屬於 js-offline-training-studio）。

## 支援的後端（規劃，尚未驗證）

| 後端 | 來源 | 驗證狀態 |
|---|---|---|
| WebGPU | core、ops | 未在本 repo 驗證 |
| WebGL2 | core（KIR） | 未在本 repo 驗證 |
| OpenCL | opencl（經 KIR） | 未在本 repo 驗證 |
| cudaweb | cudaweb | 未在本 repo 驗證 |
| CPU | ops（cpu_gemm、cpu_share） | 未在本 repo 驗證 |

各後端的實測狀態以 FloatingAssistant repo 的設計文件為準（`DESIGN.gpgpu.md`、`DESIGN.webgpu-cuda.md`、`DESIGN.pyopencl.md`），本 repo 沒有數字。

## 延伸環境

`extensions/` 放與 gpgpu 相關、但不屬於核心的延伸環境（獨立資料夾，之後有需要再切出）：

- `extensions/qwen3/`：Qwen3 相關（授權待查證，見 THIRD-PARTY-NOTICES.md）。
- `extensions/busybox/`：busybox（wasm 版）相關（GPL-2.0，見 THIRD-PARTY-NOTICES.md）。

## 授權

MIT，見 [LICENSE](LICENSE)。第三方元件見 [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md)。
