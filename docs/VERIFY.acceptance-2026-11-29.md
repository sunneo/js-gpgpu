# 驗收紀錄：驗證頁（2026-11-29）

## 這次驗的是什麼

- 程式版本：`c4bb7c7`（乾淨 clone，`git clone` 後直接跑，沒有本機修改）。
- 環境：真 Electron 44（Chromium，WebGPU 可用），由 `examples/verify/verify.html` 經本機 HTTP 伺服器載入。
- 完整輸出（不過濾）：`docs/VERIFY.run-2026-11-29.txt`。
- 通過條件：誤差在容許值內，而且實際執行層是 WebGPU（或 cudaweb）。**通過不代表比 CPU 快**，速度請看下表的倍數。
- GPU 名稱：WebGPU 在這台 Electron 沒有回報轉接器名稱（`adapter` 欄位空白），所以本次紀錄沒有 GPU 型號。

## 結果

| 項目 | 通過 | CPU（ms） | GPU（ms） | 倍數 CPU÷GPU | 誤差 | 實際層 |
|---|---|---|---|---|---|---|
| JS 向量加法 N=2^20 | ✔ | 5.10 | 12.70 | 0.40 | 0 | WebGPU（OpenCL C 經 KIR） |
| JS 歸約 N=2^20 | ✔ | 1.60 | 3.90 | 0.41 | 0 | WebGPU |
| JS 矩陣乘 512³ | ✔ | 577.50 | 219.50 | 2.63 | 0 | WebGPU |
| JS n-body N=1024 | ✔ | 14.30 | 3.90 | 3.67 | 1.6e-6 | WebGPU |
| JS n-body N=4096 | ✔ | 230.70 | 6.00 | 38.45 | 3.0e-6 | WebGPU |
| JS cudaweb 矩陣乘 256 | ✔ | 56.90 | 31.60 | 1.80 | 0 | cudaweb（T1） |
| Python numba vadd N=2^20 | ✔ | 1.30 | 1159.80 | 0.00 | 0 | WebGPU（numba 核心編譯成 WGSL） |
| Python numba reduce N=2^20 | ✔ | 1.90 | 108.80 | 0.02 | 0 | WebGPU |
| Python numba n-body N=1024 | ✔ | 148.00 | 9.80 | 15.10 | 3.5e-4 | WebGPU |
| Python cupy matmul N=128 | ✔ | 2.40 | 96.20 | 0.02 | 0 | cudaweb |
| Python cupy matmul N=256 | ✔ | 22.40 | 344.50 | 0.07 | 0 | cudaweb |

Python 範例（`examples/python/cuda-style/`）四個都通過：`vadd_numba.py`、`reduce_numba.py`、`nbody_numba.py`、`matmul_cupy.py`，輸出都有「全部正確」、「最大誤差」或「（正確）」，沒有 Traceback。

## 交叉點掃描（JS，2^16 到 2^24）

倍數大於 1 表示 GPU 較快。

| N | 向量加法 倍數 | 歸約 倍數 |
|---|---|---|
| 2^16 | 0.07 | 0.02 |
| 2^20 | 0.44 | 0.16 |
| 2^22 | 0.45 | 0.09 |
| 2^23 | 0.48 | 0.76 |
| 2^24 | 0.47 | 0.93 |

**在這台機器上，掃描範圍內向量加法與歸約的 GPU 都沒有比 CPU 快**，所以門檻不存在（掃描程式輸出「本機在掃描範圍內 GPU 都不較快」）。歸約在 2^23 之後接近持平，但沒有超過。

這些 GPU 時間包含每次呼叫的緩衝區上傳、讀回與管線建立，對記憶體搬運為主的小核心，這個開銷就超過 CPU 的時間。要找真正的門檻，需要把上傳與管線建立排除在計時之外，或在另一台 GPU 上測。

## 修正的根因（這次驗收前發現）

- reduce 的核心用到共享記憶體與屏障，WGSL 不支援，退回逐執行緒模擬；模擬開執行緒，Pyodide 沒有執行緒，於是 `can't start new thread`。現在共享記憶體與屏障已能轉成 WGSL，所以這條路徑不再經過模擬。
- cupy 範例與量測原本用 `@`，那在墊片裡是 numpy 的 CPU 乘法；改用 `cp.matmul`。
- 2^24 的 1 維派發超過 65535 群組上限，結果是錯的（誤差 5e7）；現在改成二維派發。這次實跑 2^24 的 vadd 是在 JS 路徑（KIR 已用二維派發），Python 的 vadd 量測只到 2^20，所以 Python 的二維派發還沒有在真 GPU 上跑過。

## 還沒驗證的

- Python 的 vadd 與 reduce 在 2^22 以上沒有量測（Python 路徑的上傳比 JS 慢，2^24 的 Python 量測會非常久）。
- 沒有其他 GPU 型號的數字。
- 沒有在 FA 桌面版上重跑；這份紀錄只代表獨立 js-gpgpu 套件的路徑。
