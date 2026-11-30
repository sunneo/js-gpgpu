# 變更記錄

## 1.1.0

- 新增 `ops/nn_extra.js`（CPU 參考實作，Float64 中間計算，輸出 Float32Array）：
  - `layerNormNoAffineRef`：無仿射 LayerNorm（有偏變異數；擴散轉換器的 norm_out 與 AdaLayerNormZero 使用）。
  - `geluTanhRef`：GELU 的 tanh 近似。
  - `mhaNoncausalRef`：非因果多頭注意力（頭依序切分，與 reshape(T, H, hd) 相同）。
  - `addBiasRef`：每列加上偏置。
  - `timestepSinRef`：正弦時間步嵌入（同 diffusers 的 get_timestep_embedding，含 flip_sin_to_cos、downscale_freq_shift、奇數維度補零）。
- 新增 `ops/nn_extra_test.js`：逐元素對 PyTorch 與 diffusers 的期望值比對（`tools/nn_extra_fixture.json`，由 `tools/gen_nn_extra_fixture.py` 產生）。
  - 一般運算容差：絕對 1e-6、相對 1e-5。實測最大誤差約 2e-7（LayerNorm、GELU、注意力），偏置為 0。
  - 正弦嵌入容差放寬到絕對 2e-4：期望值由 torch 以 float32 算 t·頻率，t 到 999 時弧度誤差約 1e-4；實測最大誤差 5e-5。
- 尚未實作（不在本版）：上述運算的 WebGPU 核心。目前只有 CPU 參考版，之後 GPU 核心要與這裡逐元素比對。
- 正弦嵌入目前只在 CPU 算，沒有 GPU 版。

## 1.0.0（git 標籤 v1.0.0）

- 骨架建立：目錄結構、授權、package.json、README、THIRD-PARTY-NOTICES。
