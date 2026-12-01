# 變更記錄

## 1.13.0

- **自寫核心樣板（O14c）整套進 js-gpgpu**：`core/kernel_templates.js` 更新為真 GPU 驗證後的版本（reduce 分層歸約、transpose 共用記憶體分塊、scan 區塊前綴和，並含第二階段 `addOffsetsWgsl`）；`core/kernel_templates_test.js` 17 項通過（node，只驗索引與階段邏輯）；新增 `examples/custom_kernel_templates.js`（CPU 模擬範例）與 `examples/kernel_templates_gpu/index.html`（真 WebGPU 驗證頁）。
- 真 GPU 結果（Intel Xe-LPG，真 Chrome，見 FloatingAssistant 的 `0e1940003`）：54 項 WebGPU 對 CPU 參考全部通過；時間為牆鐘含讀回，GPU 在 1M 尺寸比 CPU 慢；純核心時間與優化前後**未量**。
- 先前 js-gpgpu 的 `core/kernel_templates.js` 是舊版（缺 `addOffsetsWgsl`）；FloatingAssistant 端的重複檔隨後移除，以這個倉庫為準。

## 1.12.0

- **矩陣乘的強制指定遵守派發**（`ops/mm_ops.js`）：強制值（窗格寫進 kernel_race 快取的 `overrides.matmul`）優先於競賽勝者與規則；派發路徑每次讀儲存（原始字串沒變就沿用解析結果）。
  - 強制不適用（例如 K 不是 4 的倍數時的 `mm_vec4_f32`）、不認得、或 gpu_core 沒有對應核心（只有 `mm_vec4_f32`、`mm_tiled_f32` 有）時忽略，原因由 `matmulForceStatus()` 回報，改用這個形狀的勝者或規則。
  - 新增匯出：`runtimeWinnerFor`、`matmulForceStatus`、`setOverrideStorage`（測試用）、`forcedOverrides`；`core/kernel_select.js` 新增只讀的 `readOverrides(raw)`。`pickMatmulKernel` 沒給 `o.overrides` 時讀儲存的強制值。
- 測試：`ops/mm_force_test.js` 11 項通過（node，假儲存）。`node tests/run.js`：83／84 通過，唯一失敗為既有的 `opencl/clc_js_test.js`（改版前即失敗，本版未動）。
- **未量測**：真 Chrome、真桌面版的派發（強制後實際派發的核心 id）不在這個倉庫量測；由 FloatingAssistant 的桌面評估驗證。

## 1.11.0

- 新增 `ops/pixart_gpu_fast.js`：PixArt 移植的 WebGPU 訓練步**第二版**——整步一次提交、狀態常駐 GPU（取代 1.10.0 每個運算一次派發＋回讀的版本；`pixart_gpu.js` 保留為參考）。
  - 整個步（批次所有樣本的前向、損失、反向、全域梯度範數與裁剪、AdamW、EMA）編成同一個 compute pass、同一次 submit；步末只回讀兩個純量（損失、梯度範數）。參數、m、v、EMA、梯度與全部中間緩衝區常駐；管線與綁定群組快取（依 批次大小×文字長度上限 建一張靜態派發表，文字長度上限分桶 8、16、24）；`sync()` 才把 GPU 狀態讀回主機（存檔、取樣、退回前），`upload()` 載入主機狀態（續訓）。
  - 批次維度直接進核心（R＝批次×N 列一起算）；文字長度不同的樣本補齊並以長度遮罩，空 caption 用 null 嵌入（梯度含嵌入表與 null）。注意力反向用前向存的 logsumexp 與 D 向量。單一階段儲存緩衝區上限 8 個，所以注意力反向的 dk、dv 分兩個核心。
  - 每次只改一項、重跑對拍與計時（同機同頁 `examples/pixart_gpu_fast/index.html`，真 Chrome，Intel Xe-LPG）：①整步一次提交＋常駐（相對 1.10.0 的每運算回讀）；②注意力第二版（每個 (b,i,h) 一個工作項，分數只算一次）；③平鋪矩陣乘（16×16 塊、2×2 暫存器、共用記憶體；lin、dX、dW 三式）；④逐欄加總改工作群組歸約。每項通過對拍才保留。
- **真 Chrome 實測對拍（誤差界不變）**：一步梯度（59 個張量，批次 4，文字長度 3、0、8、1）對 CPU 移植版：損失相對差 1.1e-8，梯度最大絕對差 6.2e-8，逐張量相對誤差（尺度同 1.10.0）最大 6.4e-7；3 步損失相對差 2.0e-7、參數最大差 1.7e-5；20 步損失相對差 7.4e-7、參數最大差 6.3e-5、EMA 5.8e-5（D16、2 區塊、批次 2、lr 1e-3）。
- **每步時間（同機同頁；GPU 預熱後 10 步平均，CPU 為 3 步平均；Intel Xe-LPG；批次含長度不同的文字，上限 12）**：

  | 設定 | CPU 移植版（JS Float64） | GPU 第二版 | 倍數 | 每步派發數 |
  |---|---|---|---|---|
  | D16、2 頭、2 區塊、N16、批次 2（小） | 約 15 ms | 約 13–15 ms | 約 1.0–1.2× | 369 |
  | D64、4 頭、3 區塊、N64（16×16×3、patch 2）、批次 8 | 約 900–1080 ms | 約 115 ms | 約 8–9× | 505 |
  | D64、4 頭、4 區塊、N64、批次 16 | 約 2500 ms | 約 190–240 ms | 約 10–13× | 641 |

  優化過程（D64、3 區塊、批次 8，GPU ms／步）：1.10.0 的每運算回讀（小設定 1850 ms，此規模未量）→ 整步一次提交 約 204–224 → 注意力第二版 約 182 → 平鋪矩陣乘 約 117 → 逐欄加總歸約 約 115（批次 16 那組 334 → 236 → 191）。小設定受派發數限制（約 34 µs／派發），GPU 只是持平。
- 未做與限制：f16（本卡有 shader-f16）沒有試，f32 為唯一路徑；Tk 超過 64 時注意力回到第一版核心（較慢）；沒有量大尺寸（N＝256 的 32×32 圖）；沒有融合 LayerNorm＋調變、q／k／v 三個 linear 合併等降派發數的優化。

## 1.10.0

- `ops/pixart_gpu.js` 加上 **GPU 反向、AdamW、EMA 與整個訓練步**（`accumulate`、`trainStep`）：新 WGSL 核心 linear 反向（dX、dW）、逐欄加總（db）、GELU 與 SiLU 反向、LayerNorm 反向、注意力反向（dq；dk 與 dv，含交叉注意力 Tq≠Tk）、AdamW（torch.optim.AdamW 的運算順序）、EMA；包含 caption 投影與 null 嵌入的梯度。調變的逐欄加總、殘差與小向量累加、全域梯度範數裁剪在 CPU（Float64）。LayerNorm 與 GELU 的 WGSL 改為逐字複製進本檔（不再依賴 nn_extra_gpu）；嵌入版用 `setDeps({ nn })` 接 nn_ops。
- **真 Chrome 實測**（Intel Xe-LPG，WebGPU；`examples/pixart_gpu_train/index.html`；D＝16、2 頭、2 區塊、N＝16、pd＝12，批次 2〔一筆有文字、一筆空 caption〕，AdamW lr 1e-3、EMA 0.999、梯度裁剪 1）：
  - 一步梯度（59 個張量，批次 3）對 CPU 移植版：損失相對差 6.9e-9；梯度最大絕對差 5.2e-8（全部梯度最大值 0.318）；逐張量相對誤差（尺度取該張量最大值與全域最大值 1e-3 較大者）最大 6.8e-7。理論上為零的張量（注意力 k 的偏置）只剩 f32 雜訊，用該張量自己的尺度衡量會假失敗，已在頁面註明。
  - 3 步：損失相對差最大 2.3e-7，參數最大絕對差 4.9e-5，EMA 4.6e-5。
  - 20 步：損失相對差最大 7.9e-7，參數最大絕對差 9.4e-5，EMA 9.7e-5（AdamW 對近零梯度的正規化把 f32 差放大到權重，量級同 1.6.0 記錄的 float32 時間步殘留）。
  - **每步時間（同機同頁，上述設定）**：GPU 移植版約 1850 ms／步，CPU 移植版（JS Float64）約 6–10 ms／步。GPU 版慢約兩百倍：每個運算一次派發加回讀、權重每次重新上傳、模型極小；尚未做合併提交與常駐，所以目前 GPU 版不是加速，只是通過對拍的功能版。
- 偏離：f32 運算；調變加總與梯度範數在 CPU；其餘同 1.8.0 偏離清單。

## 1.9.0

- 新增 `ops/pixart_gpu.js`：PixArt 移植（移植自 diffusers v0.35.2）的 **WebGPU 整模型前向**（WGSL，f32）：linear、silu、modulate、gate_residual、add、非因果注意力（自注意力與交叉注意力，Tq≠Tk）新核心；LayerNorm（無仿射）與 GELU(tanh) 重用 `nn_extra_gpu` 已驗證的核心。結構與 `pixart_cpu.js` 的 forward 相同；每個運算之間資料回到 CPU（先求正確，未合併提交、權重未常駐）。
- **真 Chrome 實測**（Intel Xe-LPG，WebGPU；`examples/pixart_gpu/index.html`，本機靜態伺服器）：同權重同輸入，GPU（f32）對 CPU 移植版（Float64）最大絕對誤差 3.0e-7、最大相對誤差 4.3e-5（有文字與空 caption null 嵌入，t＝0、37、97 共 6 組）；對 diffusers 輸出（pixart_fixture）最大絕對誤差 3.0e-7。頁面門檻絕對 1e-3＋相對 1e-3，6 組皆通過（0 個超標）。
- 未做：GPU 反向、AdamW、EMA（所以產品還不能用 GPU 訓練，也還沒有「GPU 移植版」選項）；效能未量（每運算回讀，預期很慢）。
- 偏離：f32 運算（CPU 移植版為 Float64）；其餘同 1.8.0 偏離清單。

## 1.8.0

- 新增 `ops/pixart_init.js`：移植自 diffusers v0.35.2 的位置表 `get_2d_sincos_pos_embed`（PatchEmbed 的呼叫參數：grid＝邊長/patch、base_size＝grid、interpolation_scale＝max(邊長//64, 1)）與 PixArtTransformer2DModel 的初始化（torch 預設 Linear／Conv2d：U(±1/√fan_in)，scale_shift_table：randn/√D；diffusers 的這個類別沒有 adaLN 零初始化）。位置表不再需要呼叫端提供。
- 新增 `ops/pixart_init_test.js`：位置表對 diffusers 緩衝區最大誤差 2.96e-8；初始化的名稱與形狀與 diffusers state_dict 相同。分布的統計檢定與「同權重對 python vendored 版」的逐元素對拍在 studio 的 tests/core/diffusion_port_init_test.js、diffusion_port_oracle_test.js。
- **與 diffusers 的偏離清單（產品路徑，彙整；各項理由見對應檔檔頭）**：
  1. 文字詞元：位元組詞元（UTF-8，最多 24 個）加 256×D 嵌入表，取代 T5／CLIP 文字編碼器；之後可換文字編碼器（換 `text_emb` 與 caption_channels 即可）。
  2. 空 caption：可學習的 null 嵌入 `text_null_emb`（長度 1 的序列），PixArt 原作則用文字編碼器對空字串的輸出；兩者都不在 diffusers 的 state_dict 內。
  3. 初始化：結構與分布一致，亂數不是 torch 的（JS 無法位元相同重現）；逐元素對拍改由 python vendored 版以種子產生權重後匯出載入。
  4. 時間步正弦以 float32 運算（同 diffusers，殘留差約 1e-8）；DDPM 的 β 在 Float64 計算（diffusers 用 float32）。
  5. 沒有 dropout（設 0）、沒有 attention_mask（每個樣本各自前向，文字長度可不同）、沒有 gradient checkpointing。
  6. 產品用 T＝100 的線性排程（資料少、步數少），其餘排程參數照 diffusers（beta_start 1e-4、beta_end 0.02）。
  7. 梯度裁剪（1.0）、AdamW（wd 0.01）、EMA（decay 0.999，warmup 式）照 diffusers 官方訓練範例；沒用到的嵌入列每步仍參與更新（梯度為零），與 torch 對「grad 為 None 的參數略過」不同。
  8. 引擎目前是 CPU（Float64，JS）；WGSL 整模型版未完成，產品不使用 WebGPU 跑擴散。

## 1.7.0

- 空 caption 的文字條件：新增可學習的 null 嵌入（`W.null_emb`，載入鍵 `text_null_emb`，可選）。空 caption 時以它作為長度 1 的文字序列進入交叉注意力；沒有載入 null 嵌入時，空 caption 會報錯，不默默使用零。
  - 偏離 diffusers：diffusers 0.35.2 的 PixArtTransformer2DModel 本身沒有此參數（無條件嵌入屬於 PixArt 原作的訓練流程，本專案只依其設計描述實作，尚未對照原作程式碼）。此參數不在 diffusers state_dict 內，是本專案新增。
  - 實測：梯度對中央有限差分最大相對誤差 7.9e-8（門檻 1e-6，ops/pixart_null_test.js）；反載入後保留該鍵；缺值時報錯。
- 文字詞元的偏離（與 diffusers 不同，尚未改動 CPU 版的詞元來源）：產品改用位元組詞元（沿用產品現有 caption，最多 24）後接 caption 投影，取代 PixArt 原作的 T5 文字編碼器；若要完全對齊原作，之後換成文字編碼器。

## 1.6.0

- 移植自 diffusers v0.35.2（huggingface/diffusers，Apache-2.0）的文字條件 PixArt 模型與訓練／取樣元件，**CPU 參考（Float64）完整版**：前向（ops/pixart_cpu.js）、反向（ops/pixart_grad.js）、AdamW、EMAModel、DDPM 排程與 add_noise、DDPM 祖先取樣的一步、DDIM 取樣（ops/pixart_train.js）；state_dict 載入與反載入（ops/pixart_load.js）。每個函式檔頭或旁註標出對應的 diffusers 模組與函式。
- 逐項偏離 diffusers（理由見各檔檔頭）：
  1. 時間步正弦以 float32 運算（Math.fround 每步），與 diffusers 預設相同；殘留差來自 torch 向量化 sin、cos、exp 的最後一位。
  2. 位置表 pos_embed.pos_embed 由呼叫端提供（diffusers 以 get_2d_sincos_pos_embed 算出、為非持久緩衝區）；尚未移植該函式。
  3. 沒有 dropout（diffusers 設為 0）、沒有 attention_mask、沒有 gradient checkpointing。
  4. DDPM 排程 ᾱ 在 Float64 計算（diffusers 的 DDPMScheduler 用 float32）。
- 實測（小尺寸 8×8×3、patch 2、D＝16、2 頭、2 區塊、3 步、2 筆樣本/步，權重與資料固定種子，對 diffusers 0.35.2 同權重）：
  - 逐層前向（tools/pixart_fixture.json，ops/pixart_layerB_test.js）：時間步 6.0e-8（float32 最後一位）、調變 1.2e-9、區塊 0 與 1 皆 9e-10、ε 3.6e-9；門檻 1e-6。突變測試（一個權重放大 1%）失敗，確認門檻有效。
  - 整模型（tools/pixart_train_fixture.json，ops/pixart_train_test.js）：3 步損失相對誤差 4e-10、2e-8、2e-8；第 0 步梯度（全部張量）最大絕對誤差 2.5e-8；3 步 AdamW 後權重最大絕對誤差 1.1e-5（只有 timestep_embedder.linear_1 這一組，Adam 對近零梯度的放大；其餘張量 ≤ 6e-7，門檻 1e-4 對此組、1e-6 對其餘）；EMA 同上 1.1e-5。
  - 修正記錄：移植初版的 EMA 用固定衰減，與 diffusers 不同（diffusers 的 get_decay 在 use_ema_warmup＝false 時仍用 (1+step)/(10+step) 暖身式，前三步衰減 0、2/11、3/12）；已改為與 diffusers 相同，對拍後才通過。
  - DDPM：ᾱ 相對誤差 1.1e-7（float32 來源）；add_noise 最大絕對誤差 5.9e-7；祖先取樣一步（t＝50、t＝0，雜訊與 diffusers 相同）最大絕對誤差 3.1e-6（t＝0 用 diffusers 的 float32 ᾱ 時為 3.6e-9）。
  - DDIM：4 步取樣（η＝0）最大絕對誤差 1.3e-6。
- 未做：WGSL（GPU）版；studio 產品路徑改呼叫本移植版（dit_device.js、diffusion_core.js 仍是自設計舊實作，已標示未移到 legacy/）；C 層（端到端、3 種子、留出組）；A 層 T1–T3（背景執行中，未完成）。1.5.0 的數字已被 1.6.0 取代（時間步改為 float32）。

## 1.5.0

- 移植自 diffusers v0.35.2 的 PixArtTransformer2DModel（huggingface/diffusers，Apache-2.0）。來源模組與逐項偏離見 `ops/pixart_cpu.js` 檔頭。
- 新增 `ops/pixart_load.js`：diffusers state_dict（原樣鍵名）→ 參數的載入器，每個張量檢查形狀；patch 卷積權重依 token 排列重排。
- `ops/pixart_layerB_test.js` 改為經載入器讀取 diffusers state_dict 再比對（不再手寫欄位）。實測：逐層對 diffusers（Float64）最大絕對誤差 5.6e-16（門檻 1e-9）；突變測試（一個權重放大 1%）比對失敗，確認門檻有效。
- 已知缺口：pos_embed 位置表（diffusers 的非持久緩衝區）仍由呼叫端提供，尚未移植 get_2d_sincos_pos_embed；只有前向，沒有反向與 WGSL 版；沒有整模型損失、一步梯度、DDIM 取樣的對拍。

## 1.4.0（已由 1.5.0 取代其描述）

- 新增 `ops/pixart_cpu.js`：PixArt 風格文字條件 DiT 的 CPU 參考（Float64），**只含前向**：patch 嵌入（矩陣乘）與固定位置、正弦時間步（256 維）、ada_norm_single 調變、文字嵌入表與 caption projection、自注意力、交叉注意力（K/V 來自文字側）、FFN、輸出層。
- 新增 `tools/gen_pixart_fixture.py`（用 diffusers 0.35.2 的 PixArtTransformer2DModel，權重全部重新隨機，8×8×3、patch 2、D＝16、2 頭、2 區塊、3 個文字詞元）與 `tools/pixart_fixture.json`。
- 新增 `ops/pixart_layerB_test.js`：逐層對 diffusers（同權重，Float64）。實測最大絕對誤差：時間步 3.6e-15、時間嵌入 1.9e-16、調變 1.1e-16、patch＋位置 2.2e-16、文字 5.6e-17、區塊 0 與 1 皆 4.4e-16、最終 ε 5.6e-16（門檻 1e-9）。
- 未做：反向（整區塊梯度）、WGSL 版、文字條件的訓練接線（studio 端）。這一版的版本號只代表前向參考。

## 1.3.0

- 新增 `ops/nn_bwd_gpu.js`：反向核心的 WebGPU（WGSL）版本，與 `ops/nn_bwd.js` 同介面（多一個 opts）：
  - 線性層反向（`linearBwd`：dx、dW、db 各一個著色器）、SiLU 反向、GELU（tanh）反向、無仿射 LayerNorm 反向、調變反向（dxh 逐元素；ds、dsh 每個批次×通道一個工作項）、非因果多頭注意力反向（dq 一個著色器；dk、dv 一個著色器，各工作項自行重算 softmax 統計量，不回讀中間結果）。
  - 正弦時間步嵌入的 WebGPU 版（`timestepSin`，與 `ops/nn_extra.js` 的 `timestepSinRef` 同式，f32 計算）。
- 新增 `ops/nn_bwd_gpu_test.js`（node）：靜態檢查每個著色器宣告的綁定都有被使用、綁定索引連續；並測 CPU 退路（node 沒有 WebGPU）對 PyTorch fixture 的數值。
- 新增 `examples/nn_bwd_gpu/index.html`（Chrome 實機頁面測試）：七個 op 的 WebGPU 核心逐元素對 PyTorch autograd（`tools/nn_bwd_fixture.json`、`tools/nn_extra_fixture.json`）與 CPU 參考版，全部 layer＝T1 且通過。
  - 實測（Chrome，WGSL 實際執行，對 PyTorch 的最大絕對誤差）：linear 反向 4.8e-7、SiLU 反向 4.8e-7、GELU 反向 1.8e-6、LayerNorm 反向 1.2e-7、注意力反向 3.6e-7、調變反向 0、時間步嵌入 6.1e-5。
  - 門檻：絕對 1e-4 + 相對 1e-4（與 `examples/nn_extra_gpu` 相同）。
- 未做（不在本版）：線性層前向經矩陣乘（`mm_ops`）的接線、整步訓練（前向＋損失＋反向＋AdamW 一次提交）的 GPU 版、與 CPU 版逐步比較與計時。這些沒有量測，不宣稱。

## 1.2.0

- 新增 `ops/nn_extra_gpu.js`：上述運算的 WebGPU（WGSL）核心：無仿射 LayerNorm、GELU tanh、偏置加法、非因果多頭注意力；沒有 WebGPU 時退回 CPU 參考版並寫明原因。
- 新增 `examples/nn_extra_gpu/index.html`（Chrome 實機頁面測試）：四個 WebGPU 核心逐元素對 PyTorch 期望值與 CPU 參考版，實測全數通過（最大誤差約 3e-7；每個結果都標明實際執行層為 T1＝WGSL）。
- 實測環境：Chrome 158，轉接器 nvidia，架構 kepler（設備名未回報，GT 720 為推定，尚未以設備名確認）。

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
