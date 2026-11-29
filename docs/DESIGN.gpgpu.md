# DESIGN.gpgpu：gpgpu 套件總設計

狀態：設計與分析文件（2026-11-29）。本輪**沒有搬移、沒有改名、沒有改任何產品原始檔**。唯一新增的程式檔是只讀分析腳本 `scripts/gpgpu-deps.js` 與其測試 `scripts/gpgpu-deps.test.js`。
搬移步驟與驗證閘門見 [DESIGN.gpgpu.move-plan.md](DESIGN.gpgpu.move-plan.md)。

本文所有數字來自 `node scripts/gpgpu-deps.js`（只讀掃描 `renderer/src/gpu/` 頂層 `.js`）或實際 grep／讀檔；沒有實測或讀到的寫成「未驗證」。

---

## 0. 範圍與目的

`renderer/src/gpu/` 現在混了四種東西：GPU 基礎層、運算層、OpenCL 與 cudaweb 的前端、以及模型與訓練程式（客戶）。測試與評估檔也散在同一資料夾。目標是把 GPU 運算拆成一個可以單獨強化的套件，模型與訓練留在外面當客戶。

非目標（本文不做）：不改 cudaweb 或 OpenCL 的演算法；不改熱更新與發布流程（由管理者負責）。

---

## 1. 現況盤點（實測數字）

| 項目 | 數字 | 來源 |
|---|---|---|
| 頂層 `.js` 檔（不含子資料夾） | 221 | `analyze()` 的 `files` |
| 其中測試（`_test.js`、`.test.js`） | 116 | 檔名規則 |
| 其中工具（bench、runner、node_eval） | 6 | 檔名規則 |
| 非測試非工具（分層的主體） | 99（基礎 25、運算 29、OpenCL 14、cudaweb 2、客戶 29） | 同上 |
| 未分類 | 0 | 同上 |
| 非 js 檔 | `.py` 4 個（`async_overlap_fake_bench.py`、`cudaweb_py_test.py`、`fa_gpu_py_test.py`、`mp_shim_py_test.py`）、`profile_priors.json`；子資料夾 `examples/`（未遞迴掃描）；另有一個隱藏資料夾 `.floating-assistant/`（見 §5 第 8 點） | `readdir` |

註：使用者描述的「105 個非測試 js」＝ 99 個分層檔 + 6 個工具檔。

**require 邊**：363 條（同資料夾）。**UMD 全域邊**：52 條。**正式程式的注入接線**：0 條可靜態追蹤（見 §3.3）。
**跨資料夾 require**：9 個檔（全是測試，加上 `full_param_step_device.js` → `studio/llm_full_data.js`、`nr_gen_params.js` → `../../../nr-gen-params.js`）。

---

## 2. 分層

分層規則（rank 越小越下層）：基礎 0；運算、OpenCL 前端、cudaweb 前端 為 1；客戶 2。**合法方向是高 rank 依賴低 rank**。違規＝下層依賴上層。測試與工具不參與判定。

> 分層是本文的決定（見 §5），不是既有程式的分層。現在有 13 條違規（§3.2），搬移前要先清掉。

### 2.1 基礎層（base，25 檔）

檔案：`gpu_core`、`kernel_gen`、`kernel_templates`、`kernel_select`、`kernel_race`、`gpu_pool`、`gpu_mem`、`gpu_async_queue`、`gpu_preload`、`gpu_race_device`、`device_pick`、`variant_race`、`variant_table`、`mm_geom`、`kir`、`kir_gen`、`kir_webgl2`、`kir_webgpu`、`kir_host_hooks`、`kir_conformance_cases`、`graph_session`、`profile_priors`、`nr_gen_params`、`mp_core`、`gpu_fakes`。

- **職責**：WebGPU 與 WebGL2 的裝置、管線與緩衝區池；核心 WGSL 與 KIR 產生；核函式選擇與競速；裝置能力探測；非同步佇列。
- **對外介面（已讀 `module.exports` 確認）**：
  - `gpu_pool`：`createPool, poolFor, pipelineFor, bucketOf, DEFAULT_CAP_BYTES`
  - `gpu_async_queue`：`createGpuQueue, QueueFullError`
  - `device_pick`：`decide, cpuBench, gpuBench, probe, FEATURES, MIN_GFLOPS, CPU_FACTOR`
  - `kernel_select`：`DEFAULT_CAPS, probeCaps, tierOf, pickVariant, VARIANTS, meets, capsHash, shapeBucket, cacheKey, pickWithCache, medianOf, chooseWinner, raceVariants, createWinnerCache, defaultStorage, WINNER_KEY`
  - `mm_geom`：`mmGeomWgsl, mmGeomDims, mmVec4TWgsl, mmVec4TOk, mmPipeWgsl`
  - `gpu_core`、`gpu_mem`、`kernel_gen`、`kir*`、`gpu_preload` 的匯出是 UMD 工廠（`factory(...)`），未逐一列出。
- **細節在哪**：`DESIGN.webgpu-cuda.md`（根目錄）、`DESIGN.core-ir.md`（根目錄）、`TARGET.cudaweb-cublas.md`（docs）。
- **狀態**：嵌入到 `floating-assistant.js` 的部分見 `scripts/embed-code-ui.js`（GPU 核心、GPU 相容層、KIR 串接）。
- **測試入口**：`gpu_core.test.js`、`gpu_mem.test.js`、`gpu_pool_test.js`、`gpu_async_queue_test.js`、`device_pick_test.js`、`kernel_select_test.js`、`kir_test.js`、`kir_webgpu_test.js`、`kir_conformance_test.js`（由 `scripts/run-core-tests.js` 列名執行）。
- **未驗證**：這些測試是否都在 `run-core-tests.js` 內（只確認其中列出 32 行含 `renderer/src/gpu/`，未逐一對照）。

### 2.2 運算層（ops，29 檔）

檔案：`nn_ops`、`mm_ops`、`mm_splitk`、`mm_subgroup`、`mm_tile_wg`、`conv_ops`、`conv_im2col`、`attn_ops`、`attn_gpu`、`attn_splitkv`、`fused_ops`、`infer_ops`、`infer_poc_core`、`head_service`、`matmulnbits_ref`、`matmulnbits_gpu`、`matmulnbits_splitk`、`q8mm_splitk`、`o1m_uniform`、`o1m_tex`、`cpu_gemm`、`cpu_gemm_rows`、`cpu_gemm_wasm`、`cpu_gemm_offload`、`cpu_gemm_race`、`cpu_share`、`hetero_split`、`hetero_rates`、`hetero_rates_idb`。

- **職責**：矩陣乘、卷積、注意力、融合運算、推論用運算；CPU 與 GPU 分流（cpu_share、hetero_*）。
- **對外介面（已讀確認）**：
  - `nn_ops`：`rmsnorm, softmax, silu, rope, adamw, createBatch, runWgsl, getDevice, getGl, glSupport, glRun, tryLayers, nnBackendInfo, withMeasureLock, requestExclusiveGpu, registerIdleGpuHolder, NN_OPS, WGSL_*`
  - `mm_ops`：`matmul, matmulRef, matmulInt, plan, pickMatmulKernel, setMatmulCaps, raceMatmul, initMatmulTuning, setOffloadCrossover, rerunMatmul, WGSL_MM_*`
  - `conv_ops`：`conv1d, conv2d, convT2d, convInt1d, norm1, norm2, normT, WGSL_CONV*`
  - `cpu_share`：`createCpuShare, cpuRowsRef, workerSource, getShared, cpuPathFor, MIN_FLOPS, MIN_ROWS, MAX_CPU_RATIO`
- **依賴（`analyze()` 實測的 require 邊）**：`nn_ops` → `gpu_core`、`gpu_pool`、`mm_geom`；`mm_ops` → `nn_ops`、`gpu_core`、`kernel_select`、`mm_subgroup`、`mm_splitk`、`cpu_share`、`cpu_gemm_offload`、`variant_race`、`profile_priors`。全部是運算層到基礎層，方向正確；`mm_ops` ↔ `nn_ops` 是運算層內部依賴。
- **細節在哪**：`DESIGN.webgpu-cuda.md`（根目錄）、`docs/DESIGN.cudaweb-matmul.md`、`docs/DESIGN.cudaweb-hetero*.md`、`docs/DESIGN.cudaweb-dispatch-fusion.md`。
- **狀態**：cudaweb 的 matmul、hetero、dispatch 融合各有設計文件（內容未逐篇讀，只確認存在）。
- **測試入口**：`nn_ops_test.js`、`mm_ops_test.js`、`conv_ops_test.js`、`attn_ops_test.js`、`fused_ops_test.js`、`cpu_share_test.js`、`hetero_split_test.js` 等。
- **未驗證**：運算層與基礎層之間是否有循環（只看到單向的 ops → base 邊，未跑循環檢查）。

### 2.3 前端：OpenCL（frontend-opencl，14 檔）

檔案：`cl_front`、`cl_host_ops`、`cl_host_page`、`cl_host_stdio`、`cl_icd`、`cl_cache`、`clc_js`、`clc_spv`、`spv_asm`、`spv_fixtures`、`spv_js`、`spv_kir`、`spv_tables`、`spv_wasm`。
另有 `renderer/src/uml/llvm_cl_icd.js`（不在 gpu 資料夾，嵌入時接在 KIR 之後，見 `scripts/embed-code-ui.js` 第 414 行）。

- **職責**：把 OpenCL C 與 LLVM IR 經 SPIR-V 轉成 KIR，最後由 KIR 後端執行；提供 OpenCL ICD 介面。
- **對外介面（已讀確認）**：`clc_js` 與 `clc_spv` 是 UMD 工廠；`spv_kir` 的工廠參數為 `spv_tables`、`spv_js`；`cl_icd` 掛 `FaClIcd`；`cl_front` 掛 `FaClFront`。
- **依賴（實測 UMD 邊）**：`cl_icd` 讀取 `FaSpvWasm`、`FaSpv`、`FaClc`、`FaClFront`、`FaKir`、`FaSpvKir`、`FaClc2Spv`，全部由 OpenCL 前端或基礎層（`kir`）提供，方向正確。`cl_front` 本身沒有依賴邊。
- **細節在哪**：`DESIGN.pyopencl.md`（根目錄）、`HANDOFF.llc-opencl.md`（根目錄）、`DESIGN.core-ir.md`（根目錄）。
- **狀態**：未逐篇讀這三份文件的最新狀態。
- **測試入口**：`cl_*_test.js`、`clc_*_test.js`、`spv_*_test.js`、`cl_real_layer.test.js`、`cl_backend_py.test.js`、`cudaweb_py_test.py`（Python 測試，不歸本套件的 node 測試）。
- **未驗證**：OpenCL 前端與 cudaweb 前端是否共用 KIR 的全部路徑（只確認 KIR 嵌入順序）。

### 2.4 前端：cudaweb（frontend-cudaweb，2 檔）

檔案：`cudaweb_runtime.js`、`cudnn_subset.js`。另有 `renderer/src/gpu/cudaweb_py_test.py`（測試）與 `pybridge/cudaweb.py`（根目錄 `pybridge/`，未驗證是否在本套件內；本輪未讀）。

- **職責**：提供 cudaweb 的運行環境（`createRuntime`）、matmul 與 matmulMany；cudnn 子集（UMD）。
- **對外介面**：`cudaweb_runtime` 的 `createRuntime(o)`，`o` 為注入物件（`o.nn`、`o.mm`、`o.navigator`、`o.device`）；`rt.matmul(A,B,m,k,n,fl)`、`rt.matmulMany(items)`。
- **依賴**：`cudaweb_runtime` 依賴 `train_fused`（客戶層）— **違規**，見 §3.2。
- **細節在哪**：`docs/DESIGN.cudaweb-hetero-data-parallel.md`、`docs/DESIGN.cudaweb-hetero.md`、`docs/DESIGN.cudaweb-matmul.md`、`docs/TARGET.cudaweb-cublas.md`、`docs/INVENTORY.cudaweb-entries.md`、`docs/INVENTORY.cudaweb-training.md`、`docs/PLAN.cudaweb-training-phases.md`、`docs/HANDOFF.cudaweb-*.md`。
- **測試入口**：`cudaweb_runtime_test.js`、`cudnn_subset_test.js`、`cudaweb_py_test.py`。

### 2.5 客戶：模型與訓練（client，29 檔）

檔案：`qwen_*`（chat、decode、decode_q4、gpu、models）、`whisper_*`（attach、enc、gpu）、`moss_*`（decoder、gpu、local、sampling）、`midi_*`（decoder、gpu、session）、`llm_*`（arch、skeleton、skeleton_gpu、q8_onnx）、`llava_skeleton`、`smolvlm_skeleton`、`vit_skeleton`、`onnx_interp`、`onnx_lite`、`onnx_ops_more`、`train_fused`、`train_step_device`、`full_param_fused`、`full_param_step_device`。

- **職責**：用基礎層與運算層做模型推論與訓練。不應被下層引用。
- **違規來源**：`graph_session`（基礎）與 `head_service`、`infer_poc_core`（運算）依賴 `onnx_lite`；`cudaweb_runtime` 依賴 `train_fused`；`gpu_fakes`（基礎）依賴 `train_fused`、`train_step_device`、以及若干運算模組。
- **細節在哪**：`docs/PLAN.cudaweb-training-phases.md`、`docs/CHECKLIST.cudaweb-optimize.md`、`DESIGN.webgpu-cuda.md`（各模型章節）。

### 2.6 工具與測試（不分層）

- 工具：`bench_core`、`bench_run`、`cpu_gemm_bench`、`cpu_gemm_multi_bench`、`cpu_gemm_race_run`、`node_eval`。`node_eval.js` 檔頭寫明給 `scripts/eval/` 的逐節點對拍用（被引用的檔案未逐一核對，未驗證）。
- 測試：116 檔，不分層，可以依賴任何層。

---

## 3. 依賴分析

### 3.1 方法（`scripts/gpgpu-deps.js`）

- 只讀：`fs.readFileSync`、`readdirSync`，不寫檔。
- 三種邊：
  1. `require('./x.js')`：同資料夾。`require('../…')` 另列為跨資料夾。
  2. UMD 全域：`.FaXxx = …` 為提供方，`.FaXxx` 讀取為使用方。提供方只看 gpu 資料夾內的賦值；嵌入腳本替模組掛的全域（`self.FaKernelSelect = module.exports` 等）另外記錄，不算提供方。
  3. 依賴注入：`const V = require('./x.js')` 之後在 `key: V` 出現，而且 `key` 在被注入方讀取清單（`o.key.fn(…)`）中，且呼叫端不是測試或工具。
- 註解行（`//`、`*`、`/*` 開頭）略過；字串內的 `require` 文字仍會被計入（已知限制）。
- 分層規則見 §2。測試與工具不判定違規。
- 測試：`node scripts/gpgpu-deps.test.js`（假資料夾測三種邊與違規、真實資料夾測已知違規與跨資料夾 require）。已通過。

### 3.2 反向依賴違規（13 條，實測）

| 來源（層） | 目標（層） | 型態 | 位置與性質 |
|---|---|---|---|
| `gpu_fakes.js`（基礎） | `nn_ops.js`（運算） | require | 測試替身依賴運算 |
| `gpu_fakes.js`（基礎） | `fused_ops.js`（運算） | require | 同上 |
| `gpu_fakes.js`（基礎） | `matmulnbits_ref.js`（運算） | require | 同上 |
| `gpu_fakes.js`（基礎） | `attn_gpu.js`（運算） | require | 同上 |
| `gpu_fakes.js`（基礎） | `train_fused.js`（客戶） | require | 同上（模型） |
| `gpu_fakes.js`（基礎） | `train_step_device.js`（客戶） | require | 同上（模型） |
| `graph_session.js`（基礎） | `onnx_lite.js`（客戶） | require | 基礎層接模型格式 |
| `graph_session.js`（基礎） | `onnx_interp.js`（客戶） | require | 同上 |
| `head_service.js`（運算） | `onnx_lite.js`（客戶） | require | 運算接模型格式 |
| `head_service.js`（運算） | `onnx_lite.js`（客戶） | UMD `FaOnnxLite` | 同上（經全域） |
| `infer_poc_core.js`（運算） | `onnx_lite.js`（客戶） | require | 同上 |
| `cudaweb_runtime.js`（前端） | `train_fused.js`（客戶） | require | 只為了 `pickForwardPrecision`（函式應移到基礎層） |
| `kir_host_hooks.js`（基礎） | `cl_front.js`（前端 OpenCL） | UMD `FaClFront` | 基礎層依賴 OpenCL 前端 |

注意：`gpu_fakes.js` 是測試替身，但它位在基礎層的資料夾，我把它歸為基礎（§5）。若日後移到 `tests/`，這 6 條違規會消失，但要先確認沒有正式程式依賴它（**未驗證**：本輪只看到 gpu 資料夾內的引用，沒搜 renderer 其他資料夾）。

### 3.3 依賴注入

- 正式程式（非測試）中，**靜態追蹤不到的注入點**：`full_param_step_device.js` 第 356 行 `fullParamStepDevice({ nn: nn, … })` 的 `nn` 來源不在本檔的 `require` 綁定裡（未驗證其來源；可能在函式參數）。
- 被注入方讀取的 key（`o.key.fn(…)`）：`nn` 6 處、`mm` 1 處、其他 `v`、`colors`、`mvp`、`offset`、`store`、`WE` 為非模組資料，與注入無關。
- 結論：`o.nn`、`o.mm` 是實際的注入點；它們的呼叫端大多在測試檔（`train_head_test.js`、`layer_batch_test.js`、`train_step_test.js`）與 `full_param_step_device.js`。注入的實際接線（studio、floating-assistant）**未在本輪追蹤**（見 §6）。

### 3.4 UMD 未解析的全域

分析器在 gpu 資料夾內找不到提供方的全域：

| 讀取者 | 全域 | 由誰提供（已 grep 確認） |
|---|---|---|
| `attn_gpu.js` | `FaNnOps` | 沒有 gpu 內的提供方（`nn_ops.js` 只有 `module.exports`）；嵌入腳本是否提供，未驗證（grep 只確認了 `FaKernelSelect`） |
| `head_service.js` | `FaInferOps` | 未驗證 |
| `kernel_race.js` | `FaKernelSelect` | `scripts/embed-code-ui.js` 第 759 行 `self.FaKernelSelect = module.exports` |
| `variant_race.js` | `FaKernelSelect` | 同上 |
| `matmulnbits_splitk.js` | `FaMatmulNBitsRef` | 未驗證 |
| `qwen_chat.js` | `FaNrGenParams` | 未驗證（`nr_gen_params.js` 的 UMD 名稱未確認） |
| `qwen_decode.js` | `FaInferOps` | 未驗證 |

這些全域在 node 測試中靠 `require`，在瀏覽器靠嵌入腳本的順序。**這是搬移時最容易出錯的地方**：全域名稱與嵌入順序綁在一起，改路徑不會報錯，只會在瀏覽器執行時才爆。

### 3.5 跨資料夾依賴（gpu 以外）

- `full_param_step_device.js` → `renderer/src/studio/llm_full_data.js`（實際執行路徑，非測試）。
- `nr_gen_params.js` → `desktop-app/nr-gen-params.js`（根目錄，node 測試轉接；註解說明不嵌入）。
- 反向：`renderer/src/studio/` 與 `scripts/eval/` 大量引用 gpu（見 §4）。

---

## 4. 外部引用（gpu 路徑被誰用）

實測（grep，範圍 `desktop-app/`，排除 `node_modules` 與 gpu 資料夾本身）：引用 `renderer/src/gpu` 的檔共 **183 個**。主要來源：

- `scripts/embed-code-ui.js`：14 行，硬編碼 gpu 檔名清單（見搬移計畫 §2）。
- `scripts/run-core-tests.js`：32 行，列出測試路徑。
- `scripts/eval/*.html`、`*.js`：130 個檔（評估頁以路徑引用）。
- `renderer/src/floating-assistant.js`：11 行（多數是嵌入後的字串內容與註解，未逐行核對，**未驗證**）。
- `renderer/src/studio/`、`renderer/src/gpu/`（自身）、`docs/`（HANDOFF、CHECKLIST、PLAN、DESIGN 系列，全部是文字引用）。

`package.json` 的 `files`：`renderer/**/*` 已包含整個 renderer，`!renderer/src/**` 排除原始碼，只加入 `renderer/src/recipe/judge_core.js`。所以 gpu 資料夾**不需要**改 `files`（已讀 package.json 確認）。

`scripts/build-web-lazy.js`、`scripts/web-lazy-check.js`、`build-assistant.js`：本輪讀取，三檔內**沒有** `gpu` 路徑字串（grep 無結果）。`build-web-lazy.js` 依 `floating-assistant.js` 的區塊標記切分（未逐行核對）。因此 web-lazy 本身不直接綁 gpu 路徑，但它切的是 `floating-assistant.js`，嵌入內容改變會影響切分。

---

## 5. 本文的決定（歧義自決，管理者可代決）

1. **分層以 rank 判定**：基礎 0、運算與兩個前端 1、客戶 2。運算與前端同層，互相可以依賴。理由：cudaweb 與 OpenCL 前端都要用運算層（例如 `cudaweb_runtime` 用 `nn_ops`）。
2. **`gpu_fakes` 歸基礎層**（測試替身）。理由：它在基礎資料夾且由測試使用。它的 6 條違規一起列出。
3. **`mp_core` 歸基礎層**：檔頭寫明是純排程邏輯、不碰 Worker／Pyodide。
4. **`node_eval` 歸工具**：檔頭寫明是 `scripts/eval/` 逐節點對拍用。
5. **`bench_*`、`cpu_gemm_bench`、`cpu_gemm_multi_bench`、`cpu_gemm_race_run` 歸工具**：檔名判定，未逐一讀內容。
6. **`cpu_gemm*`、`hetero_*`、`cpu_share` 歸運算層**（不歸基礎）。理由：依賴 `cpu_gemm_wasm` 與 worker，但沒有依賴客戶。未驗證是否應歸基礎。
7. **`examples/` 子資料夾不納入分層**（未遞迴掃描）。
8. **`.floating-assistant/`**：在 `renderer/src/gpu/` 的 `readdir` 結果中出現過（一個隱藏資料夾，內容未讀）。它不在 `git status -- renderer/src/gpu` 中。**未驗證來源**，搬移前要先弄清楚，不要搬。

---

## 6. 未驗證與未做

- 未驗證：`run-core-tests.js` 是否涵蓋 gpu 的全部測試（只確認有 32 行引用 gpu 測試）。
- 未驗證：`FaNnOps`、`FaInferOps`、`FaMatmulNBitsRef`、`FaNrGenParams` 在嵌入腳本中的提供方（§3.4）。
- 未驗證：注入點 `nn:` 在 studio 與 floating-assistant 的實際接線（§3.3）。
- 未驗證：`renderer/src/floating-assistant.js` 的 11 行引用逐行內容（§4）。
- 未驗證：`pybridge/cudaweb.py` 與 Python 測試的依賴（未讀）。
- 未做：未跑 `scripts/run-core-tests.js`、未跑 `embed-code-ui.js`、未跑 `web-lazy-check.js`（本輪只產出文件與分析，不驗證產品程式）。
- 未做：OpenCL 與 cudaweb 三份 `HANDOFF`／`DESIGN` 文件只確認存在，未讀最新內容。

---

## 7. 章節索引（現有分散文件，全部確認存在）

| 文件 | 位置 | 與本套件的關係 |
|---|---|---|
| `DESIGN.webgpu-cuda.md` | 根目錄 | 基礎層與運算層的總設計（注意：**不在 docs/**，原任務列為 docs/，已更正） |
| `DESIGN.pyopencl.md` | 根目錄 | OpenCL 前端 |
| `DESIGN.core-ir.md` | 根目錄 | KIR（核心中間表示） |
| `HANDOFF.llc-opencl.md` | 根目錄 | OpenCL／llc 交接 |
| `docs/DESIGN.cudaweb-dispatch-fusion.md` | docs | 運算層的派發融合 |
| `docs/DESIGN.cudaweb-hetero.md`、`docs/DESIGN.cudaweb-hetero-data-parallel.md` | docs | 運算層的 CPU／GPU 分流 |
| `docs/DESIGN.cudaweb-matmul.md` | docs | 運算層 matmul |
| `docs/TARGET.cudaweb-cublas.md` | docs | 基礎層 kernel_gen 的目標 |
| `docs/INVENTORY.cudaweb-entries.md`、`docs/INVENTORY.cudaweb-training.md` | docs | 客戶層清單 |
| `docs/PLAN.cudaweb-training-phases.md` | docs | 客戶層（訓練）分階段計畫 |
| `docs/HANDOFF.cudaweb-*.md`、`docs/CHECKLIST.cudaweb-*.md` | docs | 各子層交接（引用 gpu 路徑很多） |

---

## 8. 後續

- 搬移依 [DESIGN.gpgpu.move-plan.md](DESIGN.gpgpu.move-plan.md) 分步進行。第一步（只加清單與檢查，不搬檔）可以獨立做。
- 違規清理（§3.2）是產品程式變更，應各自成為一步，有自己的測試。
- 本文不做發布、推送或合併。

---

## 9. 授權與來源（已決定：MIT）

**決定**：gpgpu 以 MIT 授權，與目前 repo 相同（使用者決定，2026-11-29，由管理者轉達）。本節只列事實與缺口，不做法律判斷。

### 9.1 已查實的授權事實

| 項目 | 位置 | 實測內容 |
|---|---|---|
| 根目錄授權檔 | `LICENSE`（repo 根） | MIT License，`Copyright (c) 2026 IceCold Sunneo` |
| desktop-app 授權檔 | `desktop-app/LICENSE` | 與根目錄 `LICENSE` 內容相同（`cmp` 一致） |
| 套件授權欄位 | `desktop-app/package.json` | `"license": "MIT"`；`files` 含 `LICENSE`、`THIRD-PARTY-NOTICES.md` |
| 根目錄 package.json | repo 根 | 不存在（以 `ls` 與 grep 確認） |
| 第三方聲明 | `desktop-app/THIRD-PARTY-NOTICES.md` | 聲明 MIT 只涵蓋本專案自己的原始碼與文件；列出隨原始碼的 vendor、建置相依、執行時網路載入的元件（見 §9.3） |
| 版本 | `desktop-app/package.json` | `"version": "1.1.0"`（桌面版）；gpgpu 目前**沒有**自己的版本號（gpu 資料夾無 package.json） |

### 9.2 gpgpu 與 studio 範圍的缺口（實測）

1. **沒有 vendor 目錄**：`renderer/src/gpu/`、`renderer/src/studio/` 內沒有 vendor 資料夾（第三方程式碼若有，要另查）。
2. **逐檔授權標示稀少**：在 gpu 的 225 個 `.js`／`.py` 中，前 8 行含 copyright、license、MIT、Apache、BSD、GPL 等字樣者只有 12 個；studio 182 個中 10 個。命中的內容多數是功能描述（例如 studio 的 `clean_core.js` 第 155–159 行的 `licensePolicy` 是「資料授權政策」功能，不是著作權聲明）。**逐檔的來源與授權未查**。
3. **資料與 fixture 來源未標示**（未驗證來源與授權）：
   - studio：`fixtures/p2_m1_tokenizer.json`、`fixtures/p2_m1_shard.jsonl`、`fixtures/p2_pack_expected.json`、`fixtures/full_param_parity_*.json`、`llm_scratch_sft_zh.jsonl`、`llm_scratch_builtin_zh.txt`。
   - gpu：`profile_priors.json`（效能先驗資料）、`examples/` 內的範例（含 `custom_kernel_templates.js`、`cudaweb_demo.py` 等）。
   - studio 的 `DESIGN.offline-training-studio.md` §9.1 記載：`builtin-training/` 目錄**還沒有任何提交**，「授權欄位的檢查尚未接上」（§7.1）。
4. **執行時載入的模型**：studio 訓練用的基底模型（例如 Qwen3 系列）不在 repo 內。`THIRD-PARTY-NOTICES.md` 中 `Qwen` 字樣出現 **0 次**，即該檔沒有列 Qwen3 的授權。**Qwen3 的授權本輪未查**。
5. **外部移植來源未查**：gpu 與 studio 內是否有從外部專案移植的程式（例如 SPIR-V 表、wasm 相關）未逐檔核對（未驗證）。
6. **Python 相依未查**：`lora-train/requirements.txt`（studio 的 cpu-py 路徑）與各 `.py` 的 import 套件授權未查（未驗證）。

### 9.3 第三方聲明中與 gpgpu／studio 有關的條目（照抄事實）

- `THIRD-PARTY-NOTICES.md` 第 17–42 行列出：Electron（MIT）、electron-builder（MIT）、terser（BSD-2-Clause，建置相依）、wasi-sh 契約測試（ISC，隨原始碼在 `renderer/src/terminal/vendor/`）、**busybox（wasm 版，GPL-2.0）**、kokoro-js 與 Kokoro-82M（Apache-2.0）、MOSS-TTS 系列模型（授權未在本輪查）、transformers.js（Apache-2.0）、Whisper 模型（MIT）等。
- **busybox（GPL-2.0）不在 gpgpu 或 studio 的範圍內**，但若兩個產品被打包在同一個發行物中，該條目需要一起處理（事實）。
- JSZip（MIT 或 GPL-3.0，擇一）出現在聲明中；是否被 studio 的 `.fatrain`（zip）匯出使用，**未驗證**。

### 9.4 需要使用者決定的授權問題

見 §13 第 4 項。

---

## 10. 產品邊界：gpgpu（底層套件）

### 10.1 公開 API（對外承諾）與內部模組

**公開入口（草案，尚未建立）**：`gpgpu/index.js`，再依子路徑 export，只列下列模組。已讀 `module.exports` 確認的項目標示 ✔；UMD 工廠的匯出未逐一讀取者標示「待讀」。

| 群組 | 公開模組（草案） | 已確認的匯出 |
|---|---|---|
| 裝置與管線 | `gpu_core`（WGSL 固定運算層）、`gpu_pool`、`gpu_async_queue`、`gpu_mem`（記憶體上限） | `gpu_pool`：`createPool, poolFor, pipelineFor, bucketOf, DEFAULT_CAP_BYTES` ✔；`gpu_async_queue`：`createGpuQueue, QueueFullError` ✔；`gpu_core`、`gpu_mem`：UMD 工廠，待讀 |
| 裝置選擇與核函式 | `device_pick`、`kernel_select` | `device_pick`：`decide, cpuBench, gpuBench, probe, FEATURES, MIN_GFLOPS, CPU_FACTOR` ✔；`kernel_select`：`DEFAULT_CAPS, probeCaps, tierOf, pickVariant, VARIANTS, meets, capsHash, shapeBucket, cacheKey, pickWithCache, medianOf, chooseWinner, raceVariants, createWinnerCache, defaultStorage, WINNER_KEY` ✔ |
| 運算（ops） | `nn_ops`、`mm_ops`、`conv_ops`、`fused_ops`、`attn_ops`、`cpu_gemm`、`cpu_share`、`hetero_split` | `nn_ops`：`rmsnorm, softmax, silu, rope, adamw, createBatch, runWgsl, getDevice, nnBackendInfo, requestExclusiveGpu, …` ✔；`mm_ops`：`matmul, matmulRef, matmulInt, plan, pickMatmulKernel, setMatmulCaps, raceMatmul, initMatmulTuning, setOffloadCrossover` ✔；`conv_ops`：`conv1d, conv2d, convT2d, convInt1d` ✔；`cpu_gemm`：`gemmPacked, gemmNaive, gemmWithOptions, …` ✔；`cpu_share`：`createCpuShare, cpuRowsRef, getShared, cpuPathFor` ✔；`attn_ops`、`fused_ops`、`hetero_split`：待讀 |
| cudaweb 前端 | `cudaweb_runtime`（`createRuntime(o)`，`rt.matmul`、`rt.matmulMany`） | ✔（見 §2.4）。**依賴 `train_fused` 違規，S2a 前不能公開** |
| OpenCL 前端 | `cl_icd`（ICD 入口，UMD `FaClIcd`） | UMD 工廠；KIR 與 SPIR-V 內部模組是否公開，**需要使用者決定**（見 §13 第 2 項） |

**內部（不公開）**：`gpu_fakes`（測試替身）、`kir_conformance_cases`（測試案例）、`profile_priors`（資料）、`kir_host_hooks`（主機掛鉤）、`gpu_preload`（Pyodide 準備）、`cl_host_stdio`、`cl_host_page`（宿主膠水）、`nr_gen_params`（node 轉接）、`mp_core`（排程，待決定是否公開）、`bench_*`、`cpu_gemm_bench`、`cpu_gemm_multi_bench`、`cpu_gemm_race_run`、`node_eval`（工具）。

### 10.2 不得依賴宿主的規則

gpgpu 的產品程式（非測試、非工具）**不得**依賴：

1. offline-training-studio（`renderer/src/studio/`）任何檔案；
2. `floating-assistant.js` 或其嵌入產物；
3. 桌面版主行程（`main.js`、`main-ext.js`、`preload.js`、`nr-*.js`）與 `electron`；
4. 嵌入腳本的全域名稱（`FA_*`），與 `scripts/embed-code-ui.js` 的清單順序；
5. repo 根目錄的檔案（例如 `nr-gen-params.js`）。

允許的依賴：瀏覽器或 Node 的平台 API（`navigator.gpu`、`process`、`fs` 等），但必須集中在「平台轉接層」，不得散在核心。

### 10.3 現況的宿主依賴（實測，用 `scripts/gpgpu-deps.js` 的 `hostRefs` 與 require 掃描）

掃描範圍：gpu 資料夾頂層 `.js`。`hostRefs` 只看程式行、不看註解行。

**A. 違反「不得依賴宿主」的邊（必須切斷）**

| 位置 | 依賴對象 | 性質 | 處理方向 |
|---|---|---|---|
| `full_param_step_device.js:352` | `../studio/llm_full_data.js`（`require`） | gpu → studio，**方向反了**，而且是正式程式 | 把 `full_param_step_device` 與 `train_*` 移到 studio（訓練屬於應用），或改為注入資料來源 |
| `nr_gen_params.js` | `../../../nr-gen-params.js`（repo 根，`require`） | gpu → 桌面版根目錄 | 讓根目錄檔案改指向 gpgpu，或把 `nr_gen_params` 留在宿主 |
| `cl_host_stdio.js` | `process.stdin`、`process.stdout`、`process.exit`、`process.env.FA_CL_*`（`FA_CL_CACHE_FILE`、`FA_CL_NO_IL_FRONTEND`、`FA_CL_DRIVERS`） | Node 行程宿主 + 宿主環境變數 | 移到 `tools/host-adapter`，核心改由參數傳入 |
| `cl_host_page.js` | 瀏覽器全域 ＋ 嵌入全域（`embed-global` 類，程式行 1 行命中） | 頁面宿主 | 留在宿主膠水層；行內容未逐行核對 |

**B. 平台依賴（核心中出現，應集中到平台轉接層）**

| 檔案 | 命中類別（程式行） |
|---|---|
| `device_pick.js` | browser-global |
| `gpu_core.js` | browser-global |
| `nn_ops.js` | browser-global |
| `cpu_share.js` | browser-global |
| `kir_host_hooks.js` | browser-global |
| `cpu_gemm_rows.js` | browser-global ＋ node-builtin |

**C. 工具與宿主行程（可保留在 `tools/`）**：`cpu_gemm_bench.js`、`cpu_gemm_multi_bench.js`、`cpu_gemm_race_run.js`（`node-builtin`：`process.hrtime`、`process.exit`、`os`）。

**D. 測試中的宿主依賴（搬移時要改寫或移到 studio）**
- 引用 studio：`gpu_core.test.js:628`（`../studio/backend_core.js`）、`layer_batch_test.js`、`nn_ops_test.js`、`train_fused_test.js`、`train_head_test.js`、`train_step_test.js`（`../studio/lora_ref_train.js`），以及 `full_param_readloss_test.js`（`../studio/llm_full_data.js`）。
- 提到 `floating-assistant` 的程式行：`bench_wiring.test.js`、`device_lost_chunk_test.js`、`gpu_preload_test.js`、`qwen_gpu_gate.test.js`、`qwen_gpu_lifecycle.test.js`（5 檔）。

**E. 未達成 UMD 全域（見 §3.4）**：`FaNnOps`、`FaInferOps`、`FaMatmulNBitsRef`、`FaNrGenParams`、`FaKernelSelect`（由嵌入腳本提供）等。這些是「宿主（嵌入順序）依賴」，要改成注入或 `require`。

---

## 11. 產品邊界：offline-training-studio（應用產品）

本章只補充，不重複 `DESIGN.offline-training-studio.md` 的內容。既有章節：§2 整體架構（三層：瀏覽器工作室視窗、頁內宿主、桌面版主行程）、§3 資產與儲存、§4 後端與選擇規則、§9 發布與熱更新流程、§10 驗證現況表、§11 已知限制。本章與那些章節的關係見 §11.6。

### 11.1 依賴方向

`offline-training-studio` → `gpgpu`（只能經公開 API）。`gpgpu` 不知道 studio 存在。宿主（`floating-assistant.js`、桌面版主行程）同時嵌入兩者。

### 11.2 studio 直接碰 gpgpu 內部的點（實測：`analyzeStudio`，`scripts/gpgpu-deps.js`）

studio 的 173 個 `.js` 中，`require('../gpu/…')` 的邊都來自下列位置（`missing` 為 0，即全部目標存在）：

| 位置 | 內部模組 | 種類 | 是否正式程式 | 改為公開 API 的方向 |
|---|---|---|---|---|
| `backend_cudaweb.js:11`（`D()` 內） | `nn_ops.js`（`NN`） | `require` ＋ 物件注入（`NN:`） | 是 | `gpgpu.ops.nn`（注入，不直接 require） |
| `backend_cudaweb.js:11` | `train_step_device.js`（`TS`） | `require` ＋ 注入（`TS:`） | 是 | 此模組屬於訓練，建議移到 studio（§13 第 5 項） |
| `studio_host.js` | `cudaweb_runtime.js`（UMD `FaCudawebRuntime`） | 讀取全域 | 是（主行程端） | `gpgpu.cudaweb.createRuntime` 由宿主注入 |
| `backend_cudaweb_devicestep_test.js` | `gpu_fakes.js`、`mm_ops.js`、`cudaweb_runtime.js`、`nn_ops.js`（含注入 `nn:` `mm:`） | `require` ＋ 注入 | 測試 | 改用 gpgpu 測試套件（test kit）的替身 |
| `backend_cudaweb_test.js` | `gpu_core.js`、`gpu_fakes.js` | `require` | 測試 | 同上 |
| `lora_ref_train_async_test.js` | `gpu_core.js`、`gpu_fakes.js`、`nn_ops.js` | `require` | 測試 | 同上 |
| `rope_convention_test.js` | `gpu_core.js`、`gpu_fakes.js`、`nn_ops.js` | `require` | 測試 | 同上 |

**結論（事實）**：studio 的正式程式只直接碰 3 個 gpu 模組（`nn_ops`、`train_step_device`、`cudaweb_runtime` 透過全域）。其餘是測試。**嵌入層的依賴更多**（§11.4）。

### 11.3 studio → 宿主的依賴（實測＋讀既有文件）

**A. 桌面版主行程（`main-ext.js`，實測）**
- `main-ext.js` 第 2304–2326 行：`loadStudioHost` 把 `studio_host.js` 寫到 `<userData>/studio-host/`，以 `mod.createStudioHost({ fs, path, os, cp, hostDir, loraDir, … })` **注入宿主 API**（這是好的做法，studio 主機端已經經由注入拿到 fs、cp）。
- 原生信箱：`op.indexOf("studio_") === 0` 時交給 `handleStudio`（第 2326 行）；另有 `studio_reload`（第 2320 行）、`studio_dispose`（第 2310、2315 行）。
- `preload.js`：實測 `studio` 字樣 **0 次**；`main.js`：0 次。即**沒有 studio 專用的 preload 橋接**，依既有文件（`DESIGN.offline-training-studio.md` §2、§9.3）不改 preload 與 `main.js`。

**B. 工作室視窗與頁內宿主（瀏覽器）**
- 沙盒 iframe、`mock.local` 假伺服器、`postMessage`（`DESIGN.offline-training-studio.md` §2 圖）。
- 網頁版儲存：IndexedDB（`swap_store.js`，`fa-train-swap`、`fa-train-ckpt`，既有文件 §2）。

**C. 嵌入（`scripts/embed-code-ui.js`，實測）**
- 第 717–760 行：studio 的嵌入區塊：`FA_STUDIO_VIEWER_HTML`（第 750 行）、`FA_STUDIO_LAYOUT_SRC`、`FA_STUDIO_HOST_FILES`（第 739–743 行，`HOST` 清單含 `backend_core`、`bench_core`、`backend_cudaweb`、`checkpoint_core`、`studio_config_core`、`llm_export_core` 等）、`FA_STUDIO_SEED_COUNTS` 與 `FA_STUDIO_LORA_DATA`（第 727 行）、`FA_WEBTRAIN_WORKER_SRC`（第 729 行，`onnx_patch_core`、`lora_merge_core`、`lora_web_core`）。
- 第 100–105 行：`FA_LLMFULL_GPU_SRC` 是 gpu 的一段嵌入（第 102 行回傳 `{ nn: req('nn_ops'), fps: … }`，第 105 行寫入常數；第 81 行註解說注入點在 `llm_full_run.js`）。**消費端在 `floating-assistant.js`**（未逐行核對）。
- **重複嵌入（實測）**：`nn_ops` 同時出現在 5 個 MODS 清單（第 100、111、124、260、274 行），`gpu_pool` 出現在 3 個（第 100、111、124 行）。即同一份 gpu 原始碼被複製進多個嵌入 payload。這會讓 gpgpu 強化時要改好幾處，也讓版本不一致的風險變大。

**D. 研究用 Python 子行程（實測：studio 的 `.py` 與 `child_process`）**
- 子行程：`lora-train/train_lora.py`（cpu-py，既有文件 §2）、`llm_full_cpu.py`、`llm_scratch.py`、`a2n_train.py`、`music_train.py`、`hetero_ref.py`、`hetero_cpu_grad.py`。
- studio 的 node 內建直接使用（`require('child_process')` 等，程式行命中）：`a2n_train_core.js`（4 行）、`backend_cpu_py.js`（5 行）、`hetero_cpu_py.js`（4 行）、`llm_scratch_core.js`（4 行）、`music_train_core.js`（4 行）、`studio_host.js`（1 行）。**這 5 個核心模組直接 `require` Node 內建，不是經注入**（逐行用途未核對）。

**E. 原生推論**：`nr-engine.js`（onnxruntime-node，執行包 `native-runtime/<版本>`，既有文件 §2）屬於桌面版主行程。

**F. 宿主字樣出現在 studio 的程式行**：`builtin_assets_core.js`（2 行）、`domain_demo_core.js`（1 行）、`storage_core.js`（1 行）。行內容未逐行核對，**未驗證是否為耦合還是註解以外的字串**。

### 11.4 獨立發布時要抽成介面的項目（草案，名稱待定）

| 介面（草案） | 現況（實測） | 實作由誰提供 |
|---|---|---|
| `DataSource`（資料來源：讀取資料集、游標） | studio 的讀取器（`p2_pretrain_data.js`、`jsonl_stream_core.js`、`source_input_core.js`、`ingest_core.js`）的檔案來源未逐一核對（未驗證） | 桌面版：檔案系統；網頁版：使用者選取的檔案；測試：記憶體 |
| `FileStore`（檔案與儲存位置） | 桌面版經 `studio_host` 注入 `fs` 與 `hostDir`；網頁版用 IndexedDB | 各宿主 |
| `ProcessRunner`（子行程與 Python） | `cp` 經注入到 `studio_host`；5 個核心模組直接 `require('child_process')` 等 | 桌面版；網頁版不提供（既有 §4.5 的降級路徑） |
| `ComputeDevice`（GPU 執行環境） | `nn_ops.getDevice`、`cudaweb_runtime`（以注入的 `o.nn`、`o.mm`） | gpgpu 公開 API 提供，studio 只接收 |
| `ModelHost`（基底模型載入與原生推論） | `nr-engine.js`（桌面版）、transformers.js 與 ORT-web（網頁版） | 宿主 |
| `ViewerBridge`（工作室 UI ↔ 主機） | `postMessage` 與 `mock.local` | studio 自己提供，宿主掛載 iframe |

### 11.5 studio 內部哪些模組應留在 studio、哪些應進 gpgpu

- **應留在 studio**：資產、資料、評量、老師迴圈、版面、LoRA 管理、流程、匯出（既有文件 §3–§8）。
- **目前在 gpu 資料夾、建議移到 studio**：`train_fused`、`train_step_device`、`full_param_fused`、`full_param_step_device`（訓練步；`full_param_step_device` 直接依賴 studio，§10.3-A）。**這是架構決定，列為 §13 第 5 項**。
- **應留在 gpgpu**：運算、裝置、核函式選擇、KIR、OpenCL、cudaweb 執行期。

### 11.6 與既有設計文件的關係（不重複，掛成章節）

| 既有章節（`DESIGN.offline-training-studio.md`） | 本文對應 |
|---|---|
| §2 整體架構 | §11.3 宿主依賴的圖來源 |
| §4 後端與選擇規則（§4.3 後端介面 `backend_core.js`） | §11.4 `ComputeDevice` 的上界 |
| §9.3 熱更新、§9.4 版本與相容 | §12 版本相容規則（gpgpu 版本範圍） |
| §10 驗證現況表、§11 已知限制 | §14 品質閘門（studio 部分） |

`DESIGN.TODO.offline-training-studio.md` §12「已核對的接口位置（`renderer/src/floating-assistant.js`，行號僅供定位）」是既有的行號清單；本文不重抄。搬移後那一節的行號會失效，要更新（§12 版本規則的一部分）。

---

## 12. 兩個產品的相依、版本相容、嵌入與發布路徑

### 12.1 相依方向（單向）

```
宿主（floating-assistant.js、桌面版 main-ext.js／studio_host.js）
   ├─> offline-training-studio ──> gpgpu（只經公開入口）
   └─> gpgpu（嵌入：核心與運算，給 studio 與其他消費者）
```

禁止：gpgpu → studio；gpgpu → 宿主；studio → gpgpu 的內部子路徑（例如 `gpgpu/core/gpu_pool.js`）。

### 12.2 版本與相容規則（草案）

- gpgpu 有自己的語意化版本（semver），版本號放在 `gpgpu/package.json`，**目前不存在**。
- gpgpu 匯出 `API_VERSION` 常數（草案）；studio 宣告所需範圍：`"gpgpu": "^0.1.0"`（草案）。
- 規則：公開 API 的刪除或改簽名＝主版本或次版本升級並寫入 CHANGELOG；studio 的測試要跑「宣告範圍內的最低版本」與「最新版本」兩組。
- 內部模組不在相容承諾內。
- 嵌入的 payload 必須在同一次建置中一起產生（避免版本不一致；§11.3-C 的重複嵌入是現況的風險）。

### 12.3 FloatingAssistant 怎麼同時嵌入兩者（草案）

現況：`scripts/embed-code-ui.js` 為每個消費者各組一份 MODS 清單（§11.3-C），gpu 模組被複製進多份 payload。

草案：
1. gpgpu 只產生一份 bundle（以公開入口為界），命名空間為單一全域（例如 `FaGpgpu`，草案），取代散落的 `FaXxx`（§3.4 的未解析全域就是這個問題）。
2. studio 的 payload 只接收 `FaGpgpu` 的句柄，不直接讀內部模組。
3. 載入順序：gpgpu bundle → studio payload → 宿主。順序寫在嵌入腳本中並由測試檢查。
4. web-lazy 分塊：studio 與 gpgpu 各自成塊；`build-web-lazy.js` 依 `floating-assistant.js` 區塊標記切分（§4），需要重新核對標記（未驗證）。

### 12.4 發布路徑的選項（使用者決定，見 §13 第 1 項）

| 選項 | 說明 | 取捨（事實） |
|---|---|---|
| A. 同一 repo，獨立目錄，隨 FloatingAssistant 熱更新 | `renderer/src/gpgpu/`、`renderer/src/studio/` 維持在 desktop-app 內 | 與現況一致；既有的 `scripts/publish.sh` 熱更新流程不變；但獨立發布（給 repo 外的使用者）做不到 |
| B. 同一 repo，獨立子目錄與獨立版本標籤 | 每個產品自己的 `package.json`、CHANGELOG、標籤（例如 `gpgpu-v0.1.0`） | 可單獨版本化；需要另寫發布腳本，且熱更新只能送 studio 與 FloatingAssistant 的程式 |
| C. 獨立 repo | 用 subtree 或過濾歷史抽出 | 完全獨立；歷史與授權檔要重新整理；與 FloatingAssistant 的嵌入改為相依套件，嵌入流程要重寫 |

## 13. 決定事項（2026-11-29，使用者已回答）

| 項 | 決定 | 落實位置 |
|---|---|---|
| 1. 發布路徑 | gpgpu 發布到 `https://github.com/sunneo/js-gpgpu`，本機建立於 `D:\Downloads\js-gpgpu`；studio 發布到 `https://github.com/sunneo/js-offline-training-studio`，本機 `D:\Downloads\js-offline-training-studio`。**兩個獨立 repo**（即 §12.4 的選項 C） | 本機骨架已建（2026-11-29，只本機提交，未設遠端推送、未在 GitHub 建立） |
| 2. OpenCL 與 KIR | 公開介面，與 gpgpu 放同一個 repo（`js-gpgpu`） | move-plan §9.1 的 `opencl/`、`core/` |
| 3. 發布節奏與版本 | 有更新就發布；版本從 `1.0.0` 開始（兩個 repo 都是 1.0.0） | 兩個 package.json |
| 4. 授權 | 兩個 repo 各放一份 MIT LICENSE（著作權人 `sunneo`，年份 2026，沿用現有 LICENSE 的寫法）；Qwen3 與 busybox 作為 js-gpgpu 的「延伸環境」（`extensions/qwen3/`、`extensions/busybox/`，獨立資料夾，之後有需要再切出）；THIRD-PARTY-NOTICES 隨之搬移並補上 Qwen3 | 骨架已寫；Qwen3 的授權**未查證**，THIRD-PARTY 寫「未查證，待補」，不填未驗證的授權名稱 |
| 5. Training Studio | MIT；訓練相關程式歸 studio，gpgpu 不含訓練；`full_param_step_device` 依賴 studio 的違規藉此消除 | §11 與 move-plan §9.5（見下方「已採用的解讀」） |
| 6. studio 的 Node 與 Python | 一律改成注入（host 注入 fs、cp、os 等，不在核心直接 `require`） | 搬移後的 studio 驗收項（move-plan 第一窗口的步驟） |
| 7. 網頁版 | 獨立 studio 保留網頁版 | studio 的 `web/` 目錄（move-plan §9.1） |

### 已採用的解讀（請使用者確認）

1. **「兩個產品放一個 license」**：解讀為「兩個 repo 各放一份相同的 MIT LICENSE」。若使用者的意思是別的（例如只在一個 repo 放授權、另一個引用），需要再決定。
2. **「訓練相關程式歸 studio」**：解讀為 `train_fused`、`train_step_device`、`full_param_fused`、`full_param_step_device`、`llm_full_*` 歸 studio，gpgpu 不含訓練程式。這會消除 `full_param_step_device` → `studio/llm_full_data.js` 的違規（方向反了）。`llm_*` 中的**模型**（`llm_arch`、`llm_skeleton*`、`llm_q8_onnx`）與 `qwen_*`、`whisper_*`、`moss_*`、`midi_*`、`onnx_*` 不在此列，它們的歸屬仍未決定（見 move-plan §9.5）。
3. **Qwen3 與 busybox 的「延伸環境」**：解讀為放在 js-gpgpu 的 `extensions/` 下，不進核心，也不進 studio。
4. **「有更新就發布」**：解讀為每次有變更都發布新版本，版本號依語意化版本遞增；不是固定節奏。

### 原提問（保留紀錄，決定見上表）

1. **發布路徑**：A、B、C 哪一個（§12.4）。
2. **OpenCL 與 KIR 是否公開**：`kir*`、`spv_*`、`clc_*` 是否屬於公開 API，還是只公開 ICD（§10.1）。
3. **對外發布的時點與對象**：是否要公開發布、發布到哪裡、版本從 0.1.0 起算或沿用桌面版版本（§12.2 的草案）。
4. **授權的細節**（授權本身已決定為 MIT）：
   - 著作權聲明的持有人名稱是否沿用 `IceCold Sunneo`（根目錄 `LICENSE` 現況）；
   - 獨立產品的 `LICENSE` 與 `THIRD-PARTY` 是否各一份；
   - §9.2 缺口：模型與資料（fixtures、`llm_scratch_*`、`profile_priors.json`）的來源與授權是否要逐一查證後才公開；
   - Qwen3 等執行時載入模型的授權（§9.2-4）是否要在 `THIRD-PARTY` 補列；
   - GPL-2.0 的 busybox 若與 studio 一起打包，要不要處理（§9.3）。
5. **訓練模組的歸屬**：`train_fused`、`train_step_device`、`full_param_*` 是否移到 studio（§11.5）。
6. **studio 的 Python 與 Node 內建直接使用**：是否要求全部經注入（§11.3-D）。
7. **網頁版的 studio 功能範圍**：獨立產品是否保留網頁版（影響 §11.4 的 `ProcessRunner` 與 `FileStore` 的網頁實作）。

## 14. 使用者向說明與開發者文件（規劃）

### 14.1 使用者向（對外文件）：內容規劃

- **它能做什麼**：矩陣乘、卷積、注意力、正規化、融合運算等；由 `gpu_core` 的 WGSL 固定運算層與 `mm_ops`、`conv_ops`、`nn_ops` 等提供（已讀 exports，§10.1）。
- **支援的後端與前端**（現況，依既有文件）：
  - WebGPU：`gpu_core`（T1 WGSL）、`mm_ops`、`attn_ops`（既有文件 `DESIGN.webgpu-cuda.md`）。
  - WebGL2：`gpu_core`（T3）、`kir_webgl2.js`。
  - OpenCL：`cl_icd`、`clc_js`、`clc_spv`、`spv_*`，經 KIR 執行（既有文件 `DESIGN.pyopencl.md`）。
  - cudaweb：`cudaweb_runtime`、`cudnn_subset`（既有文件 `docs/DESIGN.cudaweb-*.md`）。
  - CPU：`cpu_gemm`（JS 與 wasm）、`cpu_share`（與 GPU 分流）。
- **已驗證與未驗證的範圍**：不得用本文的數字；要引用各既有文件的「實測狀態」欄位，並逐項標示（例如 `DESIGN.offline-training-studio.md` 的 §10 驗證現況表）。**本輪未做任何實測**，使用者向文件在實測前不寫效能數字（不外推）。
- **不支援的事**：以既有文件為準；本輪未列舉，須先讀各既有文件後補寫。

### 14.2 開發者文件目錄（草案）

```
gpgpu/docs/
  README.md          安裝、最小範例、支援矩陣
  API.md             公開 API 清單與版本規則（由 §10.1 展開）
  BACKENDS.md        WebGPU／WebGL2／OpenCL／cudaweb／CPU 的選擇規則與退路
  KERNELS.md         核函式產生（kernel_gen、kir）與變體競速（variant_race、kernel_select）
  TESTING.md         測試入口與閘門（§14.3）
  BENCH.md           bench 與 examples 的用法
  CHANGELOG.md       版本變更記錄（與 gpgpu/package.json 同步）
  adr/               重要決定（例如宿主依賴的切斷方式）
```

既有文件（`DESIGN.webgpu-cuda.md`、`DESIGN.pyopencl.md`、`DESIGN.core-ir.md`、`docs/DESIGN.cudaweb-*.md`）保留在原處，由 `README.md` 連結，不搬內容。

## 15. 品質閘門（獨立產品最低集合）：事實與缺口

### 15.1 現有測試集合的事實

- gpu 資料夾：`*_test.js` 與 `*.test.js` 共 116 個（§1）；另有 Python 測試 3 個（`cudaweb_py_test.py`、`fa_gpu_py_test.py`、`mp_shim_py_test.py`）；`async_overlap_fake_bench.py` 是 bench，不算測試。
- 進入 `scripts/run-core-tests.js` 的 gpu 測試行：32 行（§3.5，已確認有 32 行含 gpu 路徑，未逐一對照是否涵蓋 116 檔）。
- 評估頁（`scripts/eval/`）：`*_check.html` 共 **57** 個（實測），例如 `mm_shape_check.html`、`conv_im2col_check.html`、`attn_e2e_check.html`、`nbits_splitk_check.html`、`q8mm_splitk_check.html`。這些是瀏覽器端的對拍頁，**需要真瀏覽器執行，本輪未執行**。
- 對拍（accuracy）：`cpu_gemm_accuracy_test.js`、`cpu_gemm_race_test.js`；核函式一致性：`kir_conformance_test.js`（`kir_conformance_cases.js`）。

### 15.2 獨立產品需要、但目前缺的項目（事實）

1. **不靠宿主的獨立測試入口**：目前測試透過 `run-core-tests.js`（桌面版共用）執行；沒有 gpgpu 自己的入口。
2. **瀏覽器實跑的閘門**：node 測試不經過全域；S2b（UMD → 注入）的盲點需要瀏覽器實跑（見 move-plan §4）。目前沒有自動化的瀏覽器閘門（既有的是手動評估頁）。
3. **公開 API 的表面測試**：沒有檢查「公開入口匯出的名稱不變」的測試（`API_VERSION` 與 CHANGELOG 不存在）。
4. **依賴方向的閘門**：`gpgpu-deps.test.js` 只量 13 條違規，且是**記錄**而非強制；S1 的棘輪（違規不得增加）尚未實作。
5. **宿主依賴的閘門**：沒有「gpgpu 產品程式不得 require studio／宿主」的自動檢查（§10.2 的規則目前只靠文件）。
6. **examples 可跑性**：`examples/` 內的檔案沒有測試（未驗證是否可跑；Python 範例依賴 CUDA、CuPy、Numba 等，本機未驗證）。
7. **效能基準**：bench 檔存在（§10.1），但本輪未執行，**沒有任何效能數字可以當作閘門門檻**（不外推）。

### 15.3 最低閘門集合（草案，需要管理者確認）

| 閘門 | 內容 | 狀態 |
|---|---|---|
| G1 依賴方向 | `analyze()` 違規數 ＝ 0（棘輪期間不得增加） | 量測已有；強制未有（S1） |
| G2 宿主隔離 | §10.2 的五條規則的自動檢查 | 未有 |
| G3 公開 API 表面 | 入口匯出名稱與 `API_VERSION` 比對 | 未有 |
| G4 單元與對拍 | gpgpu 自己的 node 測試，含 `cpu_gemm_accuracy_test`、`kir_conformance_test` | 有（需拆出來自成入口） |
| G5 瀏覽器實跑 | 至少一個 WebGPU 或 WebGL2 路徑在真瀏覽器載入嵌入 payload | 未有自動化；手動評估頁有 57 個 |
| G6 studio 整合 | studio 只經公開 API 的測試（studio 91 個測試檔，其中與 gpu 相關的見 §11.2） | 部分有 |
| G7 嵌入一致性 | 嵌入後的 `FaGpgpu` bundle 與獨立 bundle 的模組清單相同 | 未有（現況有重複嵌入，§11.3-C） |

## 16. 本輪不做的事

- 不搬移、不改名、不改產品檔（renderer、scripts 內的既有檔案）。
- 不發布、不推送、不合併。
- 不決定授權細節、發布路徑、公開範圍（§13）。
- 不寫效能數字。
