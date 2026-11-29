# Qwen3（0.6B，ONNX）— 指標

本目錄不含模型權重。Qwen3 是**執行時才從網路載入**的資產，不是缺件。

| 項目 | 內容 |
|---|---|
| 模型 repo | `onnx-community/Qwen3-0.6B-ONNX` |
| 版本（revision） | `main`（**未釘 commit**，這是已知風險） |
| 權重檔 | `onnx/model_quantized.onnx`，約 617,687,575 bytes |
| 權重 sha256 | **未填**：程式中為占位字串 `__MODEL_SHA__`，尚未核對 |
| tokenizer | `tokenizer.json`，約 9,117,040 bytes，sha256 `e7a95fce95bf5b0946d0ddb3f9d7caa030b7e850bbe92b0edb26bcf563e9f3d5` |
| 下載基底 | `https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/resolve/main/` |
| 本機目錄 | `qwen3-0.6b-q8`（userData 底下） |
| 載入程式碼 | `desktop-app/native-slot-model.js` 第 8–16 行（資產表與基底網址） |

證據來源：`desktop-app/native-slot-model.js` 第 8–16 行。

## 注意
- revision 為 `main`，遠端更新會改變內容；應改釘到具體 commit。
- 權重 sha256 仍是占位字串，等於目前沒有完整性檢查；需下載後計算、填入、並在程式中比對。
