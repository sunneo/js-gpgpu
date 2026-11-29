# Qwen3（0.6B，ONNX）— 指標

本目錄不含模型權重。Qwen3 是**執行時才從網路載入**的資產，不是缺件。

| 項目 | 內容 |
|---|---|
| 模型 repo | `onnx-community/Qwen3-0.6B-ONNX` |
| 版本（revision） | 下載時 `main` 對應 commit `79346d370dfae34801d26993fda9ae2372900fd0`（2026-11-29 查得；程式仍用 `main`，建議改釘此 commit） |
| 權重檔 | `onnx/model_quantized.onnx`，約 617,687,575 bytes |
| 權重 sha256 | `ccf8734e59fdf7475b2dc0c117005e267a3a08342c1d951e0a79f0bce57bf62a`（2026-11-29 使用者同意後在上列 commit 下載計算；大小 617,687,575 bytes 與伺服器標頭一致；檔頭為 ONNX 序列化格式）。程式中仍是占位字串 `__MODEL_SHA__`，尚未改成比對 |
| tokenizer 核對 | 下載後重算 sha256 與本檔記載值一致；JSON 可解析，BPE，詞彙 151,643 |
| tokenizer | `tokenizer.json`，約 9,117,040 bytes，sha256 `e7a95fce95bf5b0946d0ddb3f9d7caa030b7e850bbe92b0edb26bcf563e9f3d5` |
| 下載基底 | `https://huggingface.co/onnx-community/Qwen3-0.6B-ONNX/resolve/main/` |
| 本機目錄 | `qwen3-0.6b-q8`（userData 底下） |
| 載入程式碼 | `desktop-app/native-slot-model.js` 第 8–16 行（資產表與基底網址） |

證據來源：`desktop-app/native-slot-model.js` 第 8–16 行。

## 注意
- revision 為 `main`，遠端更新會改變內容；應改釘到具體 commit。
- 權重 sha256 仍是占位字串，等於目前沒有完整性檢查；需下載後計算、填入、並在程式中比對。
