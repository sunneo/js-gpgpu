# busybox（bash 終端機用 wasm）— 指標

本目錄不含二進位檔。busybox 是**執行時才從網路載入**的資產，不是缺件。

| 項目 | 內容 |
|---|---|
| 檔案 | `dist/busybox.wasm`（套件 `wasi-sh`） |
| 版本 | `wasi-sh@0.11.0`（程式註解與 `floating-assistant.js` 的 `bashWasmJsBase` 皆釘在此版） |
| 主要來源 | `https://cdn.jsdelivr.net/npm/wasi-sh@0.11.0/dist/busybox.wasm` |
| 備份來源 | `https://raw.githubusercontent.com/sunneo/tw_stock_db/bash-wasm-backup/wasi-sh/dist/busybox.wasm`（`bashWasmBackupBase`） |
| sha256 | **未取得**：本次未下載檔案（下載需經使用者同意）。需下載後計算並補進本檔 |
| 載入程式碼 | `desktop-app/renderer/src/floating-assistant.js` 約第 139775 行（呼叫 `_fetchAssetBytesWithBackup`）；設定在第 78609–78610 行 |
| 載入順序 | 匯入檔 → 快取（Cache API，key `fa-bash-wasm-v1`）→ jsDelivr → fastly.jsdelivr → unpkg → GitHub 備份 |

證據來源：`desktop-app/DESIGN.run-terminal.md` 第 1873、1959、1982、1985 行（版本與備份位置）。

## 注意
- 版本以 `@0.11.0` 釘住，未用 `latest`。
- 目前沒有 sha256 核對；上線前應補上並在載入後比對。
