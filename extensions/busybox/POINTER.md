# busybox（bash 終端機用 wasm）— 指標

本目錄不含二進位檔。busybox 是**執行時才從網路載入**的資產，不是缺件。

| 項目 | 內容 |
|---|---|
| 檔案 | `dist/busybox.wasm`（套件 `wasi-sh`） |
| 版本 | `wasi-sh@0.11.0`（程式註解與 `floating-assistant.js` 的 `bashWasmJsBase` 皆釘在此版） |
| 主要來源 | `https://cdn.jsdelivr.net/npm/wasi-sh@0.11.0/dist/busybox.wasm` |
| 備份來源 | `https://raw.githubusercontent.com/sunneo/tw_stock_db/bash-wasm-backup/wasi-sh/dist/busybox.wasm`（`bashWasmBackupBase`） |
| 大小 | 375,884 bytes |
| sha256 | `195b770af8fad458de09144abd3cc3e688a9a83907ca90f7938a253253dfb9b3`（2026-11-29 使用者同意後下載計算；jsDelivr 與 GitHub 備份兩個來源的檔案雜湊相同） |
| 載入驗證 | 檔頭為 wasm 魔數；**本機 Node 16 無法編譯**（用了較新的 wasm 功能：例外處理、多表），所以只在 Electron／Chromium 內載入才算數，尚未驗證 |
| 載入程式碼 | `desktop-app/renderer/src/floating-assistant.js` 約第 139775 行（呼叫 `_fetchAssetBytesWithBackup`）；設定在第 78609–78610 行 |
| 載入順序 | 匯入檔 → 快取（Cache API，key `fa-bash-wasm-v1`）→ jsDelivr → fastly.jsdelivr → unpkg → GitHub 備份 |

證據來源：`desktop-app/DESIGN.run-terminal.md` 第 1873、1959、1982、1985 行（版本與備份位置）。

## 注意
- 版本以 `@0.11.0` 釘住，未用 `latest`。
- 目前沒有 sha256 核對；上線前應補上並在載入後比對。
