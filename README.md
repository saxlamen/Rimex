# Rimex

**專為繁體中文（台灣口語）打造的超輕量離線 AI 語境選字輸入法**  
*A lightweight, 100% offline, zero-dependency pure-Rust Traditional Chinese (`zh-TW`) AI Input Method powered by a distilled 8.3M / 26.5M on-device language model — supporting **Xiaohe Shuangpin (小鶴雙拼)**, **Boshiamy (嘸蝦米)**, **Zhuyin (注音)**, and **Quanpin (全拼)**.*

![Rimex Windows 實機長句盲打展示（26 鍵 13 字一次首選命中）](docs/demo.jpg)

---

## 為什麼做 Rimex？

傳統輸入法（如微軟新注音／傳統 Bigram）只看前 1～2 個字，遇到台灣人最常選錯的長距離文法字（如 **`在/再`**、**`的/得`**、**`做/作`**、**`以/已`**）或現代台灣口語與中英混打時依然容易選錯；而網路上的 AI 輸入法又多半要扛數百 MB 的大陸簡中大模型與外部執行環境。

Rimex 選擇走一條極致輕量的原生路線：**純台灣繁中語料原生訓練的 8.3M / 26.5M 超小語境模型** ＋ **零外部套件純 Rust 引擎**：

* **超準 AI 語境選字（非簡轉繁、非雲端 API）**：
  * 以 **204 萬句（1.28 億 tokens）** 純台灣繁中語料（PTT + 台灣 `.tw` 網頁）原生預訓練與知識蒸餾，內建 **128～256 字滾動 KV Cache**，越打越懂你的上下文。
  * 帶聲調**注音**實測字準確率高達 **`98.10%`**、有前文整句 Top-1 高達 **`90.20%`**、日常台灣口語 Top-1 **`95.00%`**。
  * **獨家「懶人注音（聲調容錯＋免聲調連打）」**：實測故意按錯 **15% 聲調**時，嚴格注音整句 Top-1 會崩到 **`33.5%`**，開啟 AI 聲調容錯後直接救回 **`74.5%`（+41%！）**、日常台灣口語更從 **`40%` 救回 `95%`**！
* **Chrome / VS Code / Electron 精準游標跟隨 ＋ 讀游標前文 ＋ 密碼框自動放行**：
  * 透過獨立背景執行緒呼叫唯讀 Windows **UI Automation**（零 DLL 注入、絕不卡鍵盤 Hook），在瀏覽器、VS Code、Electron 與終端機精準跟隨游標，並自動讀取輸入框游標前 128 字注入上下文；偵測到密碼框立即放行不攔截、不讀取。
* **台灣在地專有名詞內建**：收錄 **1,139 條**台灣縣市鄉鎮、捷運／高鐵站、台灣小吃與生活品牌（`台積電`、`聯發科`、`鹹酥雞`、`好市多`、`鼎泰豐`、`忠孝復興`、`雲端發票`、`悠遊卡`…），零記憶直接首選命中。
* **四種輸入方案，一鍵即時切換**（預設小鶴雙拼）：
  * 原生支援 **小鶴雙拼**、**嘸蝦米**（jdh8 GPLv3+ golden core，碼→字 1:1、變長碼 DP 切分、單一候選時跳過 beam 直出）、**注音**（帶 5 種聲調、`↓` 進選字不誤觸數字鍵）、**全拼**（DAG 音節切分＋`'`分隔），全部共用同一顆純台灣 AI 大腦。
* **無感中英混打三招**：
  * **非法中文音節自動轉英文首選**：打 `rust`、`docker`、`python`、`merge`、`api` 按 **`Space`** 直接送出，免切模式。
  * **內建 8,000 工程＋日常英文詞表**：支援前綴補全與智慧大小寫（`API`、`PR`、`GitHub`、`TypeScript`、`macOS`、`OK`）。
  * **中英自動補空白（Pangu Spacing）**：選配 `auto_space_en=1`，自動排出 `這是一個 Rust 輸入法` 的清爽間距。
* **極致輕量、免 Admin、企業資安（EDR）友善**：
  * 單一 Windows x64 執行檔 **`rimex-win.exe` 僅 `~784 KB`**（零 Python、零 ONNX、零 `llama.cpp`、零第三方 Rust Crate）。
  * 免安裝、不寫機碼、不加殼；PE 匯入表實測 **零網路 DLL**（無 `ws2_32` / `winhttp` / `wininet`）、**零機碼 API**（無 `advapi32`）、**零跨進程注入 API**（無 `OpenProcess` / `ReadProcessMemory` / `CreateRemoteThread`）。
* **貼近台灣日常的細緻體驗**：
  * 台灣習慣讀音與用字偏好（`喔 > 哦`、`欸 > 誒`、`台/裡/著`、台灣國語讀音校準）。
  * **逐段選字鎖定（`Tab`）＋拼完自動記住新詞**（人名專有名詞拼一次，下次直接排第一）＋ **22,344 冷僻字**單音節翻頁保底。
  * **長句自動切換直排候選框**（短詞精簡橫排，≥ 6 字自動直排不截字）、啟動預設停在英文模式、支援**無痕模式**。

---

## 實測效能與準確率（純 Rust CPU，Ryzen 5 5600X，4 執行緒，`beam=12`）

於嚴格零洩漏、零快層記憶的純台灣 200 句基準考卷（`benchmark_tw_200.jsonl`，2,214 音節）實測：

| 輸入方案 | 模型 | 模型大小 | 單音節延遲 | 字準確率 | 整句 Top-1 | 有前文 Top-1 | 日常口語 Top-1 | 整句 Top-5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **注音（帶聲調）** | **`rimex_8m_q8.rmx`** ⭐ | 8.4 MiB | **2.88 ms** | **97.74%** | **81.50%** | **90.20%** | **95.00%** | **93.00%** |
| **注音（帶聲調）** | **`rimex_26m_q4.rmx`** ⭐ | 16.2 MiB | **6.65 ms** | **98.10%** | **82.00%** | **88.24%** | **95.00%** | **95.00%** |
| **注音（15% 聲調按錯・嚴格模式）** | `rimex_26m_q4.rmx` | 16.2 MiB | 6.65 ms | 85.05% | 33.50% | — | 40.00% | 35.00% |
| **注音（15% 聲調按錯・AI 容錯）** ⭐ | **`rimex_26m_q4.rmx`** | 16.2 MiB | **6.65 ms** | **96.48%** | **74.50%** | — | **95.00%** | **86.00%** |
| **小鶴雙拼** | `rimex_8m_q8.rmx` | 8.4 MiB | **3.05 ms** | 93.36% | 62.50% | 66.67% | 80.00% | 76.50% |
| **小鶴雙拼** | `rimex_26m_q4.rmx` | 16.2 MiB | **6.63 ms** | 94.13% | 65.00% | 70.59% | 85.00% | 77.50% |

* 單一二進位資產檔 `assets.rmx` 僅 **`2.77 MiB`**（含 7,768 詞表 + 台灣讀音與帶聲調索引 + 18.7 萬 Rime 詞條 + 22,557 冷僻字 + 8,000 英文詞表）。
* 常駐記憶體約 **40～50 MB**（8M 啟動載入 **14.4 ms**）。
* **嘸蝦米**使用獨立的 `boshiamy.tsv` golden core（jdh8，GPLv3+；碼→字 1:1、詞表覆蓋 98.63%），完整碼無需 LM 選字即可直出；中間字有誤時可翻頁選含修正字的前綴候選逐段鎖定。

---

## 架構總覽

```text
鍵盤輸入（小鶴雙拼 / 嘸蝦米 / 注音 / 全拼 + 英文混打）
  │
  ▼
[ 1. 確定性輸入方案與英文混打層 ] ── 小鶴雙拼 / 嘸蝦米TSV索引+DP切分 / 注音(5聲調) / 全拼DAG / 非法音節自動英文 + 8,000英文詞表
  │
  ▼
[ 2. 8.3M GQA / 26.5M 純台灣 Causal LM ] ── 7,768 字元詞表 (1 音節 = 1 Token) / 128-256 滾動 KV Cache
  │
  ▼
[ 3. 混合解碼與快層記憶 ] ── AVX2/FMA 批次量化 Beam Search + 讀音先驗 + Rime 詞庫 + 22k 冷僻字 + FastMemory
  │
  ▼
[ 4. 跨平台外殼 ] ── Windows 綠色版 (rimex-win.exe) / Linux CLI (rimex-cli) / C ABI (rimex_core.dll/.so)
```

詳細開發歷程與除錯紀錄請見 [docs/PROGRESS.md](docs/PROGRESS.md)。

---

## Windows 綠色版快速開始

1. 前往 [Releases](https://github.com/saxlamen/rimex/releases) 下載最新的 `rimex-v*-win-x64-portable.zip`，解壓縮至任意使用者資料夾。
2. 首次執行若出現 Windows SmartScreen 提示，對 `.zip` 或 `rimex-win.exe` 按右鍵 → **內容** → 勾選 **解除封鎖**（或於 PowerShell 執行 `Unblock-File .\rimex-win.exe`）。
3. 雙擊 `rimex-win.exe` 即可使用（預設啟動停在英文模式，右下角托盤亮**灰底 `E`**）：
   * **`Ctrl + Space`**：切換 **中文（藍底 `R`） / 英文（灰底 `E`）**（托盤右鍵可改為 `Shift` 或兩者皆可）。
   * **右下角托盤右鍵選單**：一鍵切換 **輸入方案（小鶴雙拼 / 嘸蝦米 / 注音 / 全拼）**、**模型（`8M Q8` / `26M Q4`）**、中英自動補空白、容錯模式、無痕模式、深淺色主題。
   * **注音操作**：正常輸入注音與聲調（一聲按空白）；無待組注音時按 **`Space`** / **`Enter`** 送出第 1 候選；按 **`↓`** 進入選字模式後再用 `1`～`5` 選字與 `↑`/`↓` 翻頁；`Shift + , . / 1 ;` 打全形標點 `，。？！：`。
   * **雙拼／全拼操作**：`Space` / `1`～`5` 送出、`Tab` 直跳單字逐段鎖定、`Enter` 直出英文原碼、`, . ? ! ; :` 邊送出邊打全形標點。
   * **開機自動啟動（免 Admin、不碰機碼）**：按 `Win + R` 輸入 `shell:startup` 開啟啟動資料夾，對 `rimex-win.exe` 右鍵拖曳進去選「建立捷徑」即可。

---

## 從原始碼建置

### 1. Rust 核心與測試（零外部套件，離線秒編）
```bash
cargo test --manifest-path rust/Cargo.toml --release --workspace
cargo build --manifest-path rust/Cargo.toml --release -p rimex-cli

# 驗證與 Python 黃金向量數值對齊
./rust/target/release/rimex-cli verify

# 終端機直接盲打測試（支援 --scheme zhuyin | quanpin | xiaohe）
./rust/target/release/rimex-cli type --scheme zhuyin --model exports/rimex_8m_q8.rmx --assets exports/assets.rmx
```

### 2. 交叉編譯 Windows x64 綠色單檔（Linux MinGW）
```bash
rustup target add x86_64-pc-windows-gnu
cargo build --manifest-path rust/Cargo.toml --release --target x86_64-pc-windows-gnu -p rimex-win
```

### 3. Python 語料準備、預訓練、蒸餾與二進位匯出（選用）
```bash
uv venv --python 3.12 && uv pip install -e .
.venv/bin/pytest -v
```

---

## Code Signing & Privacy Policy

* **Transparent Builds & Code Signing**: Official Windows release binaries are built transparently from this repository on GitHub-hosted `windows-latest` runners via [.github/workflows/ci.yml](.github/workflows/ci.yml) and [.github/workflows/release.yml](.github/workflows/release.yml) with automated PE import-table security audits. Free open-source code signing via the SignPath Foundation is planned as community adoption grows.
  * **Maintainer**: Sax Liao (`@saxlamen`).
* **Privacy Policy**: Rimex runs **100% locally and offline**. The Windows executable (`rimex-win.exe`) has zero third-party crate dependencies and zero network library imports (`ws2_32.dll`, `winhttp.dll`, `wininet.dll` are absent from the PE import table). This program will **not** transfer any keystrokes, text, or telemetry to any networked system. Optional local phrase learning (`user_memory.tsv`) is stored strictly inside the portable folder and can be completely disabled via **Incognito Mode (`incognito=1`)**.

---

## 授權條款

* 本專案所有原始碼採用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** 釋出。
* 訓練語料與選用二進位資產（`assets.rmx`）所引用之第三方開放資料授權詳見 **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)**。
