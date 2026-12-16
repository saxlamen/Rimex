# Rimex

**小鶴雙拼 × 純台灣繁中超小語境模型（Tiny LM）的零依賴純 Rust 自適應輸入法**  
*A zero-dependency, pure-Rust Xiaohe Shuangpin IME powered by a distilled 8.3M / 26.6M native Taiwan Traditional Chinese (`zh-TW`) Causal LM.*

![Rimex Windows 實機長句盲打展示（26 鍵 13 字一次首選命中）](docs/demo.jpg)

---

## 核心特色

* **極致輕量、零第三方依賴（Pure Rust `std` Only）**：
  * Windows 綠色免安裝單檔 **`rimex-win.exe` 僅 `598 KB`**（無 Python、無 PyTorch、無 ONNX Runtime、無 `llama.cpp`）。
  * 整包可攜資料夾（執行檔 + 模型 + 詞庫）最低僅 **`~11.7 MiB`**（8M Q8）或 **`~19.5 MiB`**（26M Q4），常駐記憶體僅 **`23.6 MB`**，啟動載入 **`14.6 ms`**。
* **真正的受限生成解碼（非大模型、非純事後重排）**：
  * 自研零依賴二進位格式 `RMX1`（Group-32 `Q8_0` / `Q4_0`）與 `RMXA`，內建 **AVX2 + FMA 批次量化矩陣運算**。
  * **128～256 半視窗滾動 KV Cache**，永遠維持 128 字以上的連續語境推論，純 CPU 單音節延遲低至 **`3.33 ms`**。
* **純台灣原生口語語料 × 精準台灣讀音**：
  * 以 **224 萬句（1.29 億 tokens）** 純台灣繁中語料（PTT + `.tw` 網域）原生訓練與知識蒸餾，無簡轉繁口語失真。
  * 語料校準現代讀音索引（根除古文幽靈多音字）、融合本機 Rime `essay.txt` 18.5 萬常用詞，內建無副作用台灣慣用字偏好（`喔 > 哦`、`欸 > 誒`、`台 > 臺`、`裡 > 裏`、`著 > 着`）。
* **成熟盲打手感**：
  * **逐段選字鎖定（`Tab` 直跳單字頁）+ 拼完自動學會整詞**（專有名詞／人名拼過一次，第二次直接 `#1` 首選）。
  * **22,344 個冷僻字全字集保底表**（單音節往後翻頁即可打出罕見姓名與冷僻字）。
  * **本地快層記憶（FastMemory）**，7 天指數衰減，支援托盤一鍵開關**無痕模式**。
* **免 Admin 權限、企業資安（EDR）友善**：
  * 免安裝、不寫 Windows 機碼、不加殼。
  * 實際 PE 匯入表驗證：**零網路 DLL**（無 `ws2_32` / `winhttp` / `wininet`）、**零機碼 API**（無 `advapi32`）、**零跨進程 DLL 注入 API**（無 `OpenProcess` / `ReadProcessMemory` / `CreateRemoteThread`）。

---

## 實測效能與體積（純 Rust CPU，Ryzen 5 5600X，4 執行緒，`beam=12`）

於嚴格零洩漏、零快層記憶的純台灣 200 句基準考卷（`benchmark_tw_200.jsonl`）實測：

| 模型 | 模型大小 | 整包大小*(含 exe + 2.65M assets)* | 載入時間 | 常駐記憶體 | 單音節延遲 | 字準確率 | 整句 Top-1 / Top-5 | 日常台灣口語 Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rimex_8m_q8.rmx`** ⭐ *(輕量主力)* | 8.47 MiB | **~11.7 MiB** | **14.6 ms** | **23.6 MB** | **3.33 ms** | **93.41%** | 63.5% / 75.0% | **95.0%** |
| **`rimex_26m_q4.rmx`** ⭐ *(頂配精準)* | 16.28 MiB | **~19.5 MiB** | **26.9 ms** | **40.9 MB** | **8.30 ms** | **94.53%** | **68.0% / 79.5%** | **90.0%** |
| `rimex_26m_q8.rmx` | 27.03 MiB | ~30.3 MiB | 36.7 ms | 51.6 MB | 8.24 ms | 94.67% | 69.0% / 80.0% | 90.0% |

---

## 架構總覽

```text
小鶴雙拼鍵流 (a-z)
  │
  ▼
[ 1. 確定性雙拼與台灣讀音層 ] ── 雙拼切分 / QWERTY 鄰近鍵容錯 / 現代讀音校準 / 22,344 冷僻字表
  │
  ▼
[ 2. 8.3M GQA / 26.6M Causal LM ] ── 7,996 字元詞表 (1 音節 = 1 Token) / 128-256 滾動 KV Cache
  │
  ▼
[ 3. 混合解碼與快層記憶 ] ── Batched Beam Search (beam=12) + 讀音先驗 + Rime 詞庫加權 + FastMemory
  │
  ▼
[ 4. 跨平台外殼 ] ── Windows 綠色版 (rimex-win.exe) / Linux CLI (rimex-cli) / C ABI (rimex_core.dll/.so)
```

詳細開發歷程、消融實驗與除錯紀錄請見 [docs/PROGRESS.md](docs/PROGRESS.md)。

---

## Windows 綠色版操作指南

將 Release 壓縮包（含 `rimex-win.exe`、`assets.rmx` 與任一 `.rmx` 模型檔）解壓至任意使用者資料夾，雙擊 `rimex-win.exe` 即可使用（無需系統管理員權限）：

* **`Ctrl + Space`**（預設，可於右下角托盤右鍵改為 `Shift` 或兩者皆可）：切換 **中文（藍底 `R`） / 英文（灰底 `E`）**。
* **`Space` / `1`～`5`**：上屏第 1 / 第 k 個候選字詞。
* **`Tab`（組字中）**：直跳第一個音節的單字選字頁，進行**逐段選字鎖定**（拼完自動記進快層記憶，下次直接排第一）。
* **`↑` / `↓` / `PgUp` / `PgDn` / `-` / `=`**：候選翻頁（單字音節往後翻頁包含 22,344 個冷僻字）。
* **`Enter`（組字中）**：直接送出原始英文小寫字母（方便中英混打）。
* **`,` `.` `?` `!` `;` `:`**：組字中自動送出第 1 候選並附上全形標點。
* **右下角托盤右鍵選單**：一鍵熱切換 `8M Q8` / `26M Q4` 模型、切換鍵設定、無痕模式、容錯模式、深淺色主題、清空 128 字上下文。

---

## 從原始碼建置

### 1. Rust 核心與 Linux CLI（零外部套件，離線秒編）
```bash
cargo test --manifest-path rust/Cargo.toml --release --workspace
cargo build --manifest-path rust/Cargo.toml --release -p rimex-cli

# 驗證與 Python 黃金向量數值對齊
./rust/target/release/rimex-cli verify

# 終端機直接盲打測試（需先備妥 exports/rimex_8m_q8.rmx 與 exports/assets.rmx）
./rust/target/release/rimex-cli type --model exports/rimex_8m_q8.rmx --assets exports/assets.rmx
```

### 2. 交叉編譯 Windows x64 綠色單檔（Linux Fedora / MinGW）
```bash
rustup target add x86_64-pc-windows-gnu
cargo build --manifest-path rust/Cargo.toml --release --target x86_64-pc-windows-gnu -p rimex-win
# 產出：rust/target/x86_64-pc-windows-gnu/release/rimex-win.exe (~598 KB)
```

### 3. Python 語料準備、預訓練、蒸餾與二進位匯出（選用）
```bash
uv venv --python 3.12 && uv pip install -e .
.venv/bin/pytest -v

# 1) 準備純台灣繁中語料與詞表
.venv/bin/python -m rimex.data_prep --profile v2_tw --output-dir data_v2
.venv/bin/python -m rimex.tokenizer --data-dir data_v2

# 2) 預訓練 26.6M 老師模型 & 蒸餾 8.3M GQA 學生模型
.venv/bin/python -m rimex.train --data-dir data_v2 --name rimex_26m_v2
.venv/bin/python -m rimex.distill --teacher checkpoints/rimex_26m_v2_best.pt --data-dir data_v2

# 3) 匯出 RMX1 (Q8_0 / Q4_0) 與 RMXA (含 22,344 冷僻字)
.venv/bin/python -m rimex.export
```

---

## Code Signing & Privacy Policy

* **Code Signing Policy**: Free code signing for official Windows release binaries is provided by [SignPath.io](https://signpath.io/), using a certificate issued by the [SignPath Foundation](https://signpath.org/). All official binaries are built transparently from this repository on GitHub-hosted `windows-latest` runners via [.github/workflows/ci.yml](.github/workflows/ci.yml).
  * **Team Roles**: Maintainer / Committer / Approver — Sax Liao (`@saxlamen`).
* **Privacy Policy**: Rimex runs **100% locally and offline**. The Windows executable (`rimex-win.exe`) has zero third-party crate dependencies and zero network library imports (`ws2_32.dll`, `winhttp.dll`, `wininet.dll` are absent from the PE import table). This program will **not** transfer any keystrokes, text, or telemetry to any networked system. Optional local phrase learning (`user_memory.tsv`) is stored strictly inside the portable folder and can be completely disabled via **Incognito Mode (`incognito=1`)**.

---

## 授權條款

* 本專案所有原始碼採用 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** 釋出。
* 訓練語料與選用二進位資產（`assets.rmx`）所引用之第三方開放資料授權詳見 **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)**。
