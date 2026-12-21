# Rimex 開發進度與技術紀錄

> **專案定位**：從零打造的「**小鶴雙拼 × 純台灣繁中超小語境模型（Tiny LM）**」零依賴純 Rust 自適應輸入法。  
> **更新日期**：2026-12-16  
> **目前狀態**：✅ 已完成模型訓練、蒸餾、量化、零依賴純 Rust 核心與 **Windows 免安裝綠色版（`rimex-win.exe`）**，已於 Windows 實機盲打驗證中。

---

## 一、核心架構與設計決策

相較於「讓小模型硬背雙拼映射」或「扛 350MB+ 大模型 GGUF」，Rimex 採取 **規則與語言模型徹底分家** 的輕量架構：

```text
鍵盤輸入（小鶴雙拼鍵流）
  │
  ▼
[ 1. 確定性小鶴雙拼與台灣讀音層 ]
  • 雙拼切分、QWERTY 相鄰鍵容錯、現代台灣讀音校準（過濾古文幽靈多音字）
  • 逐段選字鎖定（Progressive Prefix Selection）+ 22,344 冷僻字保底表
  │
  ▼
[ 2. 超小語境模型（純台灣繁中 Causal LM）]
  • 字元級詞表（7,996 常用繁中字 → 1 個雙拼音節 = 1 個 Token，零對齊誤差）
  • 128～256 半視窗滾動 KV Cache（永遠保有 128+ 字上下文且不產生 RoPE 飄移）
  • Batched Constrained Beam Search（beam=12）+ AVX2/FMA 批次量化矩陣運算
  │
  ▼
[ 3. 混合打分與個人記憶層 ]
  • 現代讀音先驗（xiaohe_priors）+ Rime essay.txt 18.5 萬詞庫二進位二分搜尋加權
  • 無副作用台灣慣用字偏好（喔>哦、欸>誒、扣異體字 臺/裏/着）
  • 本地快層記憶（FastMemory，7 天指數衰減，支援無痕模式不寫硬碟）
```

### 關鍵設計亮點（企業資安與極致輕量）
* **100% 純 Rust `std` 零第三方套件**：`rimex-core`、`rimex-cli`、`rimex-win` 皆無外部 Crate 依賴。
* **Windows 免 Admin 綠色版（`rimex-win.exe`，609 KB）**：不寫機碼、不加殼、不打包腳本；PE 匯入表實測 **零網路 DLL（無 `ws2_32` / `winhttp` / `wininet`）**、**零機碼 API（無 `advapi32`）**、**零跨進程注入 API（無 `OpenProcess` / `ReadProcessMemory` / `CreateRemoteThread`）**。
* **同一顆核心跨平台**：透過內建 C ABI（`rimex_core.dll` / `librimex_core.so` / 靜態連結）可同時支援 Windows 綠色版、Rabbit（AHK v2）、Linux Fcitx5 及未來 macOS / iOS。

---

## 二、開發里程碑總覽

| 階段 | 內容 | 狀態 | 關鍵產出 |
|---|---|:-:|---|
| **Stage A** | 環境建置（`uv` Python 3.12 + CUDA）、標準小鶴雙拼引擎、台灣讀音字典、HuggingFace 繁中語料探勘 | ✅ 完成 | `src/rimex/shuangpin.py`, `src/rimex/lexicon.py` |
| **Stage B** | v1 公開語料串流清洗（69.8 萬句 / 3,790 萬 tokens）、字元級詞表與 200 句基準考卷 | ✅ 完成 | `src/rimex/data_prep.py`, `src/rimex/tokenizer.py`, `data/benchmark_200.jsonl` |
| **Stage C** | v1 16.9M Causal LM 訓練（RTX 3070，7m49s）、Beam Search 解碼器、終端機試打 CLI | ✅ 完成 | `src/rimex/model.py`, `train.py`, `decoder.py`, `cli.py`, `checkpoints/rimex_17m_best.pt` |
| **Fix 1** | 語料校準讀音索引（清除 `吃/支/切→qi`、`拆→qu`、`阿→ee` 等古文幽靈音）、加入 `FastMemory` 與多段試打 | ✅ 完成 | `src/rimex/memory.py`（零重訓 Top-1 +7.0%） |
| **Stage D1–D2** | **v2 純台灣語料升級**（224 萬句 / 1.29 億 tokens，移除大陸網文 C4）、讀音先驗 + Rime `essay.txt` 詞庫融合、訓練 **26.6M 模型**（24m50s） | ✅ 完成 | `data_v2/`, `checkpoints/rimex_26m_v2_best.pt` |
| **瘦身 Step 1** | **知識蒸餾**（26.6M 老師 → **8.34M GQA 學生**，KV Cache 省 75%）+ `beam=4/6/8/12` 帕累托實測 | ✅ 完成 | `src/rimex/distill.py`, `checkpoints/rimex_8m_gqa_best.pt` |
| **瘦身 Step 2** | 設計零依賴二進位格式 `RMX1`（Q8_0 / Q4_0）與 `RMXA`（含 22,344 冷僻字保底表）、完整量化考卷驗證 | ✅ 完成 | `src/rimex/export.py`, `exports/*.rmx`, `exports/assets.rmx` |
| **瘦身 Step 3** | **零依賴純 Rust 核心**（`rimex-core` + `rimex-cli`），AVX2/FMA 批次量化矩陣、IME 狀態機、C ABI、黃金向量 100% 對齊 | ✅ 完成 | `rust/crates/rimex-core/`, `rust/crates/rimex-cli/` |
| **瘦身 Step 4** | **純 Rust 綠色免安裝 Windows 前端**（`rimex-win.exe`）交叉編譯、PE 資安匯入表驗證、實機除錯與手感迭代 | ✅ 完成 | `rust/crates/rimex-win/`, `dist/rimex-win-portable/` |

---

## 三、語料與模型演進數據

### 1. 語料規模比較（嚴格零洩漏驗證）
| 版本 | 語料來源 | 清洗後句數 | Tokens 總數 | 詞表大小 | UNK 比例 |
|---|---|---:|---:|---:|---:|
| **v1 (`data/`)** | 45% PTT 長文 + 10% PTT 八卦 + 20% `.tw` CC + 25% C4 | 698,111 | 37.99M | 7,178 | 0.0126% |
| **v2 (`data_v2/`)** | **66.8% PTT 長文 + 27.8% `.tw` CC + 5.5% PTT 八卦（零 C4 網文）** | **2,243,055** | **129.22M** | **7,996** | **0.0047%** |

* 基準考卷：舊考卷 `data/benchmark_200.jsonl`（200 句）與純台灣考卷 `data_v2/benchmark_tw_200.jsonl`（200 句，含 51 句帶前文語境），共 400 題確認與訓練／驗證集 **0 筆重疊**、理論上限 **100.0%**。

### 2. 模型訓練與驗證困惑度（RTX 3070 8GB, BF16）
| 模型 | 架構 | 參數量 | 訓練耗時 | 峰值顯存 | `val_ppl` |
|---|---|---:|---:|---:|---:|
| **v1 基線** | 8L / d384 / 6H (MHA) | 16.92M | 7m 49s | 3.56 GB | 38.04 |
| **v2 老師** | 8L / d512 / 8H (MHA) | 26.65M | 24m 50s | 2.38 GB | **26.74** |
| **v2 蒸餾學生** | 8L / d256 / 4Q-2KV (**GQA**) | **8.34M** | 30m 31s | 3.10 GB | **31.84** |

### 3. 原生純 Rust CPU 實測總表（Ryzen 5 5600X，4 執行緒，`beam=12`，純台灣 200 句零記憶考卷）
| 模型檔 | 檔案大小 | 啟動載入 | 常駐記憶體 | 單音節延遲 | 字準確率 | 整句 Top-1 / Top-5 | 日常口語 Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`rimex_8m_q8.rmx`** ⭐ *(輕量主力)* | **8.47 MiB** | **14.6 ms** | **23.6 MB** | **3.33 ms** | **93.41%** | 63.5% / 75.0% | **95.0%** |
| `rimex_8m_q4.rmx` | 5.47 MiB | 14.3 ms | 44.7 MB | 3.54 ms | 93.00% | 62.0% / 73.0% | 80.0% |
| **`rimex_26m_q4.rmx`** ⭐ *(頂配精準)* | **16.28 MiB** | **26.9 ms** | **40.9 MB** | **8.30 ms** | **94.53%** | **68.0% / 79.5%** | **90.0%** |
| `rimex_26m_q8.rmx` | 27.03 MiB | 36.7 ms | 51.6 MB | 8.24 ms | 94.67% | 69.0% / 80.0% | 90.0% |

* **資產檔 `exports/assets.rmx`**：`2.65 MiB`（7,996 詞表 + 405 音節讀音先驗 + 185,812 Rime 詞條 + 22,344 冷僻字保底表）。
* **整包 Windows 綠色資料夾最小體積**：
  * 輕量包（`rimex-win.exe` + `rimex_8m_q8.rmx` + `assets.rmx`）≈ **11.7 MiB**
  * 頂配包（`rimex-win.exe` + `rimex_26m_q4.rmx` + `assets.rmx`）≈ **19.5 MiB**

---

## 四、Windows 實機測試與關鍵除錯紀錄

1. **古文幽靈多音字污染**：`pypinyin(heteronym=True)` 導致 `吃/支/切→qi`、`拆→qu`、`阿→ee` 搶佔候選 → 改以 25～50 萬句現代語料校準頻率＋讀音先驗，零重訓整體 Top-1 暴升 **+7.0%**。
2. **台灣慣用字與讀音補強**：補上 `欸→ei`（原只映射在 `ai`），預設套用無同音副作用偏好表：`喔:1.5, 哦:-1.5, 欸:1.5, 誒:-2.0, 臺:-1.5, 裏:-2.0, 着:-2.0`（驗證 `太好`/`處理` 不被誤傷）。
3. **打字即閃退修復**：`ll_keyboard_proc` 與 `WM_TRAY_CALLBACK` 持有 `RefCell` 借用期間呼叫同步 Win32 API（`SetWindowPos` / `ShowWindow` / `TrackPopupMenu`）觸發重入 panic → 全面改為「釋放借用後非同步 `PostMessageW` 刷新」＋ FFI 邊界 `catch_unwind`。
4. **遠端桌面按鍵無反應修復**：遠端桌面／虛擬鍵盤鍵入皆帶 `LLKHF_INJECTED` 標記 → 改以專屬簽名 `RIMEX_EXTRA_INFO (0x52494D58)` 僅放行自身 `SendInput` 輸出。
5. **`Shift` 切換中英卡死修復**：原本吞掉 `Shift` 的 `WM_KEYUP` 導致修飾鍵卡住 → 改為 `PassThrough` 永遠放行 `Shift UP`，並新增托盤可選切換鍵（`Shift` / `Ctrl+Space` / 兩者皆可）、藍 `R`/灰 `E` 雙色托盤圖示、方向鍵 `↑`/`↓` 翻頁。
6. **逐段鎖定選字 + 自動學會人名（如「廖語澄」）**：同一次 Beam Search 零開銷回收前綴候選，支援 `Tab` 直跳單字頁逐段鎖定，拼完後自動寫入 `FastMemory`，第二次直接 `#1` 命中。
7. **單音節第 13 名以後常用字黑洞修復（如「廖能煦」的 `煦`）**：單音節解碼原本受限 `beam_size=12` 截斷常用字又排除於冷僻字表外 → 改為單音節完整輸出全部常用字＋全部冷僻字。

### 自動化驗證現況
* Python 單元測試（`pytest`）：**31 / 31 通過**
* Rust Workspace 測試（`cargo test --release --workspace`）：**14 / 14 通過**
* Rust vs Python 黃金向量驗算（`rimex-cli verify`）：**5 / 5 完全對齊（誤差 `< 0.0002`）**
* Windows `rimex-win.exe` PE 匯入表安全稽核：**零網路 / 零機碼 / 零跨進程注入 API**

---

## 五、專案目錄結構

```text
Rimex/
├── docs/PROGRESS.md                  # 本進度與技術文件
├── pyproject.toml                    # Python 訓練與資料工程套件設定
├── src/rimex/                        # Python 訓練、語料、蒸餾、量化匯出管線
│   ├── shuangpin.py                  # 標準小鶴雙拼雙向引擎與鄰近鍵容錯
│   ├── lexicon.py                    # 台灣讀音覆寫與語料校準讀音索引
│   ├── data_prep.py                  # HuggingFace 繁中語料串流清洗與零洩漏切分
│   ├── tokenizer.py                  # 字元級詞表與 uint16 binary packing
│   ├── model.py                      # RimexLM (RMSNorm + RoPE + SwiGLU + GQA + KV Cache)
│   ├── train.py / distill.py         # RTX 3070 BF16 預訓練與在線 KL 蒸餾
│   ├── decoder.py / memory.py        # Python 參考解碼器與快層記憶
│   ├── export.py                     # RMX1 (Q8_0/Q4_0) 與 RMXA (含 22k 冷僻字) 匯出器
│   └── cli.py                        # Python 評測與終端機試打工具
├── rust/                             # 零外部依賴純 Rust 核心與原生前端
│   └── crates/
│       ├── rimex-core/               # 推論引擎、AVX2/FMA 量化 GEMM、IME 狀態機、C ABI
│       ├── rimex-cli/                # 原生 Linux CLI（verify / eval / type）
│       └── rimex-win/                # 綠色免安裝 Windows GUI 前端（WH_KEYBOARD_LL + GDI + Tray）
├── exports/                          # 量化模型 (.rmx)、assets.rmx 與 golden_vectors.json
└── dist/rimex-win-portable/          # 可直接複製到 Windows 執行的完整綠色資料夾
```

---

## 六、v0.2.0 重大升級紀錄（2026-12-16 晚間）

1. **修復 7 個誤濾常用繁體字並全套重訓雙模型**：
   * 從 `data_prep.py` 的 `_SIMPLIFIED_ONLY_CHARS` 移出誤列的 **`收、整、效、店、播、操、搜`**，加上自動化單元測試永久防呆（0 繁體字誤濾＋繁體前 3,000 高頻字 100% 覆蓋）。
   * 重訓 **26.53M 老師（`val_ppl = 25.59`）** 與蒸餾 **8.28M GQA 學生（`val_ppl = 30.24`）**，`整個/整理/收到/效果/商店/直播/操作/搜尋` 全數零記憶 `#1` 命中。
2. **三種輸入方案三合一（共用同一顆純台灣 AI 模型）**：
   * 新增 **`schemes.rs`** 與 `RMXA` v2（新增 51 KB 台灣帶聲調索引＋53 KB 8,000 英文詞表，`assets.rmx` 總計 2.77 MiB）。
   * 支援 **注音（帶 5 聲調、亂序正規化、`↓` 進選字模式）**、**全拼（DAG 切分＋`'`分隔）**、**小鶴雙拼**，托盤右鍵一鍵切換。
   * **帶聲調注音 200 句基準實測**：`8M Q8` 達 **97.74% 字準確率 / 81.50% Top-1 / 90.20% 有前文 Top-1 / 2.88 ms/音節**；`26M Q4` 達 **98.10% 字準確率 / 82.00% Top-1 / 95.00% Top-5 / 6.65 ms/音節**！
3. **無感中英混打三招 (`english.rs`)**：
   * 非法中文音節自動英文首選（按 `Space` 直出 `Rust`、`Docker`、`API`）＋ 8,000 工程／日常英文詞表智慧大小寫與前綴補全 ＋ `auto_space_en=1` Pangu 中英自動補空白。
4. **Windows 前端體驗與自動化驗證**：
   * 長句（≥ 6 字或寬度超限）自動切換直排候選框、啟動預設英文模式（`start_in_english=1`）、`rimex-win.exe`（764 KB）PE 匯入表零網路／零機碼／零注入複驗全過；Python **37/37**、Rust **23/23** 全過。

---

## 七、v0.3.0 升級紀錄（2026-12-16）

1. **台灣在地專有名詞庫（`src/rimex/tw_entities.py`）**：收錄 **1,139 條**台灣縣市鄉鎮、捷運／高鐵站、小吃通路與台灣科技詞合併進 `assets.rmx`（2.76 MiB），`台積電/聯發科/鹹酥雞/好市多/鼎泰豐/忠孝復興/雲端發票/滷肉飯/悠遊卡` 全數零記憶 `#1` 命中。
2. **懶人注音：聲調容錯＋免聲調連打（`zhuyin_tone_fuzzy=1`）**：
   * 15% 隨機聲調按錯壓力測試（200 句台灣考卷）：`8M Q8` 整句 Top-1 由 `32.0% →` **`72.5%`（+40.5%）**；`26M Q4` 由 `33.5% →` **`74.5%`（+41.0%）**，日常台灣口語從 `40% →` **`95%`**（Top-5 **`100%`**）！
   * 支援免按聲調連打（如 `sucl` → `你好`）且保持單槽修正與亂序輸入。
3. **唯讀 UI Automation 精準游標跟隨 ＋ 讀前文 ＋ 密碼框放行（`rust/crates/rimex-win/src/uia.rs`）**：
   * 背景 MTA COM 執行緒非同步查詢 `IUIAutomation`（零外部套件、絕不阻塞 `WH_KEYBOARD_LL`），支援 Chrome / Edge / VS Code / Electron / Windows Terminal 精準游標定位、讀取游標前 128 字注入滾動 KV Cache，以及密碼框零延遲自動放行。
   * `rimex-win.exe`（784 KB）PE 資安匯入表複驗通過（0 網路 DLL、0 `advapi32`、0 跨進程注入 API）；Python **40/40**、Rust **24/24**、黃金向量 **10/10** 全過。

---

## 七之一、v0.3.1 修正紀錄（2026-12-17）

**中英交錯串流一次打完（#1-1 延伸）**：修復「中文小鶴 ＋ 英文單詞 ＋ 中文小鶴」整串連打時整串被誤判為純英文、原样回吐的問題（例如 `jbtmkeyiysrustdeskldyrdrcczoma` → `今天可以用RustDesk來遠端操作嗎`）。

* **新演算法（`rust/crates/rimex-core/src/session.rs`）**：串流非法時枚舉所有合法切分「有效中文前綴 ＋ 英文區段 ＋ 有效中文後綴」，英文區段採兩層評分：Tier 1 全段精確字典命中（長度優先，`docker` 赢過 `dock`）、Tier 2 貪婪詞組覆蓋（`rustdesk` → `Rust`＋`Desk` 智慧大寫組回），取最高分切分；前綴與後綴各跑一次滾動上下文解碼後組句，Top-1 直出整句，另附前綴候選供 progressive 鎖段。
* **新增 `is_mixed` 標記**：交錯整句候選走 final commit 路徑（永不鎖段），尾字以 `consumed_keys` 為起點附加，修正奇數鍵長重覆附加 bug（`api ` → `API` 而非 `APIi`）。
* **CLI 同步（`rust/crates/rimex-cli`）**：`type` 模式共用 `find_interleaved_split`，實測 30 鍵整串 37 ms 出 `今天可以用RustDesk來遠端操作嗎` Top-1。
* **中英出字內部自動空格（`apply_pangu_internal`）**：单次混合出字内部的 CJK↔拉丁边界也套用 Pangu 空格（`今天可以用RustDesk來遠端操作嗎` → `今天可以用 RustDesk 來遠端操作嗎`），与既有跨次出字空格（`apply_auto_space_en`）整合于 `finalize_commit`，幂等不重复加空格；GUI/CLI 同步生效，受 `auto_space_en` 开关控制。
* **驗證**：Python **40/40**、Rust **26/26**（含 2 個新交錯串流整合測試）全過；`rimex-win.exe`（800 KB）PE 資安匯入表複驗通過（0 網路 DLL、0 `advapi32`、0 跨進程注入 API）。

---

## 七之二、簡中殘留稽核與冷僻字表净化（2026-12-17）

**目的**：确认 v2 纯繁中语料升级后没有残存的简中语料，并防止清理时误杀合法繁中异体字。

**稽核结果（OpenCC t2s/s2t 双问逐字判别）**：
* **语料（data_v2/train.txt、1.24 亿字）**：主体极干净——於 99.1%、後 99.0%、黨 98.3% 正体主导；少量残留为 于(→於)、党(→黨)、卧(→臥)、余(→餘) 等（占比 <11%），源于 `is_pure_taiwan_traditional` 的 s2t diff≤1 放行规则与 `_SIMPLIFIED_ONLY_CHARS`（~129 字）未覆盖 党/于/卧/余。
* **词表（7,768 字）**：多为合法繁中异体（吃/群/床/秘/丑/游/采/托/伙/斗/征/范…），非残留；模型实测偏好正体（`yu`→於 Top-1、`wo`→臥入榜）。
* **essay 词库（Rime 18.7 万词）、tw_entities（1,137）、xiaohe_priors**：干净（仅合法异体字）。
* **冷僻字保底表（RMXA，源自 CC-CEDICT 的 terra_pinyin）**：**唯一明显污染**——19,568 字中含 **2,374 个简中**（仅靠 ~129 字列表过滤）。

**修复（`src/rimex/export.py` + `src/rimex/data_prep.py`）**：新增 `is_simplified_only_char`（OpenCC t2s 不动点且 s2t 映射到不同正体字即判为简中，覆盖完整 ~2,500 简字集），`build_rare_hanzi_table` 改用此完整筛选。词表字已先排除，故不误杀合法繁中异体。

**效果**：冷僻字表 19,568 → **17,194 字**，简中 2,374 → **0**；黄金向量不变（案例未触及冷僻字）；Rust **27/27**、Python **40/40**、golden verify 全 PASS。语料残留影响极低（正体主导、免重训），如需彻底清除可日后搭配重训做语境感知清洗（切忌盲目替换，免误杀 皇后/里程/游泳/北斗/兴高采烈 等合法正体）。

---

## 七之三、简中语料清洗重训与 beam 调整（2026-12-17）

**语境感知清洗**：对 `data_v2/train.txt`・`val.txt` 套用选择性 OpenCC `s2tw`，只转换高置信残留字「党卧于余后只占里雇为表背伙采划斗」（共 25,022 字、0.02%），**排除 干／托** 以避免 干擾→幹擾、托盤→託盤 误杀；保留 台／游／采（精采・興高采烈）／北斗／游泳 等合法正体。重建 `train.bin`・`val.bin`（UNK rate 0.004% 不变）。

**重训**：26M 老师（d512/L8/H8/ffn1152, dropout 0, epochs 2）val_loss **3.2423 → 3.2314**；蒸馏 8M 学生（d256/L8/H4/KV2/ffn768）val_loss **3.4092 → 3.4026**。重新导出全部 `.rmx` + `assets.rmx` + 黄金向量。

**beam 12 → 14**：重训后「悠遊卡」(yzyzka) 掉出候选——「悠」在「yz」仅排 #14，beam=12 在第一音节即剪枝。beam 提升到 14 后悠遊卡回到 #1（同步调整 GUI 默认、CLI、测试、release 与 portable ini）。benchmark（tw_200）：Top-1 62.50%→**63.00%**、Top-5 76.50%→**76.50%**、Char 93.36%→**93.77%**、latency 3.06→3.43 ms/syl。

**冗余 revert**：曾尝试为悠遊卡加「实体 2 字前缀 boost」（`tw_entities.py` PREFIX_WEIGHT），实证 beam=14 单独即可修复（无前缀下悠遊卡仍 #1），故前缀改动**已 revert**，保持资产精简（essay phrases 187,326）。

**验证**：Rust **27/27**、Python **40/40**、golden verify 全 PASS；悠遊卡 #1、混合英文 `今天可以用 RustDesk 來遠端操作嗎` #1、Pangu 中英自动空格均正常；`rimex-win.exe` PE 稽核通过。

---

## 七之四、v0.3.3：嘸蝦米方案與選單重整（2026-12-21）

**嘸蝦米（Boshiamy）新方案**：以 jdh8 GPLv3+ ibus-table 為底，`tools/build_boshiamy_golden.py` 只收 `freq==100` 全碼 + 單鍵 `freq==99`，生成 `exports/boshiamy.tsv` golden core（29,116 條、碼→字 1:1 零同碼、詞表覆蓋 98.63%）。Rust 核心新增 `boshiamy.rs`（TSV 索引 + 變長碼 DP 切分），解碼器泛化為「每位置候選清單」，全單元候選皆 1 時短路跳過 beam。預設方案仍為小鶴雙拼。

**中間字修正**：解碼器收集所有前綴長度（前 k 音節 top-3）的候選，翻頁選含修正字的前綴即可逐段鎖定，不必從第一個音節逐字鎖。

**選單重整**：托盤選單平鋪（子選單在 Windows 11 渲染異常，已回退），方案順序小鶴 → 嘸蝦米 → 注音 → 全拼，切換鍵 Ctrl+Space 優先；容錯／注音容錯加作用範圍標籤與灰階；模型人工標籤；候選條加操作提示、移除預覽括弧、統一「送出」用字。

**修復**：`IDM_SCHEME_BOSHIAMI` 漏 import 導致 match catch-all 綁定吞掉後續 arm（含「結束」），已補上；退出路徑保留 `PostQuitMessage`。

**驗證**：Python **44/44**、Rust **30/30**（core）+ **4/4**（win）；`rimex-win.exe`（x86_64-pc-windows-gnu）與 `rimex-cli` 重建通過。

---

## 七之五、v0.3.4：增量 beam 解碼與共享 context KV（2026-12-21）

**問題**：互動式打字時每按一個鍵都從頭重解全部已打音節（O(n) forwards），且每次 refresh 都重新配置並歸零 44 MB（8M）／176 MB（26M）KV、把 context 複製到每個 beam、每步 `gather_beams` 複製整段 KV。實測按鍵 refresh 高達 **32 ms／鍵（8M）／108 ms／鍵（26M）**。

**重構**：① **共享 context KV**——context 只存一份、beam 直接讀取，只有新打的字進 per-slot suffix，消除 clone／replicate context；② **slot 間接化**——`gather_beams` 只 permute slot 對照表，同一 parent 的多個 child 只複製 suffix；③ **持久 scratch**——`RollingContextSession` 持有可重用的 `beam_kv`／`tmp_kv`；④ **增量 beam 狀態**——每鍵只前進一個音節（O(1) forward），半個音節的鍵零 forward，Backspace 用 step snapshot 截斷重擴，locked 前綴 forward 以 `(ctx_version, locked_text)` 快取。另將 ThreadPool 平行化門檻收緊為 `rows >= 512 && batch >= 2`（單 token forward 降單執行緒）。

**效果（bit-exact，eval 準確率與黃金向量不變）**：按鍵 refresh **32 → 2.2 ms／鍵（8M，14.5×）／108 → 5.2 ms／鍵（26M，20×）**，整句 628 → 43 ms（8M）／2,128 → 101 ms（26M）。新增 `incremental_decode_matches_from_scratch` 回歸測試與 `examples/keystroke_bench.rs`。

**評估後未採用**：候選受限 lm_head（Top-1 63.0% → 31.5%，受限 softmax 抹掉場外質量）、預反量化 lm_head（eval 變慢）、8M→26M 模型串聯 cascade（互動粒度下升級太頻繁，Top-1 無提升且更慢），均以 A/B 實測否決。

**驗證**：Rust **31/31**（core）+ **4/4**（win）、Python **44/44**、黃金向量 **PASS**；`rimex-win.exe`（x86_64-pc-windows-gnu）與 `rimex-cli` 重建通過。

---

## 八、後續待辦與開源路線圖

### 短期（日常手感打磨）
- [ ] **Windows 候選框體驗微調**：Chrome / Electron / VS Code 游標位置優化（安全唯讀 UIA 支援）、字體與配色微調。
- [ ] **中英無縫混打與模糊音**：支援無需切 `Shift` 的英文單字直出／補全，及可選台灣模糊音（`zh/z`、`ch/c`、`sh/s`、`en/eng`、`in/ing`）。
- [ ] **錯題本收集與個人化離線微調**：於非無痕模式自動收集改選錯題（含 Backspace 撤回防污染），定期跑 10 秒離線 LoRA / 個人微調。

### 中期（跨平台與開源發布）
- [ ] **Linux Fcitx5 原生 Addon**：直接連結現有 `librimex_core.so` C ABI，並串接 `SurroundingText` 游標前文。
- [ ] **GitHub 開源整理**：
  - 補齊 `LICENSE`（GPL-3.0）與 `THIRD_PARTY_LICENSES.md`（標註公開語料與 Rime `essay.txt` LGPL-3.0 / `terra_pinyin` CC-BY-SA 3.0 授權）。
  - 撰寫中英雙語 `README.md`、錄製打字 Demo GIF、整理 GitHub Actions 自動建置與 Release 打包（模型與 `assets.rmx` 透過 Release / HuggingFace 發布）。
- [ ] **macOS（InputMethodKit）與 iOS 延伸**：沿用同一顆 `rimex-core` Rust 靜態庫。
