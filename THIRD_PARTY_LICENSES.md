# Third-Party Licenses & Data Attributions

The **source code** in this repository (`src/rimex/`, `rust/`, `tests/`, `docs/`) is licensed under the **GNU General Public License v3.0 (GPL-3.0)** (see [LICENSE](LICENSE)).

The Rust runtime crates (`rimex-core`, `rimex-cli`, `rimex-win`) have **zero external crate dependencies** (Rust `std` only).

When building optional binary asset bundles (`exports/assets.rmx`) or training/distilling model weights (`*.rmx`), the pipeline references the following third-party open data sources. If you redistribute prebuilt `assets.rmx` or trained model weights in GitHub Releases, please comply with their respective terms:

## 1. Lexicon & Rare Hanzi Assets (`assets.rmx`)
* **Rime Essay (`essay.txt`)** — Rime Input Method Engine (`rime/rime-essay`)
  * Used to extract common 2–4 character Traditional Chinese phrase cohesion weights (`185,812` entries).
  * License: **GNU Lesser General Public License v3.0 (LGPL-3.0)**
* **Terra Pinyin (`terra_pinyin.dict.yaml`)** — Rime / CC-CEDICT (`rime/rime-terra-pinyin`)
  * Used to construct the 22,344-character single-syllable rare Hanzi fallback table.
  * License: **Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)**

## 2. Public Traditional Chinese Training Corpora (Optional Pretraining Pipeline)
The Python training scripts (`src/rimex/data_prep.py`) stream public HuggingFace datasets when reproducing model training from scratch:
* `yuhuanstudio/PTT-pretrain-zhtw`
* `Riyuechang/PTT-Corpus-100K_Gossiping-1400-39400`
* `jed351/Traditional-Chinese-Common-Crawl-Filtered` (Taiwan `.tw` domains filtered)

## 3. Python Development Dependencies (Training / Export Only, Not Bundled in Rust Runtime)
* PyTorch, NumPy, `pypinyin`, `opencc-python-reimplemented`, HuggingFace `datasets` & `huggingface_hub`, `pytest`, `tqdm` — used strictly offline for training, distillation, evaluation, and `.rmx` binary export.
