# Changelog

格式參考 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.1.0/)，版本號遵循 [SemVer](https://semver.org/lang/zh-TW/)。

## [Unreleased]

### Changed

- 兩個展示頁改成給專題評審看的版面：開頭先講結論並列出重點數字，接著是精選案例、三種流程逐張比較（偵測框改用 SVG 畫在全解析度圖上，可疊上正確答案）、前後拖曳對照、方法圖解、完整指標。兩頁之間有導覽列。
- 重新匯出的按鈕與路徑資訊收進右下角的操作員面板。
- ROD 頁首不再顯示「每幀前處理時間（中位數）」，頂部數字卡改為三張。

### Added

- LOD 頁首的「開始處理」按鈕：開啟確認視窗，可選 4／12／50／全部或自訂張數（預設 4），顯示進度條，完成後可直接跳到結果；失敗時保留原本的結果。網址帶 `#run` 可直接開啟視窗。
- 簡報模式：深色全螢幕，鍵盤切換、自動播放，網址帶 `#present` 可直接開啟。
- `present.build()` 新增 `headline`、`featured`；LOD 的每個 case 新增 `views`、`found`；新增 `metrics.count_matches()`。

### Fixed

- 流程圖的箭頭頭部跑到頁面頂端（`.head` CSS class 撞名）。

## [0.2.0] - 2026-11-17

### Changed

- 核心程式改成 `rmvaes/` 套件：`config`、`paths`、`io`、`tonemap`、`enhance`、`segmenter`、`pipeline`、`batch`、`benchmark`、`datasets/rod`。新增唯一入口 `process_batch()`，回傳 `PipelineResult`。
- 命令列入口移到 `scripts/`：`main_gpu.py` 改為 `scripts/run_pipeline.py`（新增 `--input`、`--output` 等參數），`export_sem_engine.py` 改為 `scripts/export_engine.py`，`visualize.py` 改為 `scripts/benchmark.py`。
- 展示頁分成 `showcase/common`、`showcase/lod`、`showcase/rod`。啟動方式改成 `python -m showcase.lod` 和 `python -m showcase.rod`；兩個 FastAPI server 合併為一個共用工廠。
- 權重集中到 `weights/`；LOD 的兩個偵測器移到 `weights/detectors/`。
- 匯出結果移到 `showcase/output/lod/` 和 `showcase/output/rod/`。
- `third_party/SCI` 改成 git submodule。
- `.docs/` 改名為 `docs/`。

### Removed

- Gradio 版展示頁，以及 `gradio` 依賴。

### Fixed

- TensorRT I/O buffer 若先在 `inference_mode` 底下建立，mask 執行緒寫入時會拋出例外。

### Added

- pytest 測試（tonemap 與 OpenCV 等價、融合、mAP、配對、ROD 解碼、FastAPI、GPU 雙 stream 等價）。
- `scripts/regression.py` 逐位元回歸檢查。
- `CLAUDE.md`、`docs/ARCHITECTURE.md`、`docs/STATUS.md`、GitHub CI 與 issue / PR 範本、`.gitattributes`。

## [0.1.0] - 2026-11-11

- GPU 版 RM-VAES 管線（TensorRT FP16、雙 CUDA stream），LOD 與 ROD 展示頁。
