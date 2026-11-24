# Changelog

格式參考 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.1.0/)，版本號遵循 [SemVer](https://semver.org/lang/zh-TW/)。

## [Unreleased]

### Fixed

- CI：測試步驟不再重新同步環境（避免安裝 TensorRT 把磁碟用完）；Reinhard 對 OpenCV 的測試容許 OpenCV 在 Linux 上於最暗像素產生的 NaN。

### Removed

- 展示頁 `showcase/`（LOD、ROD 兩頁、FastAPI server、React 前端、匯出流程）。專案回到研究階段。
- 依賴 `fastapi`、`uvicorn`，dev 依賴 `httpx`；CI 的前端建置 job。

### Changed

- 版控範圍：`runs/` 只追蹤每個 run 的 `run.json`、`config.json`、`metrics.json`、`git.json`、`environment.json`，成績隨 repo 走；`weights/yolo26l.pt`、`weights/yolo26n.pt`（ultralytics 會下載的預訓練權重）改為 ignore 並從版控移除。資料集仍一律不進版控。
- 研究用得到的模組搬進核心套件：
  - `showcase/common/metrics.py` → `rmvaes/eval/metrics.py`
  - `showcase/common/detection.py` → `rmvaes/eval/detection.py`，並加入原本在 LOD 匯出裡的 `load_class_names()`、`read_yolo_gt()`
  - `showcase/lod/sci_pp.py` → `rmvaes/baselines/sci_pp.py`
  - `showcase/lod/pairing.py` → `rmvaes/datasets/lod.py`（拿掉依賴展示頁設定的 `paired_image_count()`）

### Added

- 實驗管理工具定案（issue #1）：Hydra（設定）、MLflow（紀錄，本機 SQLite）、檔名清單加 sha256（資料版本）。新增依賴 `mlflow>=3.7`；`.gitignore` 加入 `runs/`、`outputs/`、`multirun/`。使用約定見 `docs/STATUS.md` 決策紀錄。
- `tests/test_detection.py`：YOLO 標註讀取與類別對應。
- `tests/test_experiment.py`：檢查 run 資料夾裡哪些檔案會進版控。
- `rmvaes/experiment/`（issue #2）：`start_run()` 為每次實驗建立 `runs/<日期>-<名稱>/`，記錄設定、git commit 與未提交的修改、軟硬體版本、權重與 engine 的 SHA-256、指標與 log，並同步到 MLflow（本機 SQLite）。格式見 `docs/ARCHITECTURE.md`。
- `rmvaes.paths.RUNS_DIR`。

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
