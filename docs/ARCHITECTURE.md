# 架構

這份文件說明程式怎麼分層、資料怎麼流動，以及要擴充時該改哪裡。演算法背景與實驗數字請看 `README.md`。

## 分層

```mermaid
flowchart LR
  subgraph core["rmvaes/（核心套件）"]
    config & paths
    io --> pipeline
    tonemap --> pipeline
    enhance --> pipeline
    segmenter --> pipeline
    pipeline --> batch
    pipeline --> benchmark
    datasets["datasets/：rod、lod"]
    eval["eval/：metrics、detection"]
    baselines["baselines/：sci_pp"]
    experiment["experiment/：run、environment"]
  end
  scripts["scripts/*"] --> core
  baselines -. importlib .-> sci["third_party/SCI (submodule)"]
```

依賴只能往箭頭方向走：`rmvaes` 不 import `scripts`。`pipeline` 不依賴 `eval`、`baselines`、`datasets`、`experiment`；評估、對照方法與實驗紀錄是管線之外的工具，改它們不會影響管線輸出。

## 核心管線（`rmvaes/pipeline.py`）

`process_batch(hdr, model, *, profile=False, previews=False) -> PipelineResult` 是唯一入口。輸入是 `(N, 3, H, W)` float32 RGB，值在 `[0, 1]`。`PipelineResult` 包含：

| 欄位 | 內容 |
| --- | --- |
| `fused` | 最終 LDR，`(N, 3, H, W)`，`[0, 1]` |
| `clahe` | 只供顯示：CLAHE 分支再經 Reinhard（`previews=True` 才有） |
| `mask` | 二值暗區遮罩 `(N, 1, H, W)`，1 = 暗（`previews=True` 才有） |
| `stages` | 各階段 ms，key 依序為 `STAGE_NAMES`（`profile=True` 且在 CUDA 上才有） |
| `wall_ms` | 整段的 GPU 牆鐘時間 |

在 CUDA 上的執行方式：

```
caller stream ──┬─► mask stream（worker 執行緒，私有 MemPool）
                │     Linear TM → letterbox(CPU) → TensorRT → 雙線性還原 → argmax → 高斯模糊
                └─► CLAHE stream（主執行緒）
                      RGB → YCbCr → Y 通道 CLAHE → RGB
caller stream ◄── 兩條都結束 ── GASGB-Fusion → Reinhard
```

- Kornia 的 CLAHE 會卡住呼叫它的執行緒，所以 mask 分支放在另一條執行緒，兩條 stream 才真的重疊。
- mask 分支用私有的 `torch.cuda.MemPool`。若共用預設 pool，配置器會讓兩條 stream 互相等待。
- CPU / MPS 改走 `_process_batch_sequential`，它同時是數值上的參考實作。不過分割器只支援 CUDA，所以實際上必須有 NVIDIA GPU。
- `process_batch_gpu`、`process_batch_profiled`、`process_batch_show` 是為了相容舊呼叫者保留的薄包裝。

### 分割器（`rmvaes/segmenter.py`）

- `.pt` 權重只拿來讀類別名稱，以及推出 `.engine` 的路徑（兩者放在同一個資料夾）。真正推論走 TensorRT `execute_async_v3`，跑在呼叫者目前的 stream 上。
- engine 由 `scripts/export_engine.py` 產生：dynamic、FP16、**輸出 logits 而不是 class map**。Ultralytics 在 TensorRT 10 預設會把 argmax 編進 engine；export 腳本用 patch 關掉這個行為，這樣才能先做雙線性還原、再取 argmax，和 `YOLO.predict()` 的結果一致。
- letterbox 使用 `rect=True` 的最小 stride 對齊矩形（不是 640×640 正方形），resize 在 CPU 上用 OpenCV 做，和量測參考遮罩時的條件相同。
- I/O buffer 一律在 `inference_mode(False)` 底下配置（理由見程式註解）。

### 色調映射（`rmvaes/tonemap.py`）

- `linear_tm_gpu` 等同 OpenCV `createTonemap`：逐張 min-max，再套 gamma。
- `reinhard_tm_gpu` 等同 OpenCV `createTonemapReinhard`，差別只在亮度權重用正確的 RGB 順序。OpenCV 會把 BGR 資料當成 RGB 來算灰階。`tests/test_tonemap.py` 會鎖住這兩項等價性。

## 實驗紀錄（`rmvaes/experiment/`）

工具組合與理由見 `docs/STATUS.md` 決策紀錄（2026-11-24）：Hydra 管設定，MLflow（本機 SQLite）加 run 資料夾管紀錄。**run 資料夾是事實來源**，MLflow 只是比較用的檢視；資料庫壞了或刪掉，都能從 run 資料夾重建。

```python
from omegaconf import OmegaConf
from rmvaes.experiment import start_run

with start_run(name="lr-seed0", experiment="main-table",
               config=OmegaConf.to_container(cfg, resolve=True),
               files={"dataset_manifest": manifest_path}) as run:
    ...  # 訓練、評估
    run.log_metrics("test", overall={"map50": 0.632}, per_class={"car": {"map50": 0.81}})
```

每次 run 寫到 `runs/<YYYY-MM-DD>-<name>/`。其中 `run.json`、`config.json`、`metrics.json`、`git.json`、`environment.json` 進版控，讓成績跟著 repo 走、換電腦也看得到；`git.diff`、`run.log`、權重、預測結果，以及 `runs/mlflow.db` 只留在本機（規則在 `.gitignore`，`tests/test_experiment.py` 會檢查）：

| 檔案 | 內容 | 何時寫 |
| --- | --- | --- |
| `run.json` | 名稱、experiment、`status`（`running` / `finished` / `failed`）、開始與結束時間（本地時區）、耗時、命令列、tags、錯誤訊息 | 開始時寫 `running`，結束時更新 |
| `config.json` | 解析後的完整設定，必須能轉成 JSON | 開始 |
| `git.json` | `commit`、`branch`、`dirty`、`untracked`（未追蹤檔案的清單，**不含內容**） | 開始 |
| `git.diff` | 相對 `HEAD` 的未提交修改；乾淨時是空檔 | 開始 |
| `environment.json` | Python、作業系統、套件版本、CUDA / cuDNN / 驅動 / GPU，以及 segmenter 權重、TensorRT engine、`uv.lock` 與 `files=` 指定檔案的 SHA-256 | 開始 |
| `metrics.json` | `{split: {overall: {...}, per_class: {類別: {...}}}}`；值是數字或 `null` | `log_metrics()` |
| `run.log` | 這個 run 期間的 Python logging（含 ultralytics）；`print` 不會進來 | 全程 |

設計規則：

- **不覆蓋結果。** 資料夾已存在、或同一個 split 的指標寫第二次，都會直接丟例外。要重跑就換名字（例如加 seed）。
- **名稱與 experiment 沒有預設值。** 名稱只能用英數字與 `. _ = -`。
- **先寫檔、再同步 MLflow。** MLflow 在 run 開始時就開啟（所以 ultralytics 的訓練曲線會進同一筆），tracking URI 一律明確設成 `sqlite:///runs/mlflow.db`，並同步設定 `MLFLOW_TRACKING_URI` 與 `MLFLOW_KEEP_RUN_ACTIVE=1`，離開時還原。ultralytics 的 callback 會沿用已開啟的 run，但訓練結束時會呼叫 `mlflow.end_run()`，除非設了後者；沒設的話，訓練後才寫的指標會悄悄開出第二筆 run。ultralytics 也會用自己的訓練參數呼叫 `log_params`，若和設定的鍵同名但值不同，MLflow 會拒絕，接訓練腳本（#5）時要留意。params 是攤平後的設定（`clahe.clip`），指標名稱是 `<split>/overall/<name>` 與 `<split>/class/<類別>/<name>`，tags 有 `git.commit`、`git.dirty`、`run_dir`。
- **新增的檔案預設不進版控。** 訓練或評估腳本放進 run 資料夾的其他東西（權重、預測圖、曲線圖）都會被擋下；真的要追蹤某個小檔，到 `.gitignore` 加一行例外。
- **`status` 停在 `running`，但程序已不在了**，代表被中斷（當機或手動結束）；例外會寫成 `failed`。
- **`dirty` 為真時，只靠 commit 重現不了。** 未追蹤檔案的內容不在 `git.diff` 裡，要先 commit 再跑正式實驗。
- 看比較表：`uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db`（http://127.0.0.1:5000）。

## 評估與對照方法

### 偵測評估（`rmvaes/eval/`）

- `detection.predictions_for(model, source, conf, device)`：跑 Ultralytics YOLO，回傳 `{cls, conf, xyxy}`（像素座標）。`map_names=True` 時把 COCO 類別改成 LOD 名稱（`motorcycle` → `motorbike` 等）。
- `detection.load_class_names(data.yaml)`、`detection.read_yolo_gt(label, names)`：讀 YOLO 標註，回傳正規化座標的 `{cls, xyxy, normalized}`。
- `metrics.score_detector(records, prediction_key, size_key)`：每筆 record 需要 `id`、`gt`（正規化）、`prediction_key` 欄位（像素座標），以及 `size_key` 欄位 `(width, height)`。回傳 `map50`、`map50_95`、`precision`、`recall`、`f1`。mAP 是 101 點插值；P / R / F1 是 IoU 0.5 下各類別平均，取平均 F1 最高的信心。計分時偵測信心要從很低（例如 0.001）開始，PR 曲線才完整。
- `metrics.count_matches`、`metrics.percentile`：單張找到幾個物件、延遲百分位數。

### 對照方法（`rmvaes/baselines/`）

- `sci_pp`：SCI++（TPAMI 2025）。用 importlib 載入 `third_party/SCI/TPAMI/model.py` 的 `Finetunemodel`，權重是 submodule 內的 `weights_1_3500.pt`。`enhance_bgr()` 回傳還原影像與 forward 時間（CUDA Event）。上游程式不要修改。

## 擴充指南

| 想做的事 | 要改的地方 |
| --- | --- |
| 改 CLAHE、σ 等超參數 | `rmvaes/config.py`。這算演算法變更：重新 record regression，並更新 STATUS 決策紀錄 |
| 讓超參數隨場景調整（論文後續工作） | 在 `rmvaes/enhance.py` 新增函式，從 `pipeline.py` 傳參數進去；預設值要能重現現在的輸出 |
| 新的輸入格式（例如影片、其他 RAW） | 在 `rmvaes/datasets/` 新增 reader，回傳 `(3, H, W)` float32 RGB `[0, 1]` |
| 新增一個對照方法 | 在 `rmvaes/baselines/` 新增模組，介面比照 `sci_pp`（`load_model`、`warmup`、`enhance_bgr` 回傳影像與毫秒）；上游程式放 `third_party/` 當 submodule |
| 新增 run 要記錄的東西 | 在 `rmvaes/experiment/environment.py` 加收集函式，由 `run.start_run` 寫成檔案；需要雜湊的檔案先用 `files=` 傳入，不必改程式 |
| 新增一個評估指標 | `rmvaes/eval/metrics.py` 寫純函式，並在 `tests/test_metrics.py` 補測試 |
| 換分割模型 | 把 `.pt` 放進 `weights/`，執行 `scripts/export_engine.py`；類別名稱裡必須有 `dark` |
