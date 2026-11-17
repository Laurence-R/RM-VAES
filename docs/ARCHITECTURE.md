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
    datasets_rod["datasets/rod"]
  end
  scripts["scripts/*"] --> core
  subgraph sc["showcase/"]
    common["common/：server 工廠、drawing、metrics、payload、detection"]
    lod["lod/：export、present、server、sci_pp、pairing"]
    rod["rod/：export、present、server"]
    web["web/：React (Vite)"]
  end
  lod --> common
  rod --> common
  sc --> core
  lod -. importlib .-> sci["third_party/SCI (submodule)"]
  web -- "/api/*、/media/*" --> lod
  web -- "/api/*、/media/*" --> rod
```

依賴只能往箭頭方向走：`rmvaes` 不 import `showcase` 或 `scripts`；`showcase/common` 不 import `lod` 或 `rod`。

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

## 展示頁（`showcase/`）

每個頁面都由三個部分組成：

1. **export**（`showcase/<page>/export.py`）：跑模型，把圖寫到 `showcase/output/<page>/images/`，最後寫出 `manifest.json`。可以獨立用 `python -m showcase.<page>.export --limit N` 執行。
2. **present**（`showcase/<page>/present.py`）：讀 manifest，組成頁面要的 JSON（`build()`）。只做格式轉換，不跑模型。
   頁面給評審看的欄位：`headline`（摘要卡片用的原始數值）、`featured`（精選案例的 index）。LOD 的每個 case 另外有 `views.{baseline,sci,ours}`（全尺寸圖的 URL、`size`、像素座標的 `pred` 與 `gt`，由前端用 SVG 畫框）和 `found`（各流程以 IoU 0.5 找到的正確物件數，見 `metrics.count_matches`）。
3. **server**（`showcase/<page>/server.py`）：呼叫 `showcase.common.server.create_app(PageSpec(...))`。`python -m showcase.<page>` 用來啟動。

### 前端（`showcase/web/src/`）

- `shared.jsx`：兩頁共用的元件，包括頁首導覽、數字卡、`BoxImage`（SVG 畫框）、`CompareSlider`、`CasePicker`、`HowItWorks`、`LatencyBars`、`Presenter`（簡報模式，處理鍵盤與全螢幕）、`OperatorPanel`（重新匯出）。
- `App.jsx`（LOD）、`rod.jsx`（ROD）：各頁的版面與文案。網址帶 `#present` 會直接開啟簡報模式。
- 兩頁在不同的埠（7860 / 7861），頁首的導覽連結用 `location.hostname` 加上對方的埠號。

### HTTP API（兩頁相同）

| 方法 | 路徑 | 說明 |
| --- | --- | --- |
| GET | `/api/showcase` | `present.build()` 的結果；匯出進行中時，`status` 會換成目前的進度訊息 |
| GET | `/api/progress` | `{running, ok, done, total, message}` |
| POST | `/api/run` | body `{"limit": n}`。同時只允許一個 run，重複呼叫回 409；跑完回傳新的 payload |
| GET | `/media/{path}` | manifest 所在資料夾底下的檔案；路徑跳出這個資料夾時一律回 404 |
| GET | `/` | `web/dist/index.html`（LOD）或 `rod.html`（ROD） |

### LOD manifest（`showcase/output/lod/manifest.json`）

`protocol`：

- `source`：`export` 或 `fixture`。
- `conf`：信心閾值。
- 指標：`{map50, map50_95, precision, recall, f1}_{left, sci, right}`，值在 `[0, 1]`；沒有標註時為 `null`。
- `fps_sci`。
- `latency`：`{n, p50_ms, p99_ms, stages[{name, p50_ms, p99_ms}], chart, resources}`。
- `exported_count`、`paired_count`、`limit`。

`images[]`：

- `id`：配對編號。
- 全尺寸圖：`left_image`（ISP LDR）、`sci_image`、`right_image`（RM-VAES 輸出）、`clahe_image`、`mask_image`。
- 頁面用的縮圖：`*_view`、`*_det_view`、`hdr_view`。
- 偵測框：`gt` 為正規化座標的 xyxy；`pred_left`、`pred_sci`、`pred_right` 為像素座標，已依 `conf` 過濾。
- 時間：`wall_ms`（RM-VAES）、`sci_ms`。

`left` = Baseline（`rgb-dark.pt`）、`sci` = SCI++ → `rgb-dark.pt`、`right` = Ours L-R（`ours.pt`）。

### ROD manifest（`showcase/output/rod/manifest.json`）

`protocol`：`limit`、`available`、`exported`、`conf`、`width`、`height`、`full_scale`、`bit_depth`、`skipped`、`detector`、`latency`。

`images[]`：

- 全尺寸圖：`linear_image`、`clahe_image`、`mask_image`、`fused_image`。
- 頁面用的縮圖：`hdr_view`、`linear_view`、`linear_det`、`clahe_view`、`mask_view`、`fused_view`、`fused_det`。
- 偵測框：`pred_linear`、`pred_fused`，類別名稱保留偵測器原本的 COCO 名稱。
- `wall_ms`、`full_scale`、`bit_depth`。

## 擴充指南

| 想做的事 | 要改的地方 |
| --- | --- |
| 改 CLAHE、σ 等超參數 | `rmvaes/config.py`。這算演算法變更：重新 record regression，並更新 STATUS 決策紀錄 |
| 讓超參數隨場景調整（論文後續工作） | 在 `rmvaes/enhance.py` 新增函式，從 `pipeline.py` 傳參數進去；預設值要能重現現在的輸出 |
| 新的輸入格式（例如影片、其他 RAW） | 在 `rmvaes/datasets/` 新增 reader，回傳 `(3, H, W)` float32 RGB `[0, 1]` |
| LOD 頁加一個比較方法 | `showcase/lod/export.py`：多跑一條流程，寫入 `<metric>_<key>` 與 `pred_<key>`；`present.py` 的 `metric_rows`、`_case`；`web/src/App.jsx` |
| 新增一個展示頁 | 建 `showcase/<name>/`，裡面放 `settings`、`export`、`present`、`server`、`__main__`，server 用 `create_app(PageSpec(...))`；在 Vite 加一個 entry |
| 換分割模型 | 把 `.pt` 放進 `weights/`，執行 `scripts/export_engine.py`；類別名稱裡必須有 `dark` |
