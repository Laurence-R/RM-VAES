# RM-VAES

基於 HDR-LDR 混合架構之即時機器偏好視覺輔助增強系統

**R**eal-Time **M**achine-Preferred **V**isual **A**ssistance and **E**nhancement **S**ystem for HDR-LDR Hybrid Architectures

儲存庫：<https://github.com/Laurence-R/RM-VAES>

本儲存庫實作 RM-VAES。它是給夜間自動駕駛用的影像前處理系統：輸入 16-bit HDR，輸出適合既有物件偵測器的 8-bit LDR。優化目標是機器感知，神經網路只負責標出低光區域，像素本身由可解釋的傳統算法修改。內容對應 IMP2026（2026/12/12）投稿全文，全文見 [`docs/IMP2026中文全文 (去識別版).pdf`](<docs/IMP2026中文全文%20(去識別版).pdf>)。

> 開發者與 AI agent：先讀 [`CLAUDE.md`](CLAUDE.md)（工作規則、程式結構），再看 [`docs/STATUS.md`](docs/STATUS.md)（下一步與已知問題）。

關鍵詞：自動駕駛、即時、LDR、HDR、機器視覺感知

## 要處理的問題

夜間道路上，車載相機經過 ISP 得到的 LDR 影像容易截斷。暗處變成死黑、亮處變成死白，光線與邊緣無法還原。現有偵測器多半用日間 LDR 資料訓練，夜間會有明顯的領域落差。夜間 HDR 又少、標註貴，很難靠重訓偵測器解決。

常見低光增強網路（LLNet、EnlightenGAN、ZeroDCE / ZeroDCE++、SCI / SCI++）有另外兩個限制。它們的結構與損失假設輸入是 LDR，不接受 HDR。它們也直接生成像素，決策難追溯，和 ISO 21448（SOTIF，預期功能安全）重視的可驗證性不容易對齊。針對人眼視覺品質優化的影像，也不保證對下游偵測器更好。

和偵測器聯合訓練的神經色調映射能把目標轉到機器感知，但前處理綁死某一個偵測器。感測器或偵測架構一換，整條管線就要重訓。

## 系統架構

RM-VAES 全程在 32-bit 浮點數域處理 HDR。暗部遮罩與全圖 CLAHE 分成兩條支線同時進行，匯合後再做 Reinhard 色調映射。神經網路不改像素。

![RM-VAES 系統流程](docs/architecture.png)

1. **載入。** 讀入 16-bit HDR，轉成 float32。本儲存庫把 `uint16` 除以 65535，得到 `[0, 1]`。

   輸入需要在 `[0, 1]` 裡分布得夠開：CLAHE 與暗區遮罩的結果會隨曝光改變。LOD 的 16-bit RAW 直接除以 65535 即可；ROD 這類 24-bit 資料要先做白點正規化（依百分位數決定白點、截掉更亮的值，相當於自動曝光），否則暗畫面的內容可能完全消失。這一步是本儲存庫後續實驗補充的前處理；論文的偵測實驗只用 LOD，沒有描述它。
2. **Linear 色調映射。** 逐張、逐通道做 min-max，得到 YOLO 能直接吃的 LDR。

   $$C_{LDR}(x)=\frac{C_{HDR}(x)-L_{min}}{L_{max}-L_{min}}$$

3. **低光區域分割。** 以 SBU-Shadow 跨領域微調後的 YOLO26-SEM-DARK 做二元語意分割，每個像素判成 Dark 或 Bright，得到遮罩 $Mask_{dark}$。推論使用 TensorRT FP16。模型只產出遮罩。
4. **全圖 CLAHE。** 從原始 HDR 複製一份，轉到 YCbCr，只對 Y 通道做 GPU CLAHE。全圖增強會放大高光與雜訊，所以不能單獨當輸出。
5. **GASGB-Fusion。** 遮罩先做可分離高斯模糊，硬邊界變成權重圖 $W\in[0,1]$，避免接縫被偵測器當成物體邊緣。再把原始 HDR 的亮處與 CLAHE 後的暗處融合，輸出仍是 HDR。

   $$W = Mask_{dark} * G_{2D}$$

   $$O = I_{HDR}\times(1-W)+I_{CLAHE}\times W$$

6. **Reinhard 色調映射。** 把融合後的 HDR 壓成 8-bit LDR，保留高光紋理。論文以 $L_{out}=L_{in}/(1+L_{in})$ 說明這個算子的壓縮特性。程式對齊 OpenCV `createTonemapReinhard`：min-max、光度適應，再做一次 min-max 與 gamma。

步驟 2–3 與步驟 4 在兩條 CUDA stream 上重疊。CLAHE 讀原始 HDR，不等遮罩。兩條都結束後才做融合與 Reinhard。實作預設如下。

| 參數 | 值 |
| --- | --- |
| 採用組合 | L-R：遮罩分支用 Linear，融合後用 Reinhard |
| CLAHE clip limit | 2.0 |
| CLAHE tile | 16 × 16 |
| 高斯模糊 σ | 7 |
| 分割輸入邊長 | 640 |
| 批次 | 每 32 張載入、處理、寫出後釋放 |

## 實驗

硬體是 RTX 3080 10GB、CUDA 12.6。偵測實驗統一用 YOLO26n 從頭訓練，設定為 epoch 100、batch size 32、image size 640、patience 15。表內數值皆為百分比。

### 資料

偵測比較使用 LOD Dataset。它有成對的 8-bit sRGB 與未白平衡 16-bit HDR，並分成正常曝光與低曝光。

| | RGB-Normal | RGB-Dark | RAW-Normal | RAW-Dark |
| --- | ---: | ---: | ---: | ---: |
| 圖片 | 2230 | 2230 | 2230 | 2230 |
| 訓練 / 驗證 / 測試 | 1561 / 446 / 223 | 同左 | 同左 | 同左 |
| 類別 | 8 | 8 | 8 | 8 |
| 尺寸 | 1200×800 | 同左 | 同左 | 同左 |

### YOLO26-SEM-DARK

日間陰影資料集 SBU-Shadow 先做領域對齊：綠色通道偏移 `beta=100` 並截斷，再降曝，使影像接近未經白平衡的 HDR 偏綠外觀。接著以 YOLO26n-sem 預訓練權重微調，epoch 65、batch size 32、image size 640、patience 15。

| Class | Pixels | mIoU | PixAcc |
| --- | ---: | ---: | ---: |
| All | 187,595,368 | 0.90 | 0.967 |
| Bright | 151,779,456 | 0.96 | 0.980 |
| Dark | 35,815,912 | 0.84 | 0.912 |

Dark 類別 IoU 0.84、像素準確率 91.2%。

### 色調映射怎麼選

在 LOD 上，只用一種色調映射把 16-bit HDR 壓成 LDR，再從頭訓練 YOLO26n。Linear 與 Reinhard 的 mAP 最好，因此遮罩分支用 Linear、最終輸出用 Reinhard。

| 指標 | Linear | Reinhard | Drago | Mantiuk |
| --- | ---: | ---: | ---: | ---: |
| mAP50 | 56.3 | 56.7 | 55.2 | 56.4 |
| mAP50-95 | 33.1 | 32.8 | 32.4 | 32.6 |
| Precision | 67.1 | 72.3 | 74.8 | 71.5 |
| Recall | 49.5 | 48.0 | 45.9 | 47.7 |
| F1 | 57.0 | 57.0 | 56.0 | 56.0 |

### 和既有增強方法比較

後端都是從頭訓練的 YOLO26n。L / R 表示步驟 2 與步驟 6 的順序：L 是 Linear，R 是 Reinhard。本儲存庫的管線是 **L-R**。

驗證集上，R-R 的 mAP50-95、Precision、F1 最高，mAP50 與 ZeroDCE++ 同為 61.9。到了測試集，R-R 和以 LDR 為輸入的方法一起下滑。L-R 在測試集的 mAP50、mAP50-95、Recall、F1 最高，而且高於自己的驗證集結果。

**驗證集**

| 方法 | 輸入 | mAP50 | mAP50-95 | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | LDR | 57.0 | 33.5 | 68.7 | 51.3 | 58.0 |
| CLAHE | LDR | 55.3 | 30.8 | 66.1 | 50.8 | 57.0 |
| ZeroDCE++ | LDR | 61.9 | 36.6 | 71.9 | 53.9 | 61.0 |
| SCI++ | LDR | 61.1 | 35.6 | 69.1 | 54.3 | 60.0 |
| Linear | HDR | 56.3 | 33.1 | 67.1 | 49.5 | 57.0 |
| RM-VAES (L-L) | Hybrid | 58.2 | 33.3 | 73.3 | 49.7 | 59.0 |
| RM-VAES (L-R) | Hybrid | 59.4 | 36.1 | 75.2 | 51.1 | 60.0 |
| RM-VAES (R-L) | Hybrid | 58.7 | 33.9 | 71.1 | 49.8 | 58.0 |
| RM-VAES (R-R) | Hybrid | 61.9 | 37.7 | 78.7 | 52.5 | 62.0 |

**測試集**

| 方法 | 輸入 | mAP50 | mAP50-95 | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | LDR | 55.7 | 31.6 | 67.1 | 51.6 | 58.0 |
| CLAHE | LDR | 54.0 | 29.2 | 61.4 | 48.8 | 54.0 |
| ZeroDCE++ | LDR | 56.0 | 32.0 | 67.7 | 48.7 | 56.0 |
| SCI++ | LDR | 55.6 | 31.4 | 63.3 | 51.0 | 55.0 |
| Linear | HDR | 58.2 | 34.7 | 70.3 | 51.3 | 59.0 |
| RM-VAES (L-L) | Hybrid | 57.0 | 33.0 | 71.0 | 47.3 | 56.0 |
| **RM-VAES (L-R)** | Hybrid | **63.2** | **37.7** | 70.9 | **55.1** | **61.0** |
| RM-VAES (R-L) | Hybrid | 58.1 | 35.0 | 68.0 | 52.0 | 58.0 |
| RM-VAES (R-R) | Hybrid | 58.6 | 34.8 | 75.3 | 51.0 | 59.0 |

相對原始 LDR Baseline，L-R 在測試集的 mAP50 提升 7.5 個百分點（55.7 → 63.2），mAP50-95 提升 6.1 個百分點（31.6 → 37.7）。測試集 Precision 以 R-R 的 75.3 較高。

這組比較是「每種前處理各訓練一個偵測器」。固定偵測器權重、跨資料集，以及車載嵌入式平台上的驗證，仍是後續工作。

### 延遲

在 RTX 3080 上連續處理時，單張前處理約 12–14 ms，中位數 12.3 ms，低於 30 ms 的即時門檻。主要時間花在 CLAHE。階段之間有重疊，各階段相加會大於牆鐘時間。

本機可用 CUDA Event 重測，圖寫到 `benchmark-charts/gpu_pipeline_latency.png`。重測數值會隨 GPU 與 TensorRT engine 改變，論文報告的中位數是 12.3 ms。

## 儲存庫結構

```text
.
├── rmvaes/                  # 核心套件（uv sync 時以 editable 安裝）
│   ├── config.py            #   論文固定超參數：CLAHE、σ、分割輸入邊長、批次
│   ├── paths.py             #   repo 根目錄、weights/、路徑解析
│   ├── io.py                #   HDR 載入、上傳 GPU、寫出 PNG、tensor ↔ BGR
│   ├── tonemap.py           #   Linear 與 Reinhard（對齊 OpenCV）
│   ├── enhance.py           #   CLAHE、遮罩高斯模糊、GASGB-Fusion
│   ├── segmenter.py         #   YOLO26-SEM-DARK 的 TensorRT FP16 推論
│   ├── pipeline.py          #   雙 stream 編排，process_batch() 是唯一入口
│   ├── batch.py             #   整個資料夾分批處理
│   ├── benchmark.py         #   CUDA Event 計時與延遲圖
│   ├── datasets/            #   資料集讀取
│   │   ├── rod.py           #     ROD 無檔頭 24-bit RAW 解碼
│   │   ├── lod.py           #     LOD ldr-dark / raw-dark 依編號配對
│   │   ├── layout.py        #     原始資料集的資料夾結構
│   │   ├── scenes.py        #     比較畫面用的縮圖
│   │   ├── splits.py        #     切分規則（連續編號區塊、guard）
│   │   └── manifest.py      #     清單讀寫與 SHA-256 驗證
│   ├── eval/                #   偵測評估
│   │   ├── metrics.py       #     IoU、AP（101 點）、mAP50 / mAP50-95、P / R / F1
│   │   └── detection.py     #     YOLO 推論、讀 YOLO 標註、COCO → LOD 類別對應
│   ├── baselines/           #   對照方法
│   │   └── sci_pp.py        #     SCI++（TPAMI 2025），載入 third_party/SCI
│   └── experiment/          #   實驗紀錄：每個 run 一個 runs/ 資料夾
├── scripts/                 # 命令列入口
│   ├── run_pipeline.py      #   資料夾 → LDR
│   ├── export_engine.py     #   編出 FP16 TensorRT engine
│   ├── benchmark.py         #   重測延遲並繪圖
│   ├── regression.py        #   逐位元回歸檢查
│   ├── index_datasets.py    #   讀一次資料集：SHA-256 與縮圖
│   └── make_splits.py       #   產生或驗證資料清單
├── data/splits/             # 定案的資料清單（檔名 + SHA-256）；影像不進版控
├── weights/                 # 所有 .pt 權重（engine 也放這裡，不進版控）
├── third_party/SCI/         # SCI++ 上游（git submodule）
├── tests/                   # pytest；GPU 測試會在缺少 CUDA 或 engine 時自動略過
├── runs/                    # 實驗紀錄；每個 run 只有五個小檔進版控
├── docs/                    # 進度與決策、架構圖、論文全文
├── CLAUDE.md                # 給開發者與 AI agent 的工作規則
└── pyproject.toml
```

資料夾 `input-images/`、`input-videos/`、`lod_images/`、`rod_images/`、管線輸出，以及 `*.engine`、`*.onnx` 不進版控。engine 綁定編譯它的那張 GPU。資料集不在 repo 裡，換電腦時自行放回這些資料夾；每個 run 的成績（`runs/<日期>-<名稱>/` 裡的 `run.json`、`config.json`、`metrics.json`、`git.json`、`environment.json`）會進版控，權重與預測結果不會。

| 權重 | 用途 |
| --- | --- |
| `weights/yolo26n-sem-dark.pt` | 暗部分割，執行管線時必備 |
| `weights/yolo26n-sem-dark.engine` | `scripts/export_engine.py` 產生，推論時實際載入 |
| `weights/detectors/rgb-dark.pt` | 論文 Baseline 的偵測器：暗光 LDR 上從頭訓練的 YOLO26n |
| `weights/detectors/ours.pt` | 論文 RM-VAES (L-R) 的偵測器：L-R 輸出上從頭訓練的 YOLO26n |
| `weights/yolo26l.pt` | ROD 用的 YOLO26l（COCO 預訓練），不是 LOD 微調權重。不進版控，ultralytics 會依名稱自動下載 |
| `weights/yolo26n-sem.pt` | 微調分割模型時的預訓練起點，執行時不載入 |
| `weights/yolo26n.pt` | YOLO26n 偵測權重，執行時不載入。不進版控，ultralytics 會依名稱自動下載 |
| `third_party/SCI/TPAMI/weights/weights_1_3500.pt` | SCI++ 官方權重，隨 submodule 取得 |

## 環境與執行

需要 Python 3.13 與 NVIDIA GPU。PyTorch 與 TensorRT 使用 CUDA 13.0 的輪子（支援到 RTX 50 系列，sm_120）。暗部遮罩只走 CUDA 上的 TensorRT engine。

```bash
git clone --recurse-submodules https://github.com/Laurence-R/RM-VAES.git   # 已 clone 過：git submodule update --init
uv sync
uv run python scripts/export_engine.py
```

把 16-bit PNG 放進 `input-images/`。輸出在 `output-images-ours-rl/`。

```bash
uv run python scripts/run_pipeline.py                     # 可加 --input / --output / --chunk-size
```

在自己的程式裡呼叫：

```python
from rmvaes import get_device, load_hdr_image, load_segmenter, process_batch

device = get_device()
model = load_segmenter().to(device)
hdr = load_hdr_image("frame.png").unsqueeze(0).to(device)
ldr = process_batch(hdr, model).fused                      # (1, 3, H, W)，[0, 1]
```

重測延遲：

```bash
uv run python scripts/benchmark.py --input ./input-images --output ./benchmark-charts --limit 100
```

### 資料集與評估模組

- **LOD**：`lod_images/` 需要成對的 `ldr-dark/`、`raw-dark/`，以及計算 mAP 用的 `labels/`、`data.yaml`。`rmvaes.datasets.lod.pair_folders()` 依檔名開頭的編號配對。
- **ROD**：`rod_images/` 放無檔頭 RAW，單幀 2880×1856、RGGB、每像素 3 bytes，用 `rmvaes.datasets.rod.load_rod_frame()` 讀取。
- **評估**：`rmvaes.eval.detection` 負責跑 YOLO 與讀 YOLO 標註；`rmvaes.eval.metrics.score_detector()` 算 mAP50、mAP50-95、P、R、F1。
- **對照方法**：`rmvaes.baselines.sci_pp`（需要 `third_party/SCI` submodule）。

實驗用哪些影像寫在 `data/splits/`。下載資料集後（`<資料根目錄>/ROD/`、`<資料根目錄>/LOD/`，結構見 `rmvaes/datasets/layout.py`），用下面的指令確認手上的檔案和清單相同：

```bash
uv run python scripts/make_splits.py verify --data-root <資料根目錄> --dataset rod   # 或 lod
```

重現比較實驗的腳本還在建立中，進度見 [`docs/STATUS.md`](docs/STATUS.md) 的「下一步」。

## 開發

```bash
uv run pytest                 # 全部測試；沒有 GPU / engine / 資料時，GPU 測試自動略過
uv run pytest -m "not gpu"    # 只跑 CPU 測試（CI 跑這個）
uv run ruff check .
```

修改 `rmvaes/` 時，輸出影像必須和修改前逐位元相同，除非這次修改本來就是要改演算法。驗證方式見 [`CLAUDE.md`](CLAUDE.md)。

## 後續

論文指出兩個還沒收斂的方向：把管線放到 NVIDIA Jetson Orin 這類車載平台，量功耗與吞吐量；以及讓 CLAHE 的 tile、clip limit 與高斯核隨場景亮度改變。目前這三個超參數是固定的，集中在 `rmvaes/config.py`。完整待辦見 [`docs/STATUS.md`](docs/STATUS.md)。

## 參考文獻

完整書目在論文 PDF。方法直接用到的出處如下。

1. T. F. Yago Vicente et al., “Large-Scale Training of Shadow Detectors with Noisily-Annotated Shadow Examples,” ECCV, 2016.
2. K. Zuiderveld, “Contrast-Limited Adaptive Histogram Equalization,” in *Graphics Gems IV*, 1994.
3. E. Reinhard et al., “Photographic Tone Reproduction for Digital Images,” *ACM Trans. Graph.*, 2002.
4. *Road Vehicles — Safety of the Intended Functionality*, ISO 21448:2022.
5. Y. Hong et al., “Crafting Object Detection in Very Low Light,” BMVC, 2021.
6. R. Sapkota et al., “YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection,” arXiv:2509.25164, 2025.
