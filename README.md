# RM-VAES

基於 HDR-LDR 混合架構之即時機器偏好視覺輔助增強系統

**R**eal-Time **M**achine-Preferred **V**isual **A**ssistance and **E**nhancement **S**ystem for HDR-LDR Hybrid Architectures

儲存庫：<https://github.com/Laurence-R/RM-VAES>

RM-VAES 是給夜間自動駕駛用的影像前處理：神經網路只預測可解釋算子的參數（降噪強度、色調曲線），像素由這些算子修改，目標是讓下游偵測器偵測得更好。2026-12-13 起改用 ROD（Sony IMX490 車載相機的 24-bit 原始 RAW）從頭重做（#99），整條前處理和 YOLO 一起端到端訓練。

- IMP2026（2026/12/12）投稿的版本（L-R：HDR → 8-bit LDR）已抽成獨立的私有 repo [Laurence-R/rmvaes-imp2026](https://github.com/Laurence-R/rmvaes-imp2026)，可以直接執行；方法與論文數字見本文最後的「IMP2026 的結果」，全文見 [`docs/IMP2026中文全文 (去識別版).pdf`](<docs/IMP2026中文全文%20(去識別版).pdf>)。
- LOD 時期的完整程式（HBD 管線、暗區分割、物體保護、消融）在 tag `imp2026-lod`。LOD 公開的 `RAW_dark` 不是原始 RAW（已去馬賽克、乘曝光比、套 BT.709、縮小），所以不再使用。

> 開發者與 AI agent：先讀 [`CLAUDE.md`](CLAUDE.md)（工作規則、程式結構），再看 [`docs/STATUS.md`](docs/STATUS.md)（下一步、已知問題、實驗數字）。

關鍵詞：自動駕駛、即時、RAW、可解釋、端到端、機器視覺感知

## 要處理的問題

夜間道路上，車載相機經過 ISP 得到的 LDR 影像容易截斷。暗處變成死黑、亮處變成死白，光線與邊緣無法還原。現有偵測器多半用日間 LDR 資料訓練，夜間會有明顯的領域落差。夜間 HDR 又少、標註貴，很難靠重訓偵測器解決。

常見低光增強網路（LLNet、EnlightenGAN、ZeroDCE / ZeroDCE++、SCI / SCI++）有另外兩個限制。它們的結構與損失假設輸入是 LDR，不接受 HDR。它們也直接生成像素，決策難追溯，和 ISO 21448（SOTIF，預期功能安全）重視的可驗證性不容易對齊。針對人眼視覺品質優化的影像，也不保證對下游偵測器更好。

和偵測器聯合訓練的神經色調映射能把目標轉到機器感知，但前處理綁死某一個偵測器。感測器或偵測架構一換，整條管線就要重訓。

## 系統架構（ROD）

```text
ROD RAW（24-bit RGGB）→ Bayer 四平面（R、Gr、Gb、B，1440×928，線性 DN）
  → 降噪：guided filter，ε = λ × 視窗平均亮度          ← λ（全域，或預測網路給的 λ 圖）
  → half_rgb：每個 2×2 格一個 RGB 像素
  → 色調曲線：log 壓到 [0, 1] → 8 段單調折線           ← θ（全域，或預測網路給的 θ 圖）
  → 縮到偵測器尺寸（960，右下補 0 到 32 的倍數）
  → YOLO26s → 偵測框
```

1. **資料。** `scripts/make_rod_detection_data.py` 把 `data/splits/rod.json` 的影像轉成 16-bit PNG，存 `round(16·√DN)`（誤差約雜訊的 1.6%）。`--layout bayer` 存四個 Bayer 平面，給可學前處理用；`--layout rgb` 存 `half_rgb`，給固定轉換的基準用。
2. **降噪（#108）。** 在線性 DN 的四個 Bayer 平面上做 guided filter，guide 是四平面平均，半徑 2。ε = λ × 視窗平均亮度：散粒雜訊的變異數和亮度成正比，一個 λ 就能讓暗處與亮處依各自的雜訊平滑，不需要相機的雜訊參數。
3. **色調曲線（#109）。** 先用固定的 log 把 24-bit 壓到 [0, 1]，再接 8 段等寬的單調折線，第 i 段斜率 = 8·softmax(θ)ᵢ。曲線一定單調、端點不變；θ = 0 就是 `log` 基準。R、G、B 共用同一條曲線。
4. **參數預測網路（#110、#121）。** `--pre predict` 時，一個 5,538 個參數的小網路看 1/16 解析度的影像，輸出 58×90 的 log λ 圖與 θ 圖，加在全域參數上；最後一層初始化為 0，訓練從全域參數出發。`--pre fixed` 只學全域的 λ 與 θ。
5. **偵測器。** 前處理接在 YOLO 前面當 `model.pre`（ultralytics-hbd fork 的 hook），只用偵測 loss 端到端一起訓練。前處理在 1440×928 的完整解析度做完，才縮到 960 給 YOLO26s（#125）。
6. **訓練。** 只用不改變雜訊的增強（水平翻轉與 mosaic，整數位移，STATUS 決策紀錄 2026-12-17），batch 6，MuSGD（lr 0.01），四組都跑滿 100 個 epoch、不提前停止，填充值 0，在 val 上選 epoch（完整設定見 #134）。

即時標準是 RTX 3080、batch 1、端到端每幀 P99 ≤ 33 ms。整段前處理加預測網路在 1440×928 上 P99 4.93 ms（FP32，`scripts/benchmark_operators.py`）；YOLO26s 在 960 與端到端的延遲還沒量。

## 目前的結果

固定轉換的基準（#103，YOLO26n、輸入 1440、會重新取樣的幾何增強；ROD val 1,579 張）：

| 基準 | mAP50 | mAP50-95 | P | R | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `linear`（DN / (2²⁴ − 1)） | 0.538 | 0.333 | 0.717 | 0.472 | 0.570 |
| `log`（log(1 + DN/64) 正規化） | 0.687 | 0.456 | 0.733 | 0.638 | 0.682 |

接著用同一套設定（YOLO26s、960、noise-safe 增強、batch 6、MuSGD、100 個 epoch，#134）比四組：`linear`、`log` 基準重訓，以及 `--pre fixed`、`--pre predict`。數字、日夜分開的結果與決策紀錄都在 [`docs/STATUS.md`](docs/STATUS.md)。

## 儲存庫結構

```text
.
├── rmvaes/                    # 核心套件（uv sync 時以 editable 安裝）
│   ├── preprocess.py          #   RodPreprocessor：解碼 → 降噪 → half_rgb → 色調曲線 → 縮到偵測器尺寸；ParamPredictor
│   ├── raw_denoise.py         #   Bayer 平面上的 guided filter，ε = λ × 視窗平均亮度
│   ├── tone_curve.py          #   log + 8 段單調折線的色調曲線
│   ├── upsample.py            #   參數圖的雙線性放大（矩陣乘法，反向傳播快）
│   ├── detector_input.py      #   half_rgb、Bayer 平面、平方根編碼、基準的固定轉換
│   ├── config.py、paths.py    #   超參數、路徑
│   ├── datasets/              #   ROD 讀取（rod.py）、資料夾結構、切分規則、清單
│   ├── eval/metrics.py        #   mAP、P/R/F1、bootstrap（純函式）
│   └── experiment/            #   每個實驗一個 runs/ 資料夾
├── scripts/                   # 命令列入口（見 CLAUDE.md）
├── data/splits/rod.json       # 定案的資料清單（檔名 + SHA-256）；影像不進版控
├── tests/                     # pytest；GPU 測試會在缺少 CUDA 或資料時自動略過
├── runs/                      # 實驗紀錄；每個 run 只有五個小檔進版控
├── docs/                      # STATUS（進度與決策）、IMP2026 論文全文
├── CLAUDE.md                  # 給開發者與 AI agent 的工作規則
└── pyproject.toml
```

## 環境與執行

需要 Python 3.13、NVIDIA GPU 與 [uv](https://docs.astral.sh/uv/)。PyTorch 與 TensorRT 用 CUDA 12.6 的輪子（支援到 RTX 40 系列）。偵測器用 [ultralytics-hbd fork](https://github.com/Laurence-R/ultralytics)（讀 16-bit 影像、`model.pre` hook），clone 到 repo 旁邊的 `ultralytics`。

```bash
uv sync
# 確認手上的 ROD 和清單相同
uv run python scripts/make_splits.py verify --data-root <資料根目錄> --dataset rod
# 產生偵測資料（四通道與三通道）
uv run python scripts/make_rod_detection_data.py --data-root <資料根目錄> --out <輸出>/bayer --layout bayer
uv run python scripts/make_rod_detection_data.py --data-root <資料根目錄> --out <輸出>/rgb --layout rgb
# 訓練（預設就是 #134 的正式設定：YOLO26s、1440 讀資料、960 給偵測器、batch 6、noise-safe 增強、MuSGD、100 個 epoch 不提前停止、填充 0）
PYTHONPATH="../ultralytics;." YOLO_OFFLINE=1 uv run python scripts/train_detector.py \
    --data <輸出>/bayer/data.yaml --pre predict --name detector-rod-pre-predict
# 評估、延遲
PYTHONPATH="../ultralytics;." uv run python scripts/eval_detector.py --detector runs/<日期>-detector-rod-pre-predict
uv run python scripts/benchmark_operators.py --op pre-predict
```

長時間的訓練照 [`CLAUDE.md`](CLAUDE.md) 的做法（獨立 worktree、Windows 工作排程器）。

## 開發

```bash
uv run pytest                 # 全部測試；沒有 GPU / 資料時，GPU 測試自動略過
uv run pytest -m "not gpu"    # 只跑 CPU 測試（CI 跑這個）
uv run ruff check .
```

## IMP2026 的結果（投稿版本，LOD）

以下是 IMP2026 投稿的方法與數字，數字不改。可以執行的程式在 [Laurence-R/rmvaes-imp2026](https://github.com/Laurence-R/rmvaes-imp2026)（#127，同一個 engine 下輸出和投稿時的管線逐位元相同）。

### 方法（L-R）


RM-VAES 全程在 32-bit 浮點數域處理 HDR。暗部遮罩與全圖 CLAHE 分成兩條支線同時進行，匯合後再做 Reinhard 色調映射。神經網路不改像素。

1. **載入。** 讀入 16-bit HDR，轉成 float32。本儲存庫把 `uint16` 除以 65535，得到 `[0, 1]`。

   輸入需要在 `[0, 1]` 裡分布得夠開：CLAHE 與暗區遮罩的結果會隨曝光改變。LOD 的 16-bit RAW 直接除以 65535 即可。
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

### 實驗


硬體是 RTX 3080 10GB、CUDA 12.6。偵測實驗統一用 YOLO26n 從頭訓練，設定為 epoch 100、batch size 32、image size 640、patience 15。表內數值皆為百分比。

#### 資料

偵測比較使用 LOD Dataset。它有成對的 8-bit sRGB 與未白平衡 16-bit HDR，並分成正常曝光與低曝光。

| | RGB-Normal | RGB-Dark | RAW-Normal | RAW-Dark |
| --- | ---: | ---: | ---: | ---: |
| 圖片 | 2230 | 2230 | 2230 | 2230 |
| 訓練 / 驗證 / 測試 | 1561 / 446 / 223 | 同左 | 同左 | 同左 |
| 類別 | 8 | 8 | 8 | 8 |
| 尺寸 | 1200×800 | 同左 | 同左 | 同左 |

#### YOLO26-SEM-DARK

日間陰影資料集 SBU-Shadow 先做領域對齊：綠色通道偏移 `beta=100` 並截斷，再降曝，使影像接近未經白平衡的 HDR 偏綠外觀。接著以 YOLO26n-sem 預訓練權重微調，epoch 65、batch size 32、image size 640、patience 15。

| Class | Pixels | mIoU | PixAcc |
| --- | ---: | ---: | ---: |
| All | 187,595,368 | 0.90 | 0.967 |
| Bright | 151,779,456 | 0.96 | 0.980 |
| Dark | 35,815,912 | 0.84 | 0.912 |

Dark 類別 IoU 0.84、像素準確率 91.2%。

#### 色調映射怎麼選

在 LOD 上，只用一種色調映射把 16-bit HDR 壓成 LDR，再從頭訓練 YOLO26n。Linear 與 Reinhard 的 mAP 最好，因此遮罩分支用 Linear、最終輸出用 Reinhard。

| 指標 | Linear | Reinhard | Drago | Mantiuk |
| --- | ---: | ---: | ---: | ---: |
| mAP50 | 56.3 | 56.7 | 55.2 | 56.4 |
| mAP50-95 | 33.1 | 32.8 | 32.4 | 32.6 |
| Precision | 67.1 | 72.3 | 74.8 | 71.5 |
| Recall | 49.5 | 48.0 | 45.9 | 47.7 |
| F1 | 57.0 | 57.0 | 56.0 | 56.0 |

#### 和既有增強方法比較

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

#### 延遲

在 RTX 3080 上連續處理時，單張前處理約 12–14 ms，中位數 12.3 ms，低於 30 ms 的即時門檻。主要時間花在 CLAHE。階段之間有重疊，各階段相加會大於牆鐘時間。

重測數值會隨 GPU、套件與 TensorRT 版本改變；2026-12-17 在同一張 RTX 3080 上用 `rmvaes-imp2026` 重測是 13.9 ms（見該 repo 的 README）。

## 參考文獻

完整書目在論文 PDF。方法直接用到的出處如下。

1. T. F. Yago Vicente et al., “Large-Scale Training of Shadow Detectors with Noisily-Annotated Shadow Examples,” ECCV, 2016.
2. K. Zuiderveld, “Contrast-Limited Adaptive Histogram Equalization,” in *Graphics Gems IV*, 1994.
3. E. Reinhard et al., “Photographic Tone Reproduction for Digital Images,” *ACM Trans. Graph.*, 2002.
4. *Road Vehicles — Safety of the Intended Functionality*, ISO 21448:2022.
5. Y. Hong et al., “Crafting Object Detection in Very Low Light,” BMVC, 2021.
6. R. Sapkota et al., “YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection,” arXiv:2509.25164, 2025.
7. K. He, J. Sun, and X. Tang, “Guided Image Filtering,” *IEEE TPAMI*, 2013.
8. Y. Xu et al., “Toward RAW Object Detection: A New Benchmark and a New Model,” CVPR, 2023.
