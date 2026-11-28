# 專案狀態

> 只記三件事：接下來要做什麼、已知問題、實驗數字與決策。完成的工作看 PR 與 issue。
> 日期用 YYYY-MM-DD；決策只增加、不刪除（被取代的在後面的紀錄說明）。

**最後更新**：2026-11-29

## 現況

- 管線（L-R）可以用：TensorRT FP16 分割、雙 CUDA stream，RTX 3080 上單張中位數 12.3 ms。
- README 的論文表格是在另一個 repo（`E:\llie-arena`）用 ultralytics 訓練與評估出來的，**本 repo 還不能重現**，而且那批實驗的資料切分有問題（見已知問題 1）。
- 舊實驗已封存、不再整理：私人 repo <https://github.com/Laurence-R/llie-arena>（commit `27baf86`，權重的 SHA-256 在該 repo 的 `MANIFEST.sha256`；不含影像）。
- 接下來做兩組實驗，兩個論點都要證明：

| 實驗 | 做法 | 回答的問題 | 順序 |
| --- | --- | --- | --- |
| **A（主實驗）** | 固定預訓練權重（主要用 YOLO26l，COCO），只換前處理，不訓練 | 不重訓偵測器，RM-VAES 有沒有幫助 | 先做 |
| **B** | 每種前處理各自從頭訓練偵測器（README 論文表格屬於這一型） | 偵測器可以重新適應時，RM-VAES 還有沒有用 | 之後做 |

## 下一步

依序做，一次只做一步。看板：<https://github.com/users/Laurence-R/projects/3>。

| 步驟 | Issue | 內容 |
| --- | --- | --- |
| ~~1~~ | ~~#3~~ | ~~ROD、LOD 的清單~~ 完成：`data/splits/rod.json`、`lod.json`（NOD 的清單等資料到位，併入 #9） |
| ~~2~~ | ~~#5~~ | ~~實驗 A 腳本與調參~~ 完成：`scripts/experiment_a.py`；白點與本車車身的決定見決策紀錄，調參數字見「實驗數字」 |
| 3 | #8 | A 第一輪：YOLO26l，ROD 與 LOD，`baseline`、`linear`、`reinhard`、`clahe`、`l-r` |
| 4 | #9 | A 延伸：SCI++、ZeroDCE++、L-L、R-L、R-R，加 YOLO26n 與另一種架構的偵測器，NOD |
| 5 | #25 | 實驗 B：完整切分、重訓偵測器、多 seed |

資料集：ROD（主要）、LOD、NOD（資料還在整理）；AODRaw 因為太大暫不做。跨資料集先做「各資料集分開評估」，之後再考慮「A 資料集訓練、B 資料集測試」（只有 B 型實驗需要）。資料集的位置與實際內容記在 #3。

之後才考慮的研究（目前不開 issue）：消融（遮罩與高斯、CLAHE 參數、分割器）、場景自適應參數、Jetson Orin 移植。

其他維護：`pynvml` 是間接依賴、應明確宣告；大型權重改用 Git LFS 或 GitHub Release；是否導入 `ruff format`。

## 已知問題

1. **論文表格各方法的資料切分不一致。** `llie-arena` 的每個資料集變體是分別上傳 Roboflow、各自隨機切分的。依檔名開頭的影像編號比對：Baseline、CLAHE、ZeroDCE++、SCI++ 的 train / valid / test 完全相同；Linear、L-L、L-R、R-L、R-R 各自有自己的切分，test 集和 Baseline 只重疊 17–25 / 223 張，彼此之間 16–30 張（約 10%，等於隨機的期望值），valid 約 20%、train 約 70%。所以 RAW 系的列和 Baseline 是在幾乎不同的測試影像上評估的，「L-R 相對 Baseline +7.5 mAP50」無法分辨方法與切分的影響。現有權重也不能拿到共同的 test 集上重評，因為各自的 train 集含有其他方法的 test 影像。要公平比較只能在統一切分上重訓（實驗 B，#25）。
2. **論文測試集的數字沒有存檔。** 測試集表格是 `yolo val split=test` 的螢幕輸出，Hydra 的 `main.log` 都是空的。驗證集表格和各次訓練 `results.csv` 的 best epoch 一致（已核對 Baseline、L-R、SCI++、Linear）。
3. **前處理變體怎麼產生的沒有紀錄。** ZeroDCE++、SCI++ 與四個 RM-VAES 變體的影像，在 `llie-arena` 裡找不到產生的程式與版本；只有一支 `clahe.py`（clip 4.0、tile 8×8），而且已從磁碟刪除、只剩 git 暫存區。重跑時以本 repo 的實作為準。
4. **`llie-arena` 的影像資料集沒有備份。** 封存 repo 只有腳本、設定、權重與訓練紀錄，不含各資料集變體的影像與標註；那些變體只在這台電腦的 `E:\llie-arena\lod\`。新實驗改用 `E:\datasets\` 的原始資料。
5. **RM-VAES 的實作對輸入曝光不是不變的。** 兩個原因：Kornia CLAHE 的直方圖有 256 格，合成影像最大值 ≤ 1/256 時輸出變成常數；遮罩分支先做 min-max，一小塊亮光源就能把整張影像壓暗，遮罩比例因此大幅改變。`linear_tm_gpu`、`reinhard_tm_gpu` 不受整體倍率影響。ROD（24-bit）因此需要白點正規化（自動曝光）才能用：`rmvaes/datasets/rod.py` 舊的分母挑法（`load_rod_frame`）會讓部分夜間幀的 L-R 輸出整張變灰，只留給回歸測試用；實驗改用 `white_levels` 的百分位白點（#5）。LOD 的 RAW 除以 65535 分布得夠開，沒有這個問題。另外，即使用 99.5 百分位，抽看的兩張 ROD 夜間幀遮罩分別只有 2% 與 58%，遮罩在 ROD 夜間的貢獻要看消融結果。細節與數字在 #5。
6. ~~`rmvaes/eval/metrics.py` 不能直接用在實驗 A~~ 已解決（#5）：新增向量化的 `build_match_table` / `score_table`，有忽略區域，逐類別、逐 IoU 門檻和 pycocotools 的差異小於 1e-9；`bootstrap_map` 在 ROD test 的規模、5 個方法 1000 次約 12 分鐘（10 個 worker）。舊的 `score_detector` 保留。
7. **`lod_images/ldr-dark` 不是原始檔。** 223 張都和 `E:\datasets\LOD` 的 RGB-dark 原始 JPG 不同（抽查一張像是重新編碼過）；`raw-dark` 則逐位元相同。實驗一律用原始檔。
8. **ROD 官方的 Train 與 Valid 切開了連續錄影。** 看圖確認：日間 1999/2000、夜間 6009/6010 與 8009/8010 三個交界兩側都是相連的畫面。清單把距離 Valid 100 個編號內的 300 張 Train 影像排除，test（官方 Valid）不變。**用 ROD 訓練時（#25）也必須排除這 300 張。** 離交界很遠的配對沒有發現重複影像（縮圖相似度最高 0.895）；有一組夜間高架道路很相似，無法排除是同一路段走了兩次。
9. **無法靠影像相似度切出場景。** 兩個資料集都沒有時間戳或序號。ROD 相連的日間交界相似度只有 0.05，所以清單一律用連續編號的區塊。限制：test 的 bootstrap 單位是 100 個編號，超出這個距離的畫面仍有些相似（同一趟錄影），信賴區間可能偏窄。
10. **LOD 的 val 類別分布偏離較大。** 類別比例是在排除緊鄰 test 的 120 張之前挑的（最偏 27%）；排除後 val 的 bottle 比應有比例少 51%、tvmonitor 少 39%（15 個框），test 最偏的是 car（+26%）。相鄰的 train 與 val 區塊之間沒有間隔，只影響 B 挑 epoch。
11. **ROD 本車車身模板是近似的**（`rmvaes/datasets/rod_ego.py`）。三個固定模板，各段實際的車身大小不同：調參日間左側有 3 段車身約 15–19% 寬（模板 8–9%，取多數段的窄版）；test 日間右側車身比模板窄，模板多蓋到一點路面；夜間 7510 附近車身較小。每張影像屬於哪個模板是看影像判斷的（只有 test 日間 1544/1545 一次換邊），自動判斷在日間調參 200 張全對，但在 test 的隧道與有車經過的畫面會錯，所以沒有採用。框住整個彎曲車身的預測只有約 50–80% 落在車身上，所以車身遮罩用「≥ 50% 就在所有 IoU 門檻忽略」，不用 COCO crowd 規則（見決策紀錄）。

## 舊實驗對照表（封存在 `Laurence-R/llie-arena`，原資料夾 `E:\llie-arena`）

| 方法 | 權重 | train run | 資料集 |
| --- | --- | --- | --- |
| Baseline | `yolo26n-lod-rgb-dark.pt`（= 本 repo `weights/detectors/rgb-dark.pt`） | train-3 | `lod-rgb-dark` |
| CLAHE | `yolo26n-lod-rgb-dark-clahe.pt` | train-5 | `lod-rgb-dark-clahe` |
| ZeroDCE++ | `yolo26n-lod-rgb-dark-zerodce++.pt` | train-15 | `lod-rgb-dark-zerodce++` |
| SCI++ | `yolo26n-lod-rgb-dark-sci++.pt` | train-16 | `lod-rgb-dark-sci++` |
| Linear | `yolo26n-lod-raw-dark.pt` | train-2 | 當時的 `lod/data.yaml`，現為 `lod-raw-dark` |
| L-L | `yolo26n-lod-raw-dark-ours-ll.pt` | train-11 | 當時名為 `lod-raw-dark-ours` |
| L-R | `yolo26n-lod-raw-dark-ours-lr.pt`（= 本 repo `weights/detectors/ours.pt`） | train-12 | 當時名為 `lod-raw-dark-ours-reinhard` |
| R-L | `yolo26n-lod-raw-dark-ours-rl.pt` | train-19 | `lod-raw-dark-ours-rl` |
| R-R | `yolo26n-lod-raw-dark-ours-rr.pt` | train-18 | `lod-raw-dark-ours-rr` |

訓練設定：`yolo26n.yaml` 從頭訓練、100 epoch、batch 32、imgsz 640、seed 0、deterministic；patience 前期 10、後期 15。評估用 ultralytics 預設（conf 0.001、IoU 0.7）。另有沒進論文的 Reinhard、Drago、Mantiuk、IRIS 與兩個 `yolo26nP`（預訓練起始）權重。

## 實驗數字

（實驗 A、B 的結果分開記在這裡，不覆蓋 README 的論文表格。）

### 實驗 A 調參（ROD 調參清單 400 張，只用來挑參數，不是結果）

run：`runs/2026-11-29-rod-tune-white-point/`。YOLO26l、imgsz 1280，每格 mAP50-95（全部 / 日 / 夜），沒有信賴區間。

| 方法 | 選到的 `P` | 主要：忽略車身 | 敏感度：不忽略 |
| --- | --- | --- | --- |
| baseline | p99.9 | 0.331 / 0.311 / 0.284 | 0.324 / 0.300 / 0.281 |
| linear | p99 | 0.311 / 0.275 / 0.263 | 0.304 / 0.263 / 0.261 |
| reinhard | p99.9 | 0.334 / 0.317 / 0.282 | 0.327 / 0.309 / 0.278 |
| clahe | p99.5 | 0.340 / 0.328 / 0.274 | 0.333 / 0.317 / 0.270 |
| l-r | p99.5 | 0.337 / 0.324 / 0.275 | 0.331 / 0.315 / 0.272 |

- p100（取最大值）每個方法都明顯最差，夜間接近 0；99、99.5、99.9 之間大多只差 0.003 以內（linear 例外）。兩種車身處理挑出的 `P` 相同。
- 忽略車身讓「全部」加約 0.007，夜間只加 0.002–0.004，排名不變。先前用左右各 15% 的邊緣忽略帶時夜間最多加 0.026、而且 baseline 與 l-r 的排名會翻轉，所以那個差距大多不是車身造成的，而是邊緣上的其他誤報（看圖有真實但沒標、被畫面切到的車與人）。
- 調參上的趨勢（未經 test 驗證）：日間與全部 clahe、l-r 高於 baseline；夜間 baseline 最高，l-r 低約 0.009。

## 決策紀錄

| 日期 | 決策 | 理由 |
| --- | --- | --- |
| （既有） | 分割 engine 輸出 logits，不把 argmax 編進 engine | 先雙線性還原再取 argmax，才會和 `YOLO.predict()` 的遮罩邊界一致 |
| （既有） | Reinhard 的亮度權重用 RGB 順序 | OpenCV 會把 BGR 當 RGB 算灰階；這裡用正確順序，其他部分和 OpenCV 一致 |
| （既有） | CLAHE 和 mask 分支用兩條執行緒、兩條 stream，mask 分支用私有 MemPool | Kornia CLAHE 會卡住執行緒；共用 pool 會讓兩條 stream 互相等待 |
| 2026-11-17 | 移除 Gradio，只保留 FastAPI + React | 入口早已換成 FastAPI，Gradio UI 約 1,700 行沒人呼叫 |
| 2026-11-17 | 核心改成可 import 的 `rmvaes` 套件（hatchling，editable） | 去掉 `sys.path` hack；展示頁和腳本共用同一份 API |
| 2026-11-17 | `third_party/SCI` 改成 submodule，固定在 `f6f88fd` | 原本是沒有被追蹤的 clone；submodule 可以重現，也不必改上游程式 |
| 2026-11-17 | 權重先留在 git，集中到 `weights/` | 改用 LFS 要重寫歷史 |
| 2026-11-17 | 精選案例只列「RM-VAES 找到的比原本多」的畫面，物件 10 個以內的優先 | 投影時框才看得清楚；頁面上標明這是精選，平均成績另外列出 |
| 2026-11-17 | 簡報模式預設顯示三欄（含 SCI++） | 和 2025 年的 SOTA 方法比較是評審的重點；需要更大的圖時按 S |
| 2026-11-24 | 移除展示頁，評估與對照方法併入 `rmvaes/` | 專案回到研究階段，需要的是可重現的實驗，不是展示；評估程式放核心套件，之後的實驗腳本才能共用 |
| 2026-11-24 | 研究待辦改用 GitHub Projects 看板與 issue 追蹤，STATUS 只留數字、結論與決策 | 實驗多、會平行進行，需要看狀態與指派；數字與決策仍集中在 repo 內，方便 agent 讀取 |
| 2026-11-24 | 實驗管理工具組合（issue #1）：Hydra 管設定、MLflow（本機 SQLite）+ run 資料夾管紀錄、檔名清單 + sha256 管資料版本，不用 DVC、不用 W&B | W&B 會把資料與結果上傳到他們的伺服器，投稿前不適合；DVC 在單機沒有 remote，只是多一份快取。Hydra 與 MLflow 的部分已由下方「簡化」取代 |
| 2026-11-24 | 衍生資料（前處理變體）不存檔，只記來源清單 hash、程式的 git commit 與設定，要用就重新產生 | 變體可由程式重現；存檔只會多出要同步的資料 |
| 2026-11-24 | run 紀錄：不覆蓋、指標一個 split 只能寫一次、`name` 與 `experiment` 沒有預設值 | 結果不可變，才能信任表格上的數字 |
| 2026-11-24 | main 只放程式、文件與研究成績，不放資料集；`runs/` 只追蹤每個 run 的五個小檔；`weights/yolo26l.pt`、`yolo26n.pt` 改為 ignore（ultralytics 會依名稱下載），自己訓練的權重留在 git | 資料集太大，另一台電腦自行取得；成績要隨 repo 走。歷史裡從來沒有影像資料，只有權重 |
| 2026-11-24 | CI 測試步驟用 `uv run --no-sync`；Reinhard 對 OpenCV 的測試容許 OpenCV 在最暗像素產生的 NaN（issue #7） | 原本會重新同步並編譯 TensorRT，runner 磁碟不足；Linux 上 OpenCV 最後一次 min-max 會留下略小於 0 的值再取 pow，我們的實作先 clamp |
| 2026-11-24 | **簡化**：移除 Hydra（沒用到）、MLflow（run 資料夾已是完整紀錄）、`torchaudio`（沒 import）；刪除 `CHANGELOG.md`、`docs/ARCHITECTURE.md`（內容併入 `CLAUDE.md`），STATUS 不再列已完成項目；一個 issue 一條分支、不疊 PR | 基礎建設跑在需求前面，文件層數多過工作量；研究 repo 沒有發版，CHANGELOG 和 git log 重複。比較多個 run 時寫一支小腳本讀 `metrics.json` 即可 |
| 2026-11-24 | **舊實驗只封存、不重建；比較實驗在本 repo 用統一切分從零重跑**。看板只留重跑主表的五步，消融與後續研究的 issue 關閉，等主表完成再開 | 舊實驗切分不一致（已知問題 1），反正要重跑才能公平比較，回想每個變體當初怎麼產生沒有價值；一次只做一步，降低同時進行的事情 |
| 2026-11-28 | 資料集定為 ROD（主要，用公開子集）、LOD、NOD；AODRaw 暫不做 | AODRaw 完整版超過 400 GB。ROD 公開版是 Train 16,089 張、Valid 4,000 張、5 類（沒有論文的 Tricycle） |
| 2026-11-28 | 切分原則：官方切分優先；依場景切、不依單張隨機切；沒有 val 的從 train 切約 15%；清單加 sha256 在任何訓練或測試之前定案；切分只做一次 | 連續畫面跨 split 會讓成績偏高。ROD 論文是依單張隨機切、沒有 val，本專案的 ROD 成績不能直接和它比 |
| 2026-11-28 | **實驗 A（固定預訓練權重）為主實驗**，主要權重 YOLO26l（COCO，SHA-256 `9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26`）；ROD 只用 Car、Pedestrian、Truck 算分，Cyclist、Tram 當忽略區域 | A 直接支持研究動機：偵測器多半用日間 LDR 訓練、又很難重訓，前處理也不該綁死某個偵測器。成績差異只來自前處理，也沒有訓練隨機性。Cyclist、Tram 在 COCO 沒有對等類別 |
| 2026-11-28 | **實驗 B（每種前處理各自重訓）一定要做**，排在 A 之後（#25） | A 回答「不重訓有沒有幫助」，B 回答「可以重訓時還有沒有用」，兩個論點都重要；README 的論文表格是 B 型，舊切分的問題也要靠 B 回答。兩邊結果不論正反都如實記錄 |
| 2026-11-28 | ROD 的 Baseline 用簡化軟體 ISP：逐幀 99.5 百分位正規化 → demosaic → 灰度世界白平衡 → gamma 1/2.2 → 8-bit PNG（完整步驟在 #5） | 公開版沒有 SDR 影像。ROD 論文 Table 3 的同類簡化 ISP 和硬體 ISP 的 AP 相同（52.1）。正規化、gamma 值與 demosaic 實作是本專案的選擇：目視比較 4 張影像，固定 24-bit 分母時夜間幾乎全黑，Baseline 會不合理地弱。LOD 的 Baseline 用相機輸出的 RGB-dark |
| 2026-11-28 | ROD 的成績分日間、夜間、全部三組報告。B 的訓練是否日夜合併，做 B 時再定（A 不訓練，沒有這個問題） | 日夜差異很大（抽樣的 RAW 中位數約差 300 倍），RM-VAES 主要增強暗區，只看總分可能蓋掉相反的變化 |
| 2026-11-28 | 清單（#3）：**ROD** test = 官方 Valid 4,000 張，調參 400 張（日夜各 10 段、每段 20 張連續的官方 Train 影像，seed 0），排除交界 100 個編號內的 300 張；**LOD** 以 25 張連續影像為一塊、類別平衡、seed 0 分成 train 1,460 / val 200 / test 450（70 / 10 / 20），排除緊鄰 test 前後 5 張內的 120 張，**調參用 val**。A、B 共用同一份 test；A 另外報告 LOD「val 以外全部影像」的成績。清單 SHA-256：`rod.json` `44808de4603a8bf478b534d10fe9121ad53604306b169d2c1b1438711dc16518`、`lod.json` `1123771d5ba3e23918cecbcac802e32249b27a006eb2857b31e1566224b53b46` | ROD 有官方切分就沿用；LOD 沒有。連續編號常是同一地點，依單張隨機切會讓相近畫面跨 split。70/10/20 讓 test 比論文張數多一倍，B 的訓練量幾乎不變。清單定案後不再重切 |
| 2026-11-28 | **ROD 的 Tram 對應 COCO 的 bus，ROD 算 4 類**（Car、Pedestrian、Truck、Tram），只有 Cyclist 當忽略區域。**取代**上面實驗 A 那一列的「只用 Car、Pedestrian、Truck 算分，Cyclist、Tram 當忽略區域」 | 原本只看類別名稱就認定 Tram 沒有對等類別。看調參影像後，Tram 框是公車；COCO 偵測器的 bus 對得上 ROD 框的 89 個裡有 63 個是 Tram |
| 2026-11-28 | **ROD 的白點正規化（自動曝光）是 RM-VAES 用在 24-bit 資料時方法的一部分**，寫進方法描述。白點百分位 `P` 從 {99, 99.5, 99.9, 100} 挑；固定 24-bit 與 `rod.py` 的分母挑法淘汰。LOD 固定除以 65535 | 目前的實作對輸入曝光敏感（已知問題 5）。不做正規化時 L-R 在部分 ROD 影像上完全失效 |
| 2026-11-28 | **公平性規則**：ROD 的 Baseline 與每個 HDR 方法拿同樣 4 個 `P` 選項、各自在調參清單上挑（指標是所有計分類別的 mAP50-95，每個方法一個 `P`、日夜共用）；gamma（Baseline）與 CLAHE、σ（RM-VAES）固定不調；消融表另附「所有 HDR 方法都用 L-R 的 `P`」一份 | 只幫自己的方法調參，即使沒碰 test 也偏向我們。附固定 `P` 的表，消融各列才只差在處理步驟 |
| 2026-11-28 | 實驗 A 的推論解析度：**ROD 1280、LOD 640**，不列入調參 | ROD 用 640 時調參清單有 54% 的框高度不到 16 px，1280 時是 23%；ROD 論文也用 1280。少一個可以挑的參數 |
| 2026-11-28 | 本車車身先不加忽略區域，評估程式做好後在調參清單上量影響，再決定 | 車身沒有標註、偶爾被判成 bus；影響多大還沒量 |
| 2026-11-29 | 忽略區域（ROD 的 Cyclist 框）用 COCO crowd 規則：沒對到真實框、且框內落在忽略區域的比例 ≥ 當下的 IoU 門檻（0.5–0.95）才不計；**取代** #5 原本寫的「固定 ≥ 0.5」 | 和 pycocotools 同一套規則，才能逐數字驗證評估程式。只影響 mAP50-95 的高門檻部分，mAP50 不變 |
| 2026-11-29 | **ROD 的本車車身：主要結果把車身當忽略區域，不忽略的版本當敏感度分析**，兩者都報告。做法是三個固定模板（夜間右側、日間右側、日間左側），在調參影像上描出「超過一半的調參段是車身」的區域；每張影像用哪個模板看影像決定（不看標註），test 是日間 0–1544 右側、1545–1999 左側、夜間全部右側。車身遮罩的規則：沒對到真實框、且框有 ≥ 50% 在車身上，在所有 IoU 門檻都不計。**取代**上一列「先不加」 | 相機裝在車側，車身常被判成 car（信心約 0.9），實際上車時車身通常會被遮掉。逐張精確分割（SAM）要多一個模型和它的誤差，固定邊緣帶又會遮掉真實的誤報。框住彎曲車身的預測只有約 50–80% 是車身，用 COCO crowd 規則會在 IoU 0.55 以上仍算誤報，所以車身另用固定比例。限制見已知問題 11 |
| 2026-11-29 | **白點 `P`**（依公平性規則，以主要結果「全部」的 mAP50-95 在調參清單上挑）：baseline p99.9、linear p99、reinhard p99.9、clahe p99.5、l-r p99.5 | 數字見「實驗數字」；不忽略車身時挑出的結果相同 |
