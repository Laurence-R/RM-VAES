# 專案狀態

> 只記三件事：接下來要做什麼、已知問題、實驗數字與決策。完成的工作看 PR 與 issue。
> 日期用 YYYY-MM-DD；決策只增加、不刪除（被取代的在後面的紀錄說明）。

**最後更新**：2026-11-24

## 現況

- 管線（L-R）可以用：TensorRT FP16 分割、雙 CUDA stream，RTX 3080 上單張中位數 12.3 ms。
- README 的論文表格是在另一個 repo（`E:\llie-arena`）用 ultralytics 訓練與評估出來的，**本 repo 還不能重現**，而且那批實驗的資料切分有問題（見已知問題 1）。
- 接下來的方向：舊實驗只封存、不整理，在本 repo 用一套統一的資料切分重跑比較實驗。

## 下一步

依序做，一次只做一步。看板：<https://github.com/users/Laurence-R/projects/3>。

| 步驟 | Issue | 內容 |
| --- | --- | --- |
| ~~1~~ | ~~#23~~ | ~~封存 `llie-arena`~~ 完成：私人 repo <https://github.com/Laurence-R/llie-arena>（commit `27baf86`），權重的 SHA-256 在該 repo 的 `MANIFEST.sha256` |
| 2 | #3 | 定一個 LOD 切分：從 `llie-arena` 收集完整的 2230 張 RGB、RAW 與標註，沿用 RGB 組（Baseline）的切分，寫成檔名清單 + sha256。先確認 Roboflow 匯出的影像是否被縮放或改過 |
| 3 | #5 | 一支腳本：方法名稱 → 產生影像 → 訓練 YOLO26n → 在 test 上評估，結果寫進 `runs/` |
| 4 | #8 | 只跑 Baseline 與 L-R（seed 0），看論文的主要差距在公平切分下還在不在 |
| 5 | #9 | 補其餘 7 個方法（CLAHE、ZeroDCE++、SCI++、Linear、L-L、R-L、R-R）與多個 seed |

主表重跑完之後才考慮的研究（目前不開 issue）：消融（遮罩與高斯、CLAHE 參數、分割器）、固定偵測器權重的評估、跨資料集、場景自適應參數、Jetson Orin 移植。

其他維護：`pynvml` 是間接依賴、應明確宣告；大型權重改用 Git LFS 或 GitHub Release；是否導入 `ruff format`。

## 已知問題

1. **論文表格各方法的資料切分不一致。** `llie-arena` 的每個資料集變體是分別上傳 Roboflow、各自隨機切分的。依檔名開頭的影像編號比對：Baseline、CLAHE、ZeroDCE++、SCI++ 的 train / valid / test 完全相同；Linear、L-L、L-R、R-L、R-R 各自有自己的切分，test 集和 Baseline 只重疊 17–25 / 223 張，彼此之間 16–30 張（約 10%，等於隨機的期望值），valid 約 20%、train 約 70%。所以 RAW 系的列和 Baseline 是在幾乎不同的測試影像上評估的，「L-R 相對 Baseline +7.5 mAP50」無法分辨方法與切分的影響。現有權重也不能拿到共同的 test 集上重評，因為各自的 train 集含有其他方法的 test 影像。要公平比較只能在統一切分上重訓（下一步 2–5）。
2. **論文測試集的數字沒有存檔。** 測試集表格是 `yolo val split=test` 的螢幕輸出，Hydra 的 `main.log` 都是空的。驗證集表格和各次訓練 `results.csv` 的 best epoch 一致（已核對 Baseline、L-R、SCI++、Linear）。
3. **前處理變體怎麼產生的沒有紀錄。** ZeroDCE++、SCI++ 與四個 RM-VAES 變體的影像，在 `llie-arena` 裡找不到產生的程式與版本；只有一支 `clahe.py`（clip 4.0、tile 8×8），而且已從磁碟刪除、只剩 git 暫存區。重跑時以本 repo 的實作為準。
4. **`llie-arena` 的影像資料集沒有備份。** 封存 repo 只有腳本、設定、權重與訓練紀錄，不含各資料集變體的影像與標註；原始檔仍只在這台電腦的 `E:\llie-arena\lod\`。下一步 2 會從裡面取完整的 RGB、RAW 與標註。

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

（統一切分的結果出來後記在這裡。）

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
