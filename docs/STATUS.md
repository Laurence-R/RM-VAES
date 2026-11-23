# 專案狀態

> 每完成一個任務就更新這份文件，讓下一位接手的人（或 agent）不用翻 git log 就能知道現況。
> 格式：日期用 YYYY-MM-DD；待辦依優先度排列；決策只增加、不刪除。

**最後更新**：2026-11-24　｜　**版本**：0.2.0　｜　**工作分支**：`research/remove-showcase`（從 `showcase/lod` 分出）

## 目前狀態

- 核心管線（L-R）可以用，TensorRT FP16 分割搭配雙 stream，RTX 3080 上單張中位數 12.3 ms。
- 專案回到研究階段，展示頁（`showcase/`）已移除。研究會用到的部分搬進核心套件：`rmvaes/eval/`（mAP、P/R/F1、YOLO 標註讀取）、`rmvaes/baselines/sci_pp.py`（SCI++）、`rmvaes/datasets/lod.py`（LOD 配對）。
- **目前沒有可以直接跑的實驗腳本**：原本的 LOD / ROD 評估流程寫在展示頁的 export 裡，已一起刪除（需要時可從 `b5ecd37` 撈 `showcase/lod/export.py` 參考）。見待辦 #1。
- 測試：29 個 pytest，其中 CPU 27 個、GPU 2 個；另有 `scripts/regression.py` 做逐位元回歸檢查。
- CI：`.github/workflows/ci.yml` 已寫好，**還沒在 GitHub 上跑過**，第一次 push 後要確認。

## 待辦（依優先度）

| # | 項目 | 備註 |
| --- | --- | --- |
| 1 | 實驗腳本：LOD 三條流程（Baseline / SCI++ / Ours）跑偵測並算 mAP | 用 `rmvaes.eval`、`rmvaes.baselines`、`rmvaes.datasets.lod` 組成 `scripts/` 下的入口；結果要能重現論文表格 |
| 2 | 資料與實驗管理 | 決定設定檔格式（例如 Hydra / YAML）、每次實驗的輸出資料夾與紀錄（設定、git commit、數字）、資料集版本；消融實驗要能用設定切換 |
| 3 | 第一次 push 後確認 CI 綠燈 | CI 要安裝 CUDA 版 torch 與 TensorRT，很肥；太慢的話改成只裝 CPU torch |
| 3a | 合併回 `main` | 需要在 GitHub 開 PR（這台機器沒有 `gh` CLI） |
| 3b | ROD 延遲：全解析度 2880×1856 的 P50 是 60 ms，超過 30 ms | 可以考慮先縮小或用 ROI 再處理，屬於演算法變更 |
| 4 | 移除沒用到的依賴 | 程式沒有 import `hydra-core`（若待辦 #2 選用 Hydra 就保留）、`torchaudio`；`pynvml` 是間接依賴，benchmark 有用到，應該明確宣告 |
| 5 | 固定偵測器權重、跨資料集驗證 | README「實驗」提到的後續工作 |
| 6 | 移植到 Jetson Orin，量功耗與吞吐量 | 論文的後續工作 |
| 7 | CLAHE tile、clip limit、σ 隨場景亮度調整 | 論文的後續工作；擴充方式見 `docs/ARCHITECTURE.md` |
| 8 | 大型權重改用 Git LFS 或 GitHub Release | 目前約 75 MB 的 `.pt` 直接放在 git 歷史裡 |
| 9 | 決定是否導入 `ruff format` | 目前只跑 `ruff check`；全面格式化會讓 diff 變很大，要另外開一個 commit 做 |

## 已知問題

- 無。

## 已完成

| 日期 | 項目 |
| --- | --- |
| 2026-10-08 | 初版 CPU 原型 |
| 2026-11-11 | 換成 GPU 管線：TensorRT FP16 分割、雙 CUDA stream、CUDA Event 計時；LOD、ROD 展示頁（Gradio） |
| 2026-11-17 | 展示頁改成 FastAPI + React，加入 SCI++ 對照（commit `99d5550`） |
| 2026-11-17 | 重構成 `rmvaes/` 套件 + `scripts/` + `showcase/{common,lod,rod}`，移除 Gradio，權重集中到 `weights/`，加入測試、CI、agent 文件。管線輸出、頁面 JSON、頁面圖檔都和重構前逐位元相同（`d5e599d`、`34aa2f9`） |
| 2026-11-17 | 展示頁改成給評審看的版本：結論優先、精選案例、SVG 畫框、拖曳對照、方法圖解、簡報模式、操作員面板；前端用免安裝版 Node 22.12.0 建置 |
| 2026-11-17 | 修正：TensorRT buffer 若先在 `inference_mode` 底下配置，mask 執行緒寫入時會失敗（潛在 bug，由新的 GPU 測試抓到，`83e7aa0`） |
| 2026-11-24 | ROD 頁首拿掉「每幀前處理時間（中位數）」卡片，頂部數字卡 4→3，`.stats` 改 auto-fit。全解析度的 60 ms 放在頁首容易被誤讀成和 LOD 同基準；解析度與各階段耗時仍保留在頁首副標與「速度」區 |
| 2026-11-24 | 移除 `showcase/`（FastAPI、React 前端、匯出與頁面 JSON）。`metrics`、`detection`（含 YOLO 標註讀取）、`sci_pp`、`pairing` 搬到 `rmvaes/eval/`、`rmvaes/baselines/`、`rmvaes/datasets/lod.py`；移除 `fastapi`、`uvicorn`、`httpx` 依賴與 CI 的前端 job。regression `ALL IDENTICAL`，GPU 測試通過 |

## 決策紀錄

| 日期 | 決策 | 理由 |
| --- | --- | --- |
| （既有） | 分割 engine 輸出 logits，不把 argmax 編進 engine | 先雙線性還原再取 argmax，才會和 `YOLO.predict()` 的遮罩邊界一致 |
| （既有） | Reinhard 的亮度權重用 RGB 順序 | OpenCV 會把 BGR 當 RGB 算灰階；這裡用正確順序，其他部分和 OpenCV 一致 |
| （既有） | CLAHE 和 mask 分支用兩條執行緒、兩條 stream，mask 分支用私有 MemPool | Kornia CLAHE 會卡住執行緒；共用 pool 會讓兩條 stream 互相等待 |
| 2026-11-17 | 移除 Gradio，只保留 FastAPI + React | 入口早已換成 FastAPI，Gradio UI 約 1,700 行沒人呼叫 |
| 2026-11-17 | 核心改成可 import 的 `rmvaes` 套件（hatchling，editable） | 去掉 `sys.path` hack；展示頁和腳本共用同一份 API |
| 2026-11-17 | `third_party/SCI` 改成 submodule，固定在 `f6f88fd` | 原本是沒有被追蹤的 clone；submodule 可以重現，也不必改上游程式 |
| 2026-11-17 | 權重先留在 git，集中到 `weights/` | 改用 LFS 要重寫歷史，列為待辦 #8 |
| 2026-11-17 | 精選案例只列「RM-VAES 找到的比原本多」的畫面，物件 10 個以內的優先 | 投影時框才看得清楚；頁面上標明這是精選，平均成績另外列出 |
| 2026-11-17 | 簡報模式預設顯示三欄（含 SCI++） | 和 2025 年的 SOTA 方法比較是評審的重點；需要更大的圖時按 S |
| 2026-11-24 | 移除展示頁，評估與對照方法併入 `rmvaes/` | 專案回到研究階段，需要的是可重現的實驗，不是展示；評估程式放核心套件，之後的實驗腳本才能共用 |
