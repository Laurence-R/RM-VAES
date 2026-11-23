# 專案狀態

> 每完成一個任務就更新這份文件，讓下一位接手的人（或 agent）不用翻 git log 就能知道現況。
> 格式：日期用 YYYY-MM-DD；待辦依優先度排列；決策只增加、不刪除。

**最後更新**：2026-11-24　｜　**版本**：0.2.0　｜　**工作分支**：`research/remove-showcase`（PR #19 → `main`）

## 目前狀態

- 核心管線（L-R）可以用，TensorRT FP16 分割搭配雙 stream，RTX 3080 上單張中位數 12.3 ms。
- 專案回到研究階段，展示頁（`showcase/`）已移除。研究會用到的部分搬進核心套件：`rmvaes/eval/`（mAP、P/R/F1、YOLO 標註讀取）、`rmvaes/baselines/sci_pp.py`（SCI++）、`rmvaes/datasets/lod.py`（LOD 配對）。
- **目前沒有可以直接跑的實驗腳本**：原本的 LOD / ROD 評估流程寫在展示頁的 export 裡，已一起刪除（需要時可從 `b5ecd37` 撈 `showcase/lod/export.py` 參考）。見 issue #6、#8。
- 測試：29 個 pytest，其中 CPU 27 個、GPU 2 個；另有 `scripts/regression.py` 做逐位元回歸檢查。
- CI：`.github/workflows/ci.yml` 已寫好，**還沒在 GitHub 上跑過**，第一次 push 後要確認。

## 待辦

研究工作在 GitHub 看板追蹤：<https://github.com/users/Laurence-R/projects/3>（RM-VAES Research）。每個 issue 有目標、做法、完成條件；看板欄位 Status（Backlog → Ready → In progress → Running → Review → Done）、Category、Priority、Run ID。實驗跑出的數字與結論仍寫回本文件。

| Milestone | Issues |
| --- | --- |
| M1 實驗基礎建設 | #1 實驗管理工具（決策）、#2 輸出規範、#3 資料集清單、#4 前處理變體、#5 訓練腳本、#6 評估腳本、#7 CI 與合併（PR #19） |
| M2 重現論文 | #8 主表、#9 多 seed、#10 ZeroDCE++、#11 CLAHE / Linear baseline |
| M3 消融實驗 | #12 遮罩與高斯、#13 CLAHE 參數、#14 分割器 |
| M4 後續研究 | #15 固定偵測器、#16 跨資料集、#17 自適應參數、#18 Jetson Orin |

不在看板上的維護項目：

| 項目 | 備註 |
| --- | --- |
| 移除沒用到的依賴 | `torchaudio` 沒被 import；`hydra-core` 視 #1 決定；`pynvml` 是間接依賴，benchmark 有用到，應該明確宣告 |
| 大型權重改用 Git LFS 或 GitHub Release | 目前約 75 MB 的 `.pt` 直接放在 git 歷史裡 |
| 決定是否導入 `ruff format` | 全面格式化會讓 diff 變很大，要另外開一個 commit 做 |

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
| 2026-11-24 | 研究待辦改用 GitHub Projects 看板與 issue 追蹤，STATUS 只留數字、結論與決策 | 實驗多、會平行進行，需要看狀態（例如「Running」）與指派；數字與決策仍集中在 repo 內，方便 agent 讀取 |
