# 專案狀態

> 只記三件事：接下來要做什麼、已知問題、實驗數字與決策。完成的工作看 PR 與 issue。
> 日期用 YYYY-MM-DD；決策只增加、不刪除（被取代的在後面的紀錄說明）。

**最後更新**：2026-12-05

## 現況

- 重新開始（2026-12-05）：只用 LOD，演算法改成全程高位元（HBD）的新管線，實驗從頭重跑。架構與計畫在 FigJam 看板 <https://www.figma.com/board/LA2LjX1lUZiGlAh6XLU0Wt/RM-VAES-Design>。
- 環境：RTX 5070 Laptop，CUDA 13（見決策紀錄）。
- LOD 清單已定案：`data/splits/lod.json`。

## 下一步

看板：<https://github.com/users/Laurence-R/projects/3>。issue #36–#46 的依賴畫在 FigJam「路線圖」。現在可以做：#38（估計雜訊參數）、#40（高位元 CLAHE）、#45（對照方法）。

## 已知問題

## 實驗數字

（新的結果記在這裡，不覆蓋 README 的論文表格。）

## 決策紀錄

| 日期 | 決策 | 理由 |
| --- | --- | --- |
| 2026-12-05 | **LOD 清單定案**（#37）：以 25 張連續編號為一塊、seed 0，依 70 / 10 / 20 分配區塊，test 前後 5 張內的 train / val 影像排除（guard）。結果 train 1,415 / val 195 / test 450，排除 170。調參只用 val。最大類別偏離（某類在某 split 的占比 ÷ 該 split 的影像占比 − 1）30%，出現在 val。清單 SHA-256 `b75e20dab60897e676ebbac500fe51aefb84acade2df6dfcb47ef4ef8498fca3` | 連續編號常是同一場景，依區塊切才不會讓相近畫面跨 split；比例沿用舊版。**類別平衡改成對排除 guard 之後的清單評分**：舊做法在 guard 之前平衡，排除後 val 偏離到 51%（舊 STATUS 已知問題 10）；同一份資料新做法是 30%，代價是 guard 多排除 50 張（120 → 170）。val 只有 8 個區塊，偏離主要受區塊粒度限制。新 test 和舊實驗 A 用過的 test 重疊 125 / 450 張。`RAW_dark` 原本缺 4428 號，補回的檔案和舊清單的 SHA-256 相同 |
| 2026-12-05 | PyTorch 與 TensorRT 改用 CUDA 13 的輪子：torch 2.14.1+cu130、`tensorrt-cu13` 10.16.1.11（#36，PR #47） | 換到新電腦做實驗，GPU 是 RTX 5070 Laptop（sm_120），cu126 輪子只支援到 sm_90。PyTorch 2.14 的 Windows 版沒有 cu128 輪子，cu130 讓 PyTorch 與 TensorRT 用同一個 CUDA 大版本 |
