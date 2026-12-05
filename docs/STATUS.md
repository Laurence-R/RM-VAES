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
| 2026-12-05 | **LOD 清單定案**（#37）：2,230 張全部使用，不排除任何影像。以 10 張連續編號為一塊、seed 0，分成 train 1,600 / val 200 / test 430，調參只用 val。最大類別偏離（某類在某 split 的占比 ÷ 該 split 的影像占比 − 1）24%，出現在 test 的 car。清單 SHA-256 `f0ee98119e2d71747ddf1d7675d8e9eec6087746728d02dfce255f80ff846359` | RAW-Adapter、Dark-ISP、SimROD 等 LOD 論文都用 train 1,800 / test 430，沿用同樣大小，數字才好和它們比較；它們的切分檔沒有去取得，這份是我們自己依區塊切的，val 從 1,800 裡切出。原本規劃 70 / 10 / 20 加上 test 前後 5 張的排除區（會排除 170 張），但其他 LOD 論文都沒有排除，因此放棄。區塊改成 10 張，是因為 2,230 = 223 × 10，test 剛好 43 塊。代價是相鄰編號可能是同一場景，test 散成 38 段，邊界兩側的畫面可能相似。`RAW_dark` 原本缺 4428 號，補回的檔案和舊清單的 SHA-256 相同 |
| 2026-12-05 | PyTorch 與 TensorRT 改用 CUDA 13 的輪子：torch 2.14.1+cu130、`tensorrt-cu13` 10.16.1.11（#36，PR #47） | 換到新電腦做實驗，GPU 是 RTX 5070 Laptop（sm_120），cu126 輪子只支援到 sm_90。PyTorch 2.14 的 Windows 版沒有 cu128 輪子，cu130 讓 PyTorch 與 TensorRT 用同一個 CUDA 大版本 |
