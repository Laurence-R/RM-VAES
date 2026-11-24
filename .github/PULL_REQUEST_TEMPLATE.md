## 這個 PR 做了什麼

<!-- 一兩句話。關聯的 issue：Closes #... -->

## 類型

- [ ] 演算法變更（輸出影像會改變）
- [ ] 重構或效能（輸出必須逐位元相同）
- [ ] 評估、對照方法或實驗腳本（管線輸出不變）
- [ ] 文件、CI、雜項

## 檢查

- [ ] `uv run ruff check .`
- [ ] `uv run pytest`（有 GPU 的話也要跑 `-m gpu`）
- [ ] 動到 `rmvaes/`：`scripts/regression.py compare` 顯示 `ALL IDENTICAL`，或在下面說明預期的差異
- [ ] 有新的決策、實驗數字或已知問題的話，記在 `docs/STATUS.md`（不覆蓋 README 的論文表格）

## 數值或延遲的影響

<!-- 演算法或效能類型必填：mAP、延遲 P50/P99、regression 結果 -->
