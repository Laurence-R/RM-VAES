# CLAUDE.md

給在這個 repo 工作的開發者與 AI agent。開始任何任務前先讀這份，再看 [`docs/STATUS.md`](docs/STATUS.md) 確認目前進度。

## 專案一句話

RM-VAES 是夜間自駕的 HDR → LDR 前處理（IMP2026 論文）：神經網路只畫暗區遮罩，像素由 CLAHE、高斯融合、Reinhard 這些可解釋的算子修改，目標是讓下游 YOLO 偵測得更好。單張 1200×800 約 12 ms（RTX 3080）。

## 先讀哪裡

| 想做的事 | 看這裡 |
| --- | --- |
| 演算法與論文數字 | `README.md`、`docs/IMP2026中文全文 (去識別版).pdf` |
| 模組分工、資料流、manifest 與 API 格式 | `docs/ARCHITECTURE.md` |
| 目前進度、待辦、已知問題、決策紀錄 | `docs/STATUS.md` |
| 版本變更 | `CHANGELOG.md` |

## 目錄與依賴方向

```
scripts/ ─┐
          ├─► rmvaes/  （核心，不 import showcase 或 scripts）
showcase/ ┘
showcase/lod, showcase/rod ─► showcase/common  （common 不 import lod/rod）
third_party/SCI            上游程式，只透過 showcase/lod/sci_pp.py 用 importlib 載入，不要修改
```

- 新的演算法程式放 `rmvaes/`；命令列入口放 `scripts/`；展示相關放 `showcase/`。
- 超參數只放在 `rmvaes/config.py`。路徑只透過 `rmvaes/paths.py`（`REPO_ROOT`、`resolve_repo_path`）。
- 不要再用 `sys.path.insert`。`rmvaes` 由 `uv sync` 以 editable 安裝；`showcase` 從 repo 根目錄以 `python -m` 執行。

## 常用指令（Windows，PowerShell 或 Git Bash）

```bash
uv sync                                      # 安裝依賴，含 dev 群組（pytest、ruff、httpx）
uv run pytest                                # 全部測試；沒有 CUDA / engine / 資料時 GPU 測試自動略過
uv run pytest -m "not gpu"                   # 只跑 CPU 測試，和 CI 一樣
uv run ruff check .                          # lint（CI 會跑）
uv run python scripts/export_engine.py       # 換 GPU 或換 TensorRT 版本後必跑
uv run python scripts/run_pipeline.py        # input-images/ → output-images-ours-rl/
uv run python scripts/benchmark.py --limit 100
uv run python -m showcase.lod                # http://127.0.0.1:7860
uv run python -m showcase.rod                # http://127.0.0.1:7861
```

前端在 `showcase/web`（Vite + React），改了 `src/` 要 `npm run build`，FastAPI 只提供 `dist/`。這台機器的 Node 是免安裝版，放在 `%LOCALAPPDATA%\node`，沒有加進 PATH；使用前在 PowerShell 執行 `$env:Path = "$env:LOCALAPPDATA\node;$env:Path"`。展示頁的讀者是專題評審，文案要白話、數字要誠實，不誇大。

## 必須遵守

1. **管線輸出必須逐位元不變。** 修改 `rmvaes/` 之前先執行 `uv run python scripts/regression.py record`，改完再執行 `compare`，結果必須是 `ALL IDENTICAL`。只有刻意修改演算法時才接受差異；這時要重新 record，並在 `docs/STATUS.md` 的決策紀錄寫下原因與新的數字。
2. **雙 stream 的結果要和單 stream 參考相同。** `tests/test_gpu_pipeline.py` 會檢查。動到 `pipeline.py` 的 stream、執行緒或記憶體池時，在有 GPU 的機器上執行 `uv run pytest -m gpu`。
3. **論文數字不能隨便改。** README 的表格是投稿結果。重跑實驗得到新數字時，另外記在 `docs/STATUS.md`，不要覆蓋 README 原表。
4. **不要 commit 資料或產物**：`input-images/`、`lod_images/`、`rod_images/`、`showcase/output/`、`*.engine`、`.regression/`。engine 綁定編譯它的 GPU。
5. **語言**：給使用者看的訊息（print、HTTP 錯誤、頁面文字）用繁體中文；docstring 與註解用英文，Google 風格（`Args:` / `Returns:` / `Raises:`），和現有程式一致。
6. **展示頁的契約**：`showcase/*/present.py` 輸出的 JSON key 和 `showcase/web/src/*.jsx` 一一對應；改 key 要同時改前端。manifest 欄位說明見 `docs/ARCHITECTURE.md`。
7. **`showcase/common/server.py` 不能加 `from __future__ import annotations`**，否則 FastAPI 會把 request body 當成 query 參數（已有測試擋住）。
8. 用 Python 寫 JSON 或設定檔。PowerShell 5.1 的 `Set-Content -Encoding utf8` 會加 BOM，`json.loads` 讀不了。

## 完成一個任務時

1. `uv run ruff check .`、`uv run pytest` 全過；動到 `rmvaes/` 的話，regression `compare` 也要過。
2. 更新 `docs/STATUS.md`：把完成的項目移到「已完成」，新增發現的問題或待辦。
3. 使用者看得到的改動寫進 `CHANGELOG.md` 的 `[Unreleased]`。
4. commit 訊息用 Conventional Commits（`feat:`、`fix:`、`refactor:`、`docs:`、`test:`、`chore:`），可加 scope，例如 `feat(showcase): ...`。不要直接 commit 到 `main`。
