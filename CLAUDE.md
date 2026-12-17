# CLAUDE.md

給在這個 repo 工作的開發者與 AI agent。開始任何任務前先讀這份，再看 [`docs/STATUS.md`](docs/STATUS.md) 的「下一步」與「已知問題」。

## 專案一句話

RM-VAES 是夜間自駕的影像前處理：神經網路只預測可解釋算子的參數，像素由降噪、色調曲線這些算子修改，目標是讓下游 YOLO 偵測得更好。**2026-12-13 起改以 ROD（Sony IMX490 24-bit 車載日夜場景的原始 RAW）為主資料集，從頭重建（#99）。** ROD 上的管線（決策紀錄 2026-12-14、12-15、12-16）：Bayer 四通道（線性、FP32）→ 線性域的 guided filter（ε = λ × 視窗平均亮度，λ 由網路預測，不用 GAT、不需要雜訊參數）→ 每個 2×2 格平均成一個 RGB 像素（`half_rgb`，1440×928）→ 色調曲線（固定的 log 壓到 [0, 1]，再接 8 段單調折線，斜率 = 8·softmax(θ)；θ 是網路預測的低解析度參數圖，R、G、B 共用同一條曲線；θ = 0 就是 `log` 基準）→ YOLO，整條端到端聯合訓練，以偵測結果判斷，即時標準是端到端每幀 P99 33 ms；沒有暗區分割，也不用 CLAHE。實作在 #103、#108–#110。

舊結果不在這個 repo：IMP2026 論文的版本（HDR → 8-bit LDR：CLAHE、高斯融合、Reinhard）是獨立的私有 repo `Laurence-R/rmvaes-imp2026`（#127）；LOD 時期的完整程式（HBD 管線、暗區分割、物體保護、GAT 降噪、消融）在 tag `imp2026-lod`（#124 刪除）。LOD 公開的 `RAW_dark` 不是原始 RAW（已去馬賽克、乘曝光比、套 BT.709、縮小），不再使用。計畫見 `docs/STATUS.md`。

## 文件只有三份

| 文件 | 內容 |
| --- | --- |
| `README.md` | 演算法、目前的結果、IMP2026 的論文數字、怎麼安裝與執行 |
| `CLAUDE.md`（本檔） | 工作規則、程式結構、實驗紀錄格式 |
| `docs/STATUS.md` | 下一步、已知問題、實驗數字、決策紀錄 |

待辦在 GitHub 看板：<https://github.com/users/Laurence-R/projects/3>。版本變更看 git log 與 PR，不另外維護 CHANGELOG。

## 程式結構

```
scripts/ ─► rmvaes/   （核心，不 import scripts）
rmvaes/preprocess ─► raw_denoise、tone_curve、upsample、detector_input、config   不依賴 eval、datasets、experiment
```

| 位置 | 內容 |
| --- | --- |
| `rmvaes/config.py`、`paths.py` | 超參數只放 `config.py`；路徑只透過 `paths.py`（`REPO_ROOT`、`resolve_repo_path`） |
| `rmvaes/tone_curve.py` | ROD 的可學色調曲線（#109）：`log_encode`（固定的 log，和 `log` 基準相同）→ K = 8 段等寬的單調折線，每段升幅 = softmax(θ)；`ToneCurve` 學全域 θ，可再加 #110 的低解析度 θ 圖（在低解析度算出節點再雙線性放大，每個像素的曲線是相鄰格子曲線的加權平均）；θ = 0 就是 `log` 基準 |
| `rmvaes/upsample.py` | 參數圖的雙線性放大（`resize_bilinear`）：寫成兩次矩陣乘法，數值同 `F.interpolate(align_corners=False)`，反向傳播快很多（58×90 → 928×1440 每通道約 0.8 ms → 幾乎不花時間） |
| `rmvaes/preprocess.py` | #110 的整段可學前處理（#121）：`RodPreprocessor` 把四通道平方根 code（R、Gr、Gb、B）→ 線性 DN → 降噪 → `half_rgb` → 色調曲線 → [0, 1] RGB；`predict=True` 加 `ParamPredictor`（1/16 解析度、三層 3×3 卷積加全圖平均，輸出 log λ 與 θ 的修正，最後一層初始化為 0）。模型轉成 FP16 也用 FP32 算、關掉 autocast；訓練時預設 checkpoint，反向時重算，省下每張約 0.5 GiB。由 `train_detector.py --pre fixed|predict` 接成 fork 的 `model.pre`（#118），填充值預設 0（#119）。`scale` < 1 時色調曲線之後用 `fit_detector` 縮小（雙線性 antialias，右下補 0 到 32 的倍數，原點不動，#125）；基準用同樣縮小的 `DetectorResize`，`detector_size` 算縮小後的內容與補齊後的大小 |
| `rmvaes/detector_input.py` | ROD 偵測器的輸入（#103）：`half_rgb_dn`（每個 2×2 格一個 RGB 像素，DN）、`bayer_planes_dn`（Bayer 四個平面 R、Gr、Gb、B，#120）、`encode_sqrt`（16-bit PNG 存 `round(16·√DN)`，誤差約雜訊的 1.6%）、`detector_input`（GPU 上解碼成線性值，再做基準的固定轉換 `linear` 或 `log`；解碼要用 FP32） |
| `rmvaes/raw_denoise.py` | ROD 的可學降噪（#108）：`relative_guided_filter` 在 Bayer 四通道的線性 DN 上做 guided filter，guide 是四通道平均，ε = λ × 視窗平均亮度（下限 1 DN）；`RawDenoiser` 學 `log_lambda`，可再加 #110 的低解析度 log λ 圖（雙線性放大）。`box_mean` 是視窗平均。要 FP32 |
| `rmvaes/datasets/` | `rod.py`（讀 ROD 的 24-bit RAW 與兩種標註格式；`read_planes` 讀成縮放到 [0, 1] 的 RGGB 四通道）、`layout.py`（ROD 的資料夾結構）、`splits.py`（切分規則，純函式）、`manifest.py`（清單讀寫與驗證）、`scenes.py`（縮圖） |
| `data/splits/` | 定案的資料清單（檔名 + SHA-256），影像不在 repo：`rod.json`（2026-12-13 定案，#100） |
| `rmvaes/eval/` | `metrics.py`（純函式的 mAP、P/R/F1、bootstrap，和 pycocotools 對齊） |
| `rmvaes/experiment/` | `start_run()`，每個實驗一個 run 資料夾（見下方） |
| `scripts/` | 命令列入口：`index_datasets.py`、`make_splits.py`（ROD 的切分與驗證）、`check_rod_raw.py`、`make_rod_detection_data.py`（`--layout rgb|bayer`）、`train_detector.py`（三通道資料加 `--input linear|log`，四通道資料加 `--pre fixed|predict`，兩者擇一；預設是 #110 的正式設定（#134 定案，四組只差 `--data` 與 `--input` / `--pre`）：YOLO26s、`--imgsz 1440`、`--detector-size 960`、batch 6、4 個 worker、`--aug noise-safe`、MuSGD lr 0.01（`RECIPE`，不用 `auto`）、100 個 epoch 不提前停止、填充值 0。`--detector-size` 讓前處理在 `--imgsz` 的完整解析度做完再縮小，驗證時把預測框放大回 loader 的座標）、`eval_detector.py`、`benchmark_detector.py`（ROD 基準從馬賽克到偵測結果的延遲）、`benchmark_operators.py`（可學算子在 1440×928 上的延遲） |

實作上要知道的事：

- **前處理要 FP32。** 線性 DN 到 2²⁴，guided filter 的視窗變異數是 `E[g²] − E[g]²`；`RodPreprocessor` 在模型轉成 FP16 時也用 FP32 算、關掉 autocast，平方根解碼也要 FP32。
- **偵測器用 ultralytics-hbd 訓練。** 專案裝的 PyPI `ultralytics` 會把 16-bit 影像讀成 8-bit；訓練與評估腳本要用 `PYTHONPATH=../ultralytics`（fork 的位置）放到前面，腳本會檢查。Windows 上 DataLoader 每個 worker 約占 2 GB 認可記憶體，超過認可上限時錯誤是 1455（表面上是 cuDNN 錯誤）。
- **顯示記憶體超過 10 GB 不會 OOM。** Windows WDDM 把顯示記憶體換到系統記憶體，每步慢 10–30 倍；試 batch 時看每步時間，不能只看有沒有報錯（STATUS 實驗數字）。
- **ROD 的相鄰編號是同一段影片的連續取樣**（#100）。切分、抽樣、bootstrap 都以連續編號的區塊為單位，不能逐張隨機；`data/splits/rod.json` 的 `group` 是 100 個編號一組。官方 Train 的標註是 LabelMe JSON，Valid 是 `class x1 y1 x2 y2` 的 txt，`rmvaes.datasets.rod.read_boxes` 兩種都讀。
- **ROD 的 RAW 已扣黑階、截在 0，是線性的 RGGB**（#101）。白階依拍攝條件（`rod.WHITE_LEVEL`，日 15,965,461、夜 15,990,553），不是 2^24 − 1；沒有白平衡與色彩矩陣。IMX490 線性合成幾次擷取：夜間 Bayer 域 `var ≈ 4.9·x`（DN），2×2 格最亮的像素 ≥ 約 2,500 之後 `a` 一路變大到幾百（不只兩段，STATUS 實驗數字，2026-12-16）；同一通道的雜訊有約 3×3 的空間相關（+0.15）。現有的雜訊估計在 ROD 上高估 `a` 約 1.5 倍（STATUS 已知問題 12–16）。
- **長時間的訓練（偵測器每個十幾小時）照這個做法**（#71）：
  - 在獨立的 git worktree 裡跑（`git worktree add ../RM-VAES-train <分支>`），用主目錄的 `.venv/Scripts/python.exe`，`PYTHONPATH=<fork>;<worktree>`（`<fork>` 見「換一台機器」）。設 `YOLO_OFFLINE=1`：ultralytics 一載入就查 DNS 確認連線，RTX 3080 這台要等約 37 秒才失敗，訓練看起來像卡住（2026-12-15）。Windows 的 DataLoader worker 會重新 import 訓練腳本，在同一個目錄切分支會讓訓練失敗。
  - `--runs-dir` 指向**主目錄的 `runs/`**，run 與權重只放這一個地方。`git worktree remove` 會刪掉 worktree 裡被 git 忽略的檔案（2026-12-07 的 C1 權重就是這樣遺失），移除前先 `git status --ignored` 確認裡面沒有要留的東西。
  - log 寫到主目錄的 `runs/<run 名稱>.log`（`runs/` 底下的檔案被忽略），不要寫在 worktree 裡，否則 run 會被標成 dirty。
  - 用 Windows 工作排程器執行，不要掛在 Claude Code 的背景工作底下（工作階段結束時會被終止）。排程會開一個 Windows Terminal 視窗，不要關；筆電要接電源、不要睡眠。
    ```powershell
    $a = New-ScheduledTaskAction -Execute powershell.exe -Argument '-NoProfile -Command "& ''C:\Program Files\Git\bin\bash.exe'' -l <腳本>.sh"'
    $s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Days 2)
    Register-ScheduledTask -TaskName <名稱> -Action $a -Settings $s -Trigger (New-ScheduledTaskTrigger -Once -At (Get-Date).AddYears(1))
    Start-ScheduledTask -TaskName <名稱>     # 中止：Stop-ScheduledTask；用完：Unregister-ScheduledTask
    ```
  - 訓練中不要用 Excel 開 run 資料夾的檔案：Excel 會鎖檔，ultralytics 下一個 epoch 寫 `results.csv` 時失敗而中止。要看就用 VS Code、記事本，或先複製一份。

## 實驗紀錄（`rmvaes/experiment/`）

```python
from rmvaes.experiment import start_run

with start_run(name="lr-seed0", experiment="main-table", config=cfg,
               files={"split": split_manifest}) as run:
    ...  # 產生影像、訓練、評估
    run.log_metrics("test", overall={"map50": 0.632}, per_class={"car": {"map50": 0.81}})
```

每次 run 寫到 `runs/<YYYY-MM-DD>-<name>/`：

| 檔案 | 內容 | 進版控 |
| --- | --- | --- |
| `run.json` | 名稱、experiment、`status`（`running` / `finished` / `failed`）、時間、命令列、tags、錯誤 | 是 |
| `config.json` | 完整設定 | 是 |
| `metrics.json` | `{split: {overall: {...}, per_class: {類別: {...}}}}` | 是 |
| `git.json` | `commit`、`branch`、`dirty`、未追蹤檔案清單 | 是 |
| `environment.json` | 套件版本、CUDA、GPU，以及 `uv.lock` 與 `files=` 指定檔案的 SHA-256 | 是 |
| `git.diff`、`run.log`、權重、預測結果 | 本機參考用 | 否 |

- 資料夾已存在、同一個 split 寫第二次指標，都會丟例外。要重跑就換名字（例如加 seed）。
- `dirty` 為真的 run 不能當正式成績：先 commit 再跑。
- `dirty` 不計 `runs/` 底下未追蹤的檔案（其他還沒 commit 的 run，例如訓練前產生資料的 run），但 `untracked` 照樣列出；其他未追蹤的檔案、追蹤檔的修改都算 dirty（#71）。
- run 資料夾裡新增的檔案預設不進版控；真的要追蹤某個小檔，到 `.gitignore` 加例外（`tests/test_experiment.py` 會檢查規則）。

## 換一台機器

對話記憶不會跟著換機器，接手時依序看：本檔 → `docs/STATUS.md` 的「下一步」與決策紀錄 → GitHub 看板與進行中的 issue（目前是 #99 與 sub-issue）。

1. repo 放在哪個資料夾都可以（RTX 3080 上是 `E:/RM-VAES`），[ultralytics-hbd fork](https://github.com/Laurence-R/ultralytics)（`main`）clone 到 repo 旁邊的 `ultralytics`（例如 `E:/ultralytics`）。訓練與評估腳本的 `--fork` 預設就是 repo 的上一層加 `ultralytics`，`PYTHONPATH` 也照這個位置設。
2. `uv sync`。torch 與 TensorRT 用 CUDA 12.6 的版本（`pyproject.toml`），支援到 RTX 40 系列（sm_90），RTX 50 系列（sm_120）不能用；`nvidia-smi` 右上角的 CUDA Version 要是 12.6 以上。裝完確認 `torch.cuda.is_available()` 是 True。
3. `gh auth login`（看板、issue、PR 都靠 `gh`）。
4. `uv run pytest`；TensorRT engine 綁定 GPU，`benchmark_detector.py` 每次都重新匯出。
5. 資料集根目錄一律用參數傳入；新機器的路徑記在 `docs/STATUS.md` 的現況。

## 常用指令（Windows，PowerShell 或 Git Bash）

```bash
uv sync                                      # 安裝依賴，含 dev 群組（pytest、ruff）
uv run pytest                                # 全部測試；沒有 CUDA / 資料時 GPU 測試自動略過
uv run pytest -m "not gpu"                   # 只跑 CPU 測試，和 CI 一樣
uv run ruff check .                          # lint（CI 會跑）
uv run python scripts/make_splits.py verify --data-root E:/datasets --dataset rod   # 手上的資料和清單相同嗎（全部重算 SHA-256）
```

## 必須遵守

1. **前處理的輸出不能無意間改變。** 重構 `rmvaes/` 的前處理（`preprocess`、`raw_denoise`、`tone_curve`、`upsample`、`detector_input`）時，用固定的輸入比對改動前後的輸出與梯度，必須逐位元相同（ROD 前處理的 regression 腳本還沒寫，#124 的接著做）；`tests/test_preprocess.py` 等測試要過。只有刻意修改演算法時才接受差異，並在 `docs/STATUS.md` 的決策紀錄寫下原因，之前的成績要重跑。
2. **正式成績只比同一套設定。** 四組（`linear`、`log`、`--pre fixed`、`--pre predict`）要同樣的偵測器、輸入尺寸、增強、batch 與 epoch；設定改了，四組都要重跑。
3. **論文數字不能改。** README「IMP2026 的結果」的表格是投稿結果。新數字記在 `docs/STATUS.md`。
4. **不要 commit 資料或產物**：資料集、`*.engine`、`*.onnx`、run 資料夾裡的權重與預測結果。run 資料夾的五個小檔（`run.json`、`config.json`、`metrics.json`、`git.json`、`environment.json`）要 commit。
5. **語言**：和使用者對話、給使用者看的訊息（print、例外訊息）都用繁體中文；docstring 與註解用英文，Google 風格（`Args:` / `Returns:` / `Raises:`）。
6. **評估指標是純函式。** `rmvaes/eval/metrics.py` 不碰 GPU、不讀檔，改動要有 `tests/test_metrics.py` 的測試。
7. **`data/splits/` 的清單一旦定案，就不要重新產生覆蓋。** 實驗只讀清單。真的要改切分，要在 `docs/STATUS.md` 寫下原因，之前的成績全部作廢重跑。資料集的根目錄各機器不同，一律用參數傳入。
8. 用 Python 寫 JSON 或設定檔。PowerShell 5.1 的 `Set-Content -Encoding utf8` 會加 BOM，`json.loads` 讀不了。

## 工作流程

1. 一個 issue 一條分支，直接從 `main` 開，做完開 PR 合回 `main`。不要疊 PR，不要直接 commit 到 `main`。
   - 進度記在 GitHub 看板（<https://github.com/users/Laurence-R/projects/3>）：開始做設 In progress、訓練中設 Running、開 PR 設 Review、完成設 Done，跑出的 run 名稱填 Run ID。
   - PR 內文寫 `Closes #N`，PR 才會連到 issue 與看板。issue 要留到分析才關的，把實作拆成 sub-issue 讓 PR 關閉。
   - 新的 issue 掛到對應的 parent（目前開著的是 #99 以 ROD 重建研究）。
   - issue 內文一律用七段 `###` 標題：類型（功能／實驗／研究／追蹤／重構／文件／部署）、背景、目標、做法（含步驟清單）、完成條件（可檢查的清單）、依賴（上層／需要先完成／接著做）、紀錄（分支、PR、run、結果，做的過程中更新）。網頁上開 issue 用 `.github/ISSUE_TEMPLATE/task.yml`；`gh issue create` 不經過範本，要自己照這個格式寫 `--body-file`。
2. 完成前：`uv run ruff check .`、`uv run pytest` 全過；動到 `rmvaes/` 的前處理時照必須遵守第 1 條比對輸出。
3. 有新的決策、實驗數字或已知問題，才更新 `docs/STATUS.md`。FigJam 看板（<https://www.figma.com/board/LA2LjX1lUZiGlAh6XLU0Wt/RM-VAES-Design>）的「路線圖」和 GitHub 看板一起更新：節點顏色對應狀態（圖例在路線圖底部）。完成的工作記在 PR 與 issue，不另外列清單。
4. commit 訊息用 Conventional Commits（`feat:`、`fix:`、`refactor:`、`docs:`、`test:`、`chore:`），可加 scope。
