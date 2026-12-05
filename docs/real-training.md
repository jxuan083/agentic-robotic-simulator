# 實機資料轉換與 ACT 訓練

本文件給要用實機示範訓練 ACT（或 VLA）的人：怎麼把實機 episode（`control.jsonl`、各相機 `frames.jsonl` 與影像、`manifest.json`、`review.json`）轉成 LeRobot 資料集、怎麼檢查、怎麼訓練。**ACT 是保留的選項，決賽不使用**：決賽的方塊和柴犬玩偶都用程式夾取（見 [real-task.md](real-task.md)）。這裡的工具與已建好的資料版本留給決賽後或需要時使用。

資料來源以停放位輪次採集為主（`tools/lab_day.sh grasp`，錄法見 [real-progress.md](real-progress.md#一筆示範的錄法)）：每筆從起姿示範夾起到抬穩，程式放進米盤，目標方塊由 D455 隨機抽選。程式夾取的自動回合與失敗時的人工示範（`tools/lab_day.sh auto`，見 [real-dagger.md](real-dagger.md)）也用同一格式。較早從任務卡採集台錄的起姿／交接資料仍可用 `--segment handoff` 轉換。

## 環境

訓練端使用獨立的 venv，和實機執行端、模擬端的環境分開，安裝步驟見 [`requirements-train.txt`](../requirements-train.txt)。實測環境（2026-11-25，RTX 5090）：

| 項目 | 版本 |
|---|---|
| Python | 3.10.14 |
| PyTorch | 2.7.1+cu128（CUDA 12.8，含 Blackwell sm_120） |
| torchvision | 0.22.1+cu128 |
| LeRobot | 0.4.3（和 LeHome 的 ACT 設定、`requirements-real.txt` 相同） |
| GPU／驅動 | RTX 5090／580.126.18 |

LeRobot 0.4.3 要求 PyTorch 低於 2.8。PyPI 上的 2.7.1 是 CUDA 12.6 版，不支援 5090，所以 PyTorch 要先從 cu128 套件來源安裝，再裝 LeRobot。

## 轉換

```bash
.venv-train/bin/python tools/real_to_lerobot.py outputs/<session> --out outputs/datasets/<名稱>
.venv-train/bin/python tools/check_real_dataset.py outputs/datasets/<名稱>      # 逐幀和原始 episode 比對
```

**欄位對應**：每個 `control.jsonl` 列對應一個訓練幀，順序照 LeRobot 的「先觀測、再送動作」。

| LeRobot 欄位 | 來源 |
|---|---|
| `action`（6） | 該列的 `arms.<臂>.command` |
| `observation.state`（6） | **上一列**的 `arms.<臂>.readback`。實機每一列都是先送命令再讀回，所以上一列的讀回才是送出這個命令前看到的狀態 |
| `observation.images.<相機>` | 各相機影格中，離上一列讀回時間最近、而且在這列命令送出前拍到的那張 |
| `observation.environment_state` | 目標條件（`--condition`，見下節） |
| `timestamp`、`frame_index` | 依名目控制頻率排列；原始時間存在 `meta/trc_sources.jsonl` 的列號裡 |
| `task_is_policy`、`is_handoff` | DAgger 加權用的控制來源；交接幀標記 |
| `task` | 由任務卡產生的語言指令，預設英文，例如 "Put the red block in the beige tray."；`--language zh` 改成中文「把紅色方塊放進米色盤」。同色方塊不只一顆時加上方位（"the left blue block"／「左邊的藍色方塊」）。兩種語言都存在 `meta/trc_sources.jsonl` |

- 關節名稱與順序照 manifest 的 `joint_names`。
- 單位維持錄製時的值：五個身體關節是校正後的度數，夾爪是開啟 %，和 LeRobot SO-101 的慣例相同。
- 不經過暫定的關節映射（`real_joints`），也不計算末端位姿。
- 只轉 RGB，不轉深度。影像預設存成影片（`--no-video` 改存 PNG）。

**選段**（`--segment`）：

| 模式 | 範圍 | 適用 |
|---|---|---|
| `task`（預設） | 從第一個動作（`training_ranges.grasp[0]`）到放置結束（`training_ranges.place[1]`）；沒有放置段時到抬穩 | 停放位輪次 |
| `grasp`、`place` | 只取夾取段或放置段，供拆成兩個策略 | 停放位輪次 |
| `handoff` | 從 `review.json` 的交接幀到 `training_range` 的終點 | 任務卡採集台 |
| `review` | 整個 `training_range` | 任務卡採集台 |
| `full` | 整筆，從第 1 列開始（第 0 列之前沒有讀回可當觀測） | 任何 |

**處理選項**：

| 選項 | 預設 | 作用 |
|---|---|---|
| `--max-still-s` | 0.3 | 手臂與夾爪命令都靜止的段落只保留前 0.3 秒（身體關節 < 3°/s 且夾爪 < 5%/s 算靜止），避免 ACT 學到長停頓而停在半路；`0` 全部保留 |
| `--regrasp keep\|skip` | `keep` | 段落中夾爪閉合、張開又閉合（修正過的夾空）時保留並標記，或整筆排除 |
| `--handoff-jitter k` | 0 | 另外從段落起點前、後各 1…k 幀起算，各存一段。原始 episode 保留了接近過程，同一筆示範可涵蓋略有不同的起手姿態 |
| `--max-offset-ms` | 25 | 相機影格和觀測讀回的容許時間差（半個 20 Hz 週期） |
| `--late-run`、`--late-ms` | 2、70 | 超過 `--max-offset-ms` 的影格，連續不超過 2 列、且在 70 ms 內時仍保留，數量記在 `trc_conversion.json` 的 `late_camera_rows`。腕相機單幀掉落不會讓整筆被排除 |
| `--modes` | `demonstration` | 收錄的錄製模式，逗號分隔；程式夾取回合加 `script`，DAgger 回合加 `dagger` |
| `--include-failed` | 關 | 收錄操作者判失敗的筆 |
| `--allow-fake` | 關 | 收錄 `source: fake`，只限流程測試 |

不做動作平滑。實測示範（2026-11-25）的指令二階差分 RMS 只有 0.09–0.21 °/幀²。

**排除規則**：每一筆都會印出收錄或排除，原因同時寫進 `meta/trc_conversion.json`。下列情況排除：

- 讀回檢查沒通過；
- 操作者取消，或判失敗（除非 `--include-failed`）；
- 沒有 `review.json`（`full` 模式除外），或缺所選段落的標記；
- 控制間隔超過 1.5 個週期；
- 相機配對超出容許；
- 臂名不符；
- 錄製模式不在 `--modes` 裡；
- 有條件的轉換缺 `target.d455`；
- `source: fake`（除非 `--allow-fake`）；
- `--regrasp skip` 時段落內重夾。

**追溯**：

- `meta/trc_sources.jsonl`：每個 LeRobot episode 一行，記錄來源 episode、選段、起點偏移、交接幀、`review.json` 各標記、任務卡、兩種語言的指令、條件向量、標記像素、`round` 與 `scene`、程式版本、每幀對應的控制列與相機影格，以及相機配對時間差。
- `meta/trc_conversion.json`：轉換選項、版本、觀測規則，以及收錄和排除清單。
- 一次轉換的所有 episode 必須有相同的控制頻率與相機組；不同的要分開轉。

## 停放位輪次資料

```bash
# A：只有座標條件
.venv-train/bin/python tools/real_to_lerobot.py outputs/<日期>-park --out outputs/datasets/park-A --condition target+place
# B：只有視覺標記（global 影像上目標畫圓圈、落點畫方框）
.venv-train/bin/python tools/real_to_lerobot.py outputs/<日期>-park --out outputs/datasets/park-B --markers
# C：兩者都用
.venv-train/bin/python tools/real_to_lerobot.py outputs/<日期>-park --out outputs/datasets/park-C --condition target+place --markers
.venv-train/bin/python tools/check_real_dataset.py outputs/datasets/park-C
```

- **條件**（`--condition target|target+place`）：每筆固定的向量，寫成 `observation.environment_state`。LeRobot ACT 會自動把它當成一個獨立的 ENV token，模型不用改。

  | 欄位 | 來源 |
  |---|---|
  | `target_x_mm`、`target_y_mm` | `review.json` 的 `target.d455`（開錄畫面，固定盤角的托盤座標） |
  | `target_sin4yaw`、`target_cos4yaw` | 目標 yaw ×4：正方體每 90° 重複，用 sin／cos 才在 0°／90° 交界連續 |
  | `place_x_mm`、`place_y_mm`（`target+place`） | 回停放位後 D455 量到的實際落點 `place_target.landed_d455`；沒有時退回參考格位 `xy_mm` |

  條件和動作要一致，所以放置用實際落點而不是格位中心。柴犬玩偶的條件是基座座標 mm 加上 sin／cos(2×朝向)（電車每 180° 重複），見 [plush.md](plush.md)。
- **視覺標記**（`--markers`）：在 global 影像的每一幀，於目標的開錄像素畫綠色圓圈、在落點像素畫綠色方框（`agentic_sim.real_dataset.draw_markers`）。D455 固定，所以訓練和執行時畫法完全一致，標記也不會被手臂擋住。綠色不是任何方塊或托盤的顏色。**執行時必須呼叫同一個函式**，在即時 global 影像上用選定方塊和目標格位的像素畫上標記。腕相機不畫。
- **採集中檢查**：`tools/check_park_session.py <session> --last 20`（`lab_day.sh datacheck`，唯讀、不需 LeRobot）用同一套選段規則檢查最新幾筆能否收錄，並列出現場要修正的問題：D455 目標或落點沒找到、放得太擠、夾取段的 wrist_roll 轉動量、示範長度、遲到的相機列。

**資料增強**：`configs/real_training/act_right.yaml` 開啟 LeRobot 的影像增強。每張影像最多套 3 種，各相機獨立抽樣，只在訓練時生效：

| 增強 | 範圍 | 為何收窄 |
|---|---|---|
| 亮度、對比、銳利度 | 0.75–1.25、0.8–1.2、0.5–1.5 | — |
| 飽和度 | 0.7–1.3 | — |
| 色相 | ±0.02（權重 0.5） | 顏色決定要夾哪顆，紅／黃不能偏到粉盤或米盤的顏色 |
| 旋轉、平移 | ±2°、2%（約 13 px） | D455 固定，條件以托盤 mm 計，大幅平移會讓影像和座標對不上 |

**條件有效性檢查**：

```bash
.venv-train/bin/python tools/check_act_condition.py outputs/train/<run>/checkpoints/last/pretrained_model outputs/datasets/park-C
```

這個工具取每筆的第一幀，把開錄畫面裡來源盤的其他方塊輪流當成目標（換條件向量；有標記的資料集則從原始影像重畫圓圈），比較整個預測動作塊和真正目標的差異。

- `chunk_diff_deg_mean` 接近 0：模型忽略了條件。
- `pan_same_sign_share`：換到左右兩側的方塊時，`shoulder_pan` 轉動方向一致的比例。
- 用訓練集只能證明條件有被讀到；要判斷能否泛化，要把留出的幾輪另外轉成一個資料集來測。

建議的比較方式：收到約 40 筆（10 輪）後，A、B、C 各訓練一次，用留出的 2 輪跑這個檢查，再決定訓練版本。

**實資料驗證**（2026-11-25 的 5 筆試錄，只有夾取段、沒有落點；LeRobot 0.4.4）：

| 步驟 | 結果 |
|---|---|
| 轉換 `--condition target --markers` | 收錄 4 筆、820 幀；1 筆因操作者判失敗被排除 |
| 讀回核對 | 狀態、動作、條件向量、語言指令全部一致；含標記的影像每通道平均差最大 2.11（0–255） |
| 訓練 20 步 | checkpoint 的 `input_features` 含 `observation.environment_state`（ENV，4 維）；loss 60 → 12 |
| 推論、條件檢查 | 兩項流程都能跑；其中一筆的來源盤有第二顆方塊，可做替換測試 |

## 訓練資料版本

`tools/build_training_release.py` 一次檢查多個 session 的所有 episode，把通過的轉成兩個資料集，原始 episode 不搬動也不複製：

```bash
python tools/build_training_release.py --outputs outputs --sessions <日期>-park <日期>-auto --release <新目錄>
```

- 在轉換工具自己的檢查之外，另外檢查：同一段錄製重複出現只收一次；閉爪時的夾取中心（校正檔關節模型減去下垂補償）離 D455 目標超過 30 mm 時排除（夾到別顆）；依來源分成人工示範（`P…`）、程式失敗後的人工示範（`H…`）、程式夾取（`S…`）。
- 處理：靜止段保留 0.3 秒、重夾保留並標記、同色目標在指令中加上方位。
- 輸出：`act_grasp/`（起姿 → 抬穩，條件為目標 x、y、sin／cos 4×yaw，global 影像畫目標圓圈）、`vla_task/`（起姿 → 放置後抬起，含程式放置，語言指令）、`episodes.json`（每筆的來源、檢查結果與收錄與否）、`splits.json`（依來源分的 episode 索引，供人工／程式／全部的比較）、`coverage.png`（目標在 D455 基準圖上的分布）、`README.md`。
- 第一版（2026-11-27 建立，兩個 session）：

  | 資料集 | 人工示範 | 程式失敗後人工示範 | 程式夾取 | 合計 |
  |---|---|---|---|---|
  | `act_grasp` | 38 | 7 | 32 | 77 |
  | `vla_task` | 35 | 7 | 31 | 73 |

  ACT 資料集的顏色：藍 37、紅 20、黃 20；目標範圍（托盤座標）x 12–139 mm、y 14–172 mm。被排除的筆主要是腕相機時間戳缺口、控制間隔超過 1.5 個週期，以及兩筆夾到別顆。

## 訓練與推論檢查

```bash
.venv-train/bin/lerobot-train --config_path configs/real_training/act_right.yaml \
    --dataset.root outputs/datasets/<名稱> --output_dir outputs/train/<run>
.venv-train/bin/python tools/check_act_checkpoint.py outputs/train/<run>/checkpoints/last/pretrained_model \
    outputs/datasets/<名稱>
```

- `configs/real_training/act_right.yaml` 取自 LeHome 的 `train_act.yaml`（batch 16、30000 步），改成單臂。輸入輸出形狀由資料集讀取，任何相機解析度都能用。數值是暫定的：直接沿用 LeHome 雙臂任務的設定，沒有針對本任務調過。
- `act_right_smoke.yaml` 只用來檢查流程。
- `check_act_checkpoint.py` 載入 checkpoint 和它存下的前後處理器，對資料集影格跑 `select_action`，確認推論路徑可用。不評估品質。
- 實機執行：`agentic_sim.real_policy` 以同樣的觀測格式讓 checkpoint 驅動 follower，目前接在柴犬玩偶的夾取（`PLUSH_POLICY=<…/pretrained_model> tools/lab_day.sh task-server`，見 [real-task.md](real-task.md)）。每步關節變化超過 6° 時以每步 6° 帶過去，超過 15°、按 Esc 或超過 20 秒時原地停住。

## 假資料驗證

```bash
python3 -S tools/real_teleop.py fake --arms right --output outputs/fake-training/fake-right
python3 -S tools/real_collection.py --fake --demo --session outputs/fake-training/session
.venv-train/bin/python tools/real_to_lerobot.py outputs/fake-training --out outputs/datasets/fake-act --allow-fake --handoff-jitter 1
.venv-train/bin/python tools/check_real_dataset.py outputs/datasets/fake-act
.venv-train/bin/lerobot-train --config_path configs/real_training/act_right_smoke.yaml
.venv-train/bin/python tools/check_act_checkpoint.py outputs/train/act_right_smoke/checkpoints/last/pretrained_model outputs/datasets/fake-act
```

實測（2026-11-25，訓練機）：

| 步驟 | 結果 |
|---|---|
| 轉換 | 4 筆假 episode：收錄 2 筆示範，各 3 段起點抖動，共 6 段 36 幀；手動短錄與 DAgger 回合因錄製模式被排除，並寫出原因 |
| 讀回核對 | 6 段、36 幀全部一致：狀態、動作、語言指令、交接標記。影像經影片編碼後，每個像素通道的平均差最大 2.15（0–255） |
| 訓練 | ACT 52M 參數，20 步，loss 55 → 9，checkpoint 存檔，約 2 秒 |
| 推論 | 從 checkpoint 載入，在 `cuda:0` 上輸出 6 維動作，數值有限 |
| 單元測試 | `tests/test_real_dataset.py`：選段、觀測配對、起點抖動、排除原因、語言指令 |

假資料只有 6 幀的訓練段，影像也是合成的，只能證明流程能跑通，不代表訓練結果。

## 限制與延伸

- 決賽不使用 ACT；本文件沒有實機方塊 ACT 的閉環成功率。柴犬玩偶 ACT 的 MuJoCo 研究結果見 [plush.md](plush.md)。
- **VLA**（GR00T、π0.5）：需要的資料版本可能和 LeRobot 0.4 寫出的 v3.0 不同。原始 episode 是唯一真值，需要時另外轉，不必重錄；兩種語言的指令都已保存。
- **訓練段**：預設整段（`task`）。整段效果不好時，可改用 `grasp` 和 `place` 拆成兩個策略，不必重錄。
