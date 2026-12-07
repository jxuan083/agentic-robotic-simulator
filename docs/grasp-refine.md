# 程式夾法的示範引導迭代

這份文件給要調整或驗收程式夾法的人：一輪迭代怎麼做、驗收規則、可調的參數和紀錄格式。

方塊和玩偶的夾取都是程式技能。程式由 Claude Code 依 D455 畫面和人工示範寫成，做法參考 Code as Policies（用程式表達策略）。程式在某些位置或姿態會失敗，例如盤緣、安全區邊界、玩偶倒下的姿態。每一輪的資料來源有兩種：每次實機夾取自動記下的紀錄（彙整成成功率地圖），以及操作者在失敗處用 leader 做的少量示範。Agent 依這些資料提出參數或規則的候選，在 MuJoCo 用大量隨機情況比較，操作者核准後上機，在同樣的條件下重量一次。

**用模擬比較之前，先確認模擬的擺放姿勢和實機一樣**（用側拍照片對照；位置和朝向本來就隨機）。每次上機的 D455 畫面和結果都存下來，下一輪再拿來對照。

**分工**：模擬用來快速選夾法（夾哪個部位、開合方向、能不能到、會不會撞盤壁）；夾深一點、張開量、轉腕限制這類數值的小調整直接在實機做，由 Agent 讀當下的夾爪讀數、D455 畫面和側拍，一次改一個值、和現行版用同樣擺法對照（玩偶各 4 次）。依 p1–p5 的紀錄，最有效的幾次改進（轉腕照計畫方向、側躺抓點 56 → 44 mm、夾空門檻 9.2%）都是在實機上找到的，模擬看不到軟布偶被壓扁和硬體行為。

這是「有人在迴路裡」的技能修正：人提供示範並核准上機，Agent 修改程式。系統不會自己改自己，所以不稱為 recursive self-improvement。相關做法有 Code as Policies、Voyager 的技能庫（技能失敗後修正再存回），以及 HG-DAgger（失敗時由人接手）。我們不宣稱這是新方法。

Claude Code 執行時的操作步驟寫在 `.claude/skills/grasp-refine/SKILL.md`。玩偶夾法的各版改動與實測見 `docs/plush.md` 的「版本演進」。開始調夾法前，相機位姿、托盤框和下垂補償 `CORR` 要先照 `.claude/skills/rig-setup/SKILL.md` 校好，否則夾法會去補校正的誤差。

## 一輪的步驟

| 步驟 | 誰 | 入口 | 產出 |
|---|---|---|---|
| 1. 量 | 操作者擺放，手臂執行 | `LABEL=<版本> tools/lab_day.sh grasp-map plush`（或 `block`；加 `--stay`，兩次之間停在起始姿勢，不回停放位） | `outputs/grasp_trials.jsonl` 每次一行 |
| 2. 看圖 | Agent | `tools/lab_day.sh grasp-map report plush` | `outputs/grasp_map/plush.png`、`.json`：每個版本一欄，每格 k/n |
| 3. 示範 | 操作者 | 玩偶 `tools/lab_day.sh plush`；方塊 `tools/lab_day.sh grasp`。物件擺在失敗的位置或姿態，每處 2–3 筆 | 一般的示範 episode（含 D455、腕相機、閉爪標記） |
| 4. 讀示範 | Agent | `tools/grasp_map.py demos outputs/<日期>-plush` | 每筆閉爪時的抓點，換算成程式參數（徑向、切向、高度、張開量、夾住讀數）和中位數；玩偶另依姿態分組 |
| 5. 改 | Agent 提出，操作者核准 | `configs/real_plush.json` 的 `grasp`（新的 `version`），或程式裡依位置、姿態的規則 | 新版本 |
| 6. 一致性檢查 | Agent；姿勢由操作者確認 | `tools/sim_plush_pose.py` 照實機側拍擺出同樣的姿勢；參考用：`tools/sim_plush_study.py replay --label <實機的版本>` 在模擬重播實機那幾次 | 模擬的姿勢類別；重播的實機 k/n 和模擬成功率 |
| 7. 模擬比較 | Agent | 玩偶：`tools/sim_plush_study.py`（隨機姿態、位置、感測與執行誤差，新舊版在同一個場景上比）；坐姿夾頭的幾何檢查 `tools/sim_plush_grasp.py --kinds real --yaws 0 60 120`；相關測試 | 每種姿態新舊版的 k/n（換一批沒看過的情況） |
| 8. 再量 | 同步驟 1；試候選參數時加 `PLUSH_GRASP=<參數 JSON>`，不改設定檔 | 同樣的擺法、同樣次數 | 地圖上新舊版本並排；回到步驟 6，用新的紀錄再檢查一次 |

- 量測時，每次從停放位用 D455 看、程式夾起、抬穩、放回原處、回停放位。夾空就張開、回停放位。
- 成功與否用夾爪讀數判斷，和任務伺服器相同：方塊高於 `HELD_PCT`；玩偶依 `held_pct` 與 D455 複查（規則見 `docs/plush.md` 的「夾住判定」）。
- 任務伺服器的每次夾取也會記進同一份紀錄（`source: task-server`）。

## 驗收規則

- 新舊版用同樣的擺法、同樣次數量測。
  - 玩偶預設自由擺放 12 次（`--count` 可改），由程式判斷姿態；各種姿態和朝向都要擺到，不要只擺坐姿。
  - 玩偶指定格子時（`--cells i,j ...`），車身朝向輪流 0°、60°、120°，每格 3 次。
  - 方塊每格 2 次，朝向隨意。
- 每次照 D455 實際看到的位置分格，不照要求的位置。
- 報告寫 k/n，不只寫百分比；玩偶依姿態分列。一格只有 2–3 次，單格差 1 次不算改善，要看整體和邊界區的合計。
- 示範的位置記在示範 session，驗收照全部格子量。示範過的格子進步、其他格子沒退步，才算這一版有效。
- 模擬只用來排除錯的方向、縮小範圍，以實機 k/n 為準。
- 失敗的原檔保留，包括腕相機和紀錄。

## 可調的東西

| 技能 | 參數 | 位置 |
|---|---|---|
| 玩偶程式夾法（共用） | `radial_mm`、`tangential_mm`（抓點偏移）、`below_top_mm`（抓點在頂端下多深）、`open_pct`、`close_pct`、`held_pct`、`lift_mm` | `configs/real_plush.json` 的 `grasp` |
| 玩偶程式夾法（各姿態） | 上列參數的覆寫，以及斜傾的開合方向來源 `lean_grip`、半寬 `lean_half_mm`；側躺的夾取高度 `side_z_mm`、夾哪個部位 `side_near_margin_mm`；部位尺寸 `part_size_mm` 與張開餘量 `open_margin_mm` | `configs/real_plush.json` 的 `grasp.states` |
| 方塊程式夾取 | `GRASP_M`（夾取高度）、`RETRY_OUT_MM`（重試往外補）、下垂補償 `CORR` | `agentic_sim/real_place.py`、`tools/real_task_server.py`、`tools/lab_day.sh` |
| 兩者 | 依位置的規則，例如「靠盤右緣時抓點往左移」 | 寫進對應的程式，並加測試 |

坐姿夾頭在 MuJoCo 的容許範圍（剛體頭）：徑向 −15 到 +5 mm、切向 ±7 mm、頭頂下 15–35 mm，見 `docs/plush.md`。

## 紀錄格式

`outputs/grasp_trials.jsonl` 每次夾取一行，欄位如下。

| 欄位 | 內容 |
|---|---|
| `time` | 時間 |
| `object` | `block` 或 `plush` |
| `color` | 方塊顏色，玩偶是 `plush` |
| `x`、`y` | D455 量到的位置，基座座標 m |
| `yaw_deg` | 朝向 |
| `success` | 是否夾到 |
| `reason` | 失敗原因：`missed`、`fallen`、`IK 無解`、`抬起 IK 無解` |
| `gripper_pct` | 夾爪讀數 |
| `version` | 參數版本 |
| `method` | `program` 或 `act` |
| `source` | `grasp-map`、`task-server` 或 `auto` |

- grasp-map 另外記 `cell`、`session` 和要求的朝向 `asked_yaw_deg`；玩偶再記 D455 判斷的姿態 `seen_state`。
- 玩偶另外記：
  - `seen`：當時看到的姿態、高度、外形、頂端外形、部位；
  - `plan`：實際的抓點、高度和參數；
  - `held_by`：由 D455 複查判定夾住與否時為 `d455`；
  - `look`：那次看桌面的 D455 畫面檔（`outputs/looks/<run>/look-*.npz`），可離線重跑偵測器。

## 基線：方塊（2026-11-27）

`tools/grasp_map.py import-auto outputs/261127-auto` 把 2026-11-27 的程式自動收集匯入成 45 筆紀錄，版本 `1127-auto`：成功 32、夾空 13（71%）。用 40 mm 的格子看：

- 粉盤右緣（x 220、y 100 mm 那格）4/9，夾空最集中；
- 安全區邊界附近（x 260、y 180 mm 那格）8/11；
- 其他格大多全部成功或只失敗 1 次。

這和指導老師的觀察一致：失敗集中在盤緣和安全區邊界，所以示範先從這兩區開始。

同日的人工示範（`outputs/261127-park`，40 筆）用 `demos` 讀出來的中位數：

- 閉爪點比方塊中心往外 2 mm、往左 2 mm；
- 抓點高度 35 mm，和程式相同；
- 夾爪張開 26%，夾住讀數 17%。

方塊目前的實測：
- 實驗室手臂決賽演練（不經聊天，2026-12-01、2026-12-02）：夾取都是 12/13，每顆約 28 秒；
- 比賽手臂（練習場地，2026-12-04）：照 `rig-setup` 重新校正後，20 次下爪 19 次夾起。
