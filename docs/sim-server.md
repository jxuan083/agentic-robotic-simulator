# 實驗設定、選單與模擬伺服器

這份文件給要啟動模擬器、寫腳本或接上聊天層的人：說明實驗設定檔的格式、互動選單 `tools/sim.py`、常駐模擬伺服器，以及 Isaac、MuJoCo 與實機任務伺服器共用的控制協定。MuJoCo 版的細節見 [mujoco-backend.md](mujoco-backend.md)，兩個引擎的比較見 [cross-engine-comparison.md](cross-engine-comparison.md)。

選單有兩種執行方式：
- **伺服器在跑**：把請求送給伺服器，不必重開模擬器。Isaac 重建場景約 1 秒，MuJoCo 載入實驗約 0.2 秒。
- **伺服器沒在跑**（或加 `--direct`）：啟動一次性的程式。Isaac：手動操作用 `scripts/isaac_ee_teleop.py`，自動驗收用 `tools/run_acceptance.sh`；MuJoCo：`scripts/mujoco_ee_teleop.py` 與 `tools/run_acceptance_mujoco.sh`。

## 主機端 Python 環境（uv）

選單、實驗設定、協定與純邏輯測試都在主機上執行，不需要 Isaac 容器。

```bash
uv sync                  # 依 uv.lock 建立 .venv（Python 3.11）
uv run pytest -q         # 純 Python 測試
uv run tools/sim.py      # 選單
```

- 依賴鎖定在 `pyproject.toml` 與 `uv.lock`。
- Isaac Sim 在自己的容器中執行，不使用這個環境；同一組測試也可以在容器內跑：`docker/isaac/run.sh /isaac-sim/python.sh -m pytest -q tests`。

## 常駐伺服器

### Isaac

```bash
export DISPLAY=:1                  # Isaac 視窗所在的 X display，依機器而定
docker/isaac/server.sh up          # 背景啟動，等到伺服器回應為止（冷啟動約 30 秒，含載入預設實驗）
uv run tools/sim.py                # 任何 terminal：選實驗與模式，送到伺服器
docker/isaac/server.sh status      # 容器狀態與伺服器狀態
docker/isaac/server.sh logs        # 追蹤伺服器 log
docker/isaac/server.sh down        # 停止並移除容器
```

- 伺服器跑在 `docker/isaac/compose.yaml` 定義的容器 `ars-isaac-server` 裡，映像、快取與掛載都和 `docker/isaac/run.sh` 相同。
- 啟動時載入的實驗由 `ISAAC_SERVER_EXPERIMENT` 指定，預設 `minimal_pick_place`。
- Isaac 視窗一直留在桌面上，手動操作照舊在視窗中進行。關掉選單的 terminal 不會關閉 Isaac。
- 選單在伺服器執行時也可以選「停止伺服器」；非互動用法是 `uv run tools/sim.py --server up|down|status`。

### MuJoCo

MuJoCo 伺服器是主機上的背景程序：`tools/mujoco_server.sh up|down|status|logs`（埠 47802），協定與指令和 Isaac 相同。`MUJOCO_SERVER_HEADLESS=1` 不開視窗，`MUJOCO_SERVER_EXPERIMENT` 指定啟動時的實驗。細節見 [mujoco-backend.md](mujoco-backend.md#啟動)。

### 透過伺服器跑自動驗收

- 伺服器先重建場景並載入驗收腳本，接著要求視窗管理員把模擬器視窗切到前景，然後開始注入事件。執行中請不要操作桌面。
- 選單會顯示進度，結束後印出結果。
- 結果寫在 `outputs/acceptance/<實驗>/`（Isaac）或 `outputs/acceptance/mujoco/<實驗>/`（MuJoCo）：`<情境>.json`、`.csv`，有錄影時另有 `.mp4`。檔案擁有者會改回主機使用者。
- 驗收結束後，伺服器重建一個一般的操作 session，選項和驗收前相同。
- 視窗失焦時輸入會被丟棄，結果裡會帶 `warning`，選單會印出 WARNING，該次結果不算數。

## 實驗設定檔

一個實驗一個檔案：`configs/experiments/<name>.yaml`。檔案只引用其他設定，不重複寫數值，所以改場景只需要改一個地方。

| 實驗 | 引擎 | 場景 |
|---|---|---|
| `minimal_pick_place` | Isaac、MuJoCo | 最小桌面場景，1–8 顆積木的手動抓放（數值暫定，見 [isaac-ee-teleop.md](isaac-ee-teleop.md#場景數值暫定)） |
| `lab_20261120` | Isaac、MuJoCo | 實驗室單臂配置（2026-11-20），含 D455 俯視相機與腕部相機視角，見 [lab-scene-cameras.md](lab-scene-cameras.md) |
| `lab_20261125` | MuJoCo | 實驗室單臂決賽配置（2026-11-25），`tools/finals.py chat` 使用 |

```yaml
name: minimal_pick_place            # 必須等於檔名
description: "..."                  # 含 # 時要加引號，否則 YAML 會當成註解
backends: [isaac, mujoco]           # 支援的引擎：isaac、mujoco
scene: configs/scenes/lab_current_minimal.yaml
robots:
  - {id: arm0, model: so101}        # 安裝位置來自 scene，目前只支援一支手臂
teleop: configs/teleop.yaml
color_dr: configs/color_randomization.yaml
cameras: []                         # 必須是空的；相機定義在場景檔的 sensor_cameras
acceptance:                         # configs/acceptance/ 中的情境
  - keyboard_pick_place               # 只用鍵盤：兩個引擎都能跑
  - {scenario: focus_mode, backends: [isaac]}                          # 只在列出的引擎跑
  - {scenario: color_dr, options: {color_dr: true, color_dr_seed: 7}}  # options：這個情境固定使用的選項
```

載入時會檢查以下項目，有問題時一次列出所有錯誤：
- 必要欄位（`name`、`description`、`backends`、`scene`、`robots`、`teleop`）都存在，沒有未知欄位（可以抓到拼字錯誤）。
- `name` 和檔名一致。
- backend 名稱有效。
- 引用的檔案都存在，驗收情境也都存在。
- `robots` 只有一支手臂；`cameras` 是空的。實驗室場景的相機寫在場景檔的 `sensor_cameras`，不經實驗設定檔。
- 情境選項必須是執行選項（`src/agentic_sim/experiments.py` 的 `RUN_OPTIONS`）之一，例如 `focus`、`color_dr`、`color_dr_seed`、`blocks`（積木數量 1–8）、`block_colors`、`random_blocks`、`live_perception`。
- 情境的 `backends` 必須是實驗 `backends` 的子集；沒寫就是實驗支援的所有引擎。選單、伺服器只列出該引擎能跑的情境。

新增實驗場景時，新增一個場景檔和一個實驗檔即可。

## 選單

```bash
export DISPLAY=:1          # 模擬器視窗所在的 X display，依機器而定
uv run tools/sim.py        # 互動：操作（模擬／錄示範／檢查上一筆示範）→ 模擬器 → 實驗 → 模式 → 選項
uv run tools/sim.py --list # 列出實驗、驗收情境與伺服器狀態
```

- 模式有兩種：
  - **手動操作**：可選專注模式（只有 Isaac）、顏色 DR 與 seed、積木數量。
  - **自動驗收**：選情境、選是否錄影（只錄模擬器視窗）。驗收執行中模擬器視窗要保持焦點。
- 「錄示範」與「檢查上一筆示範」見 [demo-capture.md](demo-capture.md#從共同入口錄製與讀回)。
- 選單會先印出實際執行的指令。
- 非互動用法給腳本與自動化程式使用，加 `--dry-run` 只印指令、不執行：

```bash
uv run tools/sim.py --backend isaac --experiment minimal_pick_place --mode teleop --focus
uv run tools/sim.py --backend isaac --experiment minimal_pick_place --mode acceptance --scenario robustness --no-video
uv run tools/sim.py --backend mujoco --experiment minimal_pick_place --mode acceptance --scenario robustness_keyboard
uv run tools/sim.py --server up --backend mujoco
```

- 情境若有固定選項（例如 `color_dr` 固定開啟 DR、seed 7），會覆蓋選單裡的選擇，並印出提示。

## 控制協定

模擬器與 client 之間的協定和引擎無關，Isaac、MuJoCo 與實機任務伺服器（`tools/real_task_server.py`，實作 `status`、`pause`、`resume` 與 `task_*` 指令，另有實機專用指令，見 [real-task.md](real-task.md)）共用。

- 傳輸：TCP，**只監聽 127.0.0.1**，不提供跨機連線。埠號在 `configs/sim_server.yaml`：Isaac 47801、MuJoCo 47802、實機 47803。
- 格式：一行一個 JSON。

```text
→ {"id": 7, "cmd": "load_experiment", "args": {"name": "minimal_pick_place"}}
← {"id": 7, "ok": true, "result": {...}}
← {"id": 7, "ok": false, "error": {"code": "bad_args", "message": "..."}}
```

| 指令 | 參數 | 說明 |
|---|---|---|
| `hello` | `client`、`protocol_version`（選填） | 每個連線的第一個請求，回傳協定版本與 backend |
| `status` | | 目前實驗、選項（含面板改過的場景設定）、session、狀態 |
| `list_experiments` | | 伺服器可載入的實驗 |
| `load_experiment` | `name`、`options`（選填，名稱同實驗設定檔的執行選項，例如 `focus`、`color_dr`、`color_dr_seed`、`blocks`、`block_colors`） | 載入或切換實驗。`block_colors` 是每顆積木的顏色名稱，會決定積木數量 |
| `reset`、`pause`、`resume` | | 與面板按鈕相同（`reset` 也會套用面板 SCENE 中尚未套用的設定） |
| `get_state` | | EE、目標、關節、夾爪傾角、積木（`block` 是積木 0，`blocks` 是全部）、目前的場景設定 |
| `run_acceptance` | `scenario` | 立即回應，進度從 `status` 查詢 |
| `shutdown` | | 停止伺服器 |
| `task_order` | `counts`（例如 `{"red": 1, "blue": 2}`）、`mode`（`total`／`add`／`set`，預設 `total`）、選填 `pick`、`request_id` | 下需求或改單；第一次下單時任務執行器接手手臂。`set` 只改列出的顏色。`pick`（`{"color", "ref"}`）指定依位置選的那一顆，此時必須是 `add` 且只加這一顆。套用後任一顏色超過 8 顆就回錯誤，帳本不變（第一次下單被拒時不接手手臂）。見 [task-executor.md](task-executor.md) |
| `task_answer` | `id`、`choice`，選填 `color`、`xy`、`request_id` | 回答執行器提出的問題 |
| `task_state` | | 帳本、手上物件、目前技能與階段、待回答的問題、來源盤與放置盤的顏色數量、停止延遲紀錄；還沒下單時回傳場景中的顏色 |
| `task_events` | 選填 `since`（事件序號） | 從 `since` 起的重要事件（改單、問題、多交、核對、完成、異常），回傳下一個序號 `next`；聊天層用來主動回報 |
| `task_stop` | | 停止任務，手臂交回鍵盤／滑鼠 |

`request_id`：同一個 id 的請求（傳輸失敗後重送）只執行一次，第二次回傳第一次的結果並加上 `"duplicate": true`。聊天層每一句話用一個新的 id，見 [chat-layer.md](chat-layer.md)。

錯誤碼：

| 錯誤碼 | 意思 |
|---|---|
| `bad_request` | 不是 JSON、不是物件，或單行超過 1 MB |
| `unknown_command` | 沒有這個指令 |
| `bad_args` | 參數缺少、多餘或型別錯誤 |
| `not_supported` | 指令有效，但這個 backend 沒有實作 |
| `failed` | 執行時發生例外；訊息裡有例外類型。伺服器會繼續服務 |

### 協定的實作方式

- `SimServer`（`src/agentic_sim/server/core.py`）不開執行緒，由模擬器的主迴圈每幀呼叫一次 `poll()`。Kit 的 API 必須在主執行緒呼叫，這樣做處理請求時就在兩幀之間、主執行緒上。
- backend 只要提供 `cmd_<指令>(**args)` 方法即可，沒有實作的指令會自動回 `not_supported`。任務指令（`task_*`）由 `src/agentic_sim/task/server_cmds.py` 提供，兩個模擬伺服器共用。
- client 斷線不影響伺服器，新的 client 連上後看到相同的狀態。
- `SimClient`（`src/agentic_sim/server/client.py`）是阻塞式的 client，選單、腳本與聊天層都用它。`probe(backend)` 回傳伺服器狀態，沒有伺服器時回傳 `None`。

### Isaac 伺服器的實作方式

- `scripts/isaac_sim_server.py`：Kit 只啟動一次，主迴圈每幀依序做三件事：`poll()` 處理請求、跑一幀 session、檢查驗收是否結束。
- `src/agentic_sim/isaac/session.py` 的 `TeleopSession` 包含場景、`SimulationContext` 與操作 UI，可以拆掉後在同一個程序裡重建。單次執行的 `scripts/isaac_ee_teleop.py` 也用它，所以兩條路徑的每幀邏輯完全相同。
- 拆除順序：
  1. 停用 Isaac Lab 在 GUI 模式下的 STOP 處理。不停用的話，`stop()` 會一直 render 等使用者按 Play，永遠不會返回。
  2. 停止模擬。
  3. 放掉所有 asset 物件。
  4. `clear_all_callbacks()`、`clear_instance()`。
  5. 開新 stage。
- 專注模式的版面跨 session 保留，新的面板會在幾幀後停靠到原位。
- 伺服器收到 SIGTERM（`docker compose down`）會結束主迴圈，並寫完未完成的輸出。

## 實測結果

### 常駐 Isaac 伺服器（2026-11-17）

| 項目 | 結果 |
|---|---|
| 冷啟動到可以操作（含載入實驗） | 約 30 秒 |
| 新的 terminal 載入實驗（含拆掉舊場景） | 2.2–2.6 秒（`tools/server_check.py`，10 次） |
| 只重建場景（不含拆除） | 約 0.85 秒；拆除約 1.6 秒 |
| 經伺服器跑一個驗收情境 | 省掉每次約 25 秒的 Kit 啟動 |
| 同一個 Kit 程序內重建場景 20 次（`tools/probe_scene_rebuild.py`） | 每次都通過物理檢查（關節目標誤差 0.0008 rad、積木靜置在盤底）；記憶體每次約 +65 MB |
| 執行中的伺服器（`tools/server_check.py`） | 10/10：連線、reset、pause／resume、錯誤後繼續服務、斷線重連後狀態相同 |
| 單次執行（`scripts/isaac_ee_teleop.py`）跑全部驗收 | 7 個情境通過；`viewport_drag` 4 次中 1 次 11/14、其餘 14/14（見下方限制 5） |
| 經由伺服器跑全部驗收 | 7 個情境全部通過，`viewport_drag` 3 次都是 14/14；沒有失焦警告 |

### 協定、實驗設定與選單

純 Python 測試在主機（uv）與 Isaac 容器內都通過，涵蓋：
- 實驗設定的檢查與錯誤列表。
- 啟動指令的組成。
- 協定的編碼、解碼與錯誤處理，包括 numpy 型別的回傳值。
- 實際在 localhost 上的 server／client 來回：handler 在主迴圈執行緒上執行、錯誤後繼續服務、client 斷線後狀態保留。
- 選單端的伺服器流程：載入、驗收進度、固定選項、警告、錄影開始與停止。

經由選單執行真實的 `robustness` 驗收，17/17 通過。

## 已知問題與限制

1. **每次重建場景，Isaac 記憶體約增加 65 MB**：
   - 增長發生在 Kit／PhysX／renderer 內部，清空 undo 歷史、先關掉舊 stage 都沒有改善。GPU 記憶體不會增長，物理行為也每次都正確。
   - 只有載入實驗與跑自動驗收會重建；手動操作中的 reset 不會。
   - `status` 會回報 `rss_growth_mb`，超過 4000 MB 時帶 `warning`，選單會顯示，這時用 `server.sh down` 再 `up` 重啟。門檻可用 `--rss_warn_mb` 調整。
2. **Isaac 工具列的 Stop 按鈕**：按下後，Isaac Lab 會一直 render 等待 Play，這段時間伺服器不回應請求，按 Play 後恢復。單次執行的程式也有同樣的行為。
3. **視窗焦點**：伺服器透過 `carb.windowing` 要求切換焦點。視窗管理員可能拒絕搶焦點，這時結果會帶失焦警告，請手動點一下模擬器視窗再重跑。
4. **只監聽本機**：其他電腦無法連線，跨機操作不在範圍內。
5. **`viewport_drag` 偶發失敗**：7 次執行（單次執行 4 次、伺服器 3 次）中失敗 1 次，發生在單次執行：轉到側視角後，第一次按下沒有落在目標環上，接著縮小視窗那一步的點擊選到了 `/World`。之後重跑都通過，沒有重現，原因不明。

## 檔案

| 路徑 | 內容 |
|---|---|
| `configs/experiments/` | 實驗設定檔 |
| `configs/sim_server.yaml` | 各 backend 伺服器的位址與埠號 |
| `src/agentic_sim/experiments.py` | 實驗設定的載入與檢查 |
| `src/agentic_sim/launch.py` | 由 backend、實驗、模式與選項組成啟動指令 |
| `src/agentic_sim/server/` | 控制協定、伺服器核心、client |
| `src/agentic_sim/server/runner.py` | 選單端的伺服器流程：手動操作、驗收進度、錄影 |
| `src/agentic_sim/task/server_cmds.py` | 任務指令（`task_*`），兩個模擬伺服器共用 |
| `tools/sim.py` | 選單 |
| `docker/isaac/compose.yaml`、`docker/isaac/server.sh` | 常駐 Isaac 伺服器的容器定義與管理腳本 |
| `scripts/isaac_sim_server.py` | Isaac 伺服器主程式 |
| `src/agentic_sim/isaac/session.py` | 可重建的操作 session（單次執行與伺服器共用） |
| `scripts/mujoco_sim_server.py`、`tools/mujoco_server.sh` | MuJoCo 伺服器主程式與管理腳本（其餘見 [mujoco-backend.md](mujoco-backend.md)） |
| `tools/server_check.py` | 檢查執行中的伺服器：指令、重新連線、連續重建的時間與記憶體 |
| `tools/probe_scene_rebuild.py` | 在同一個 Kit 程序內反覆重建場景的量測工具 |
| `pyproject.toml`、`uv.lock`、`.python-version` | 主機端 Python 環境 |
