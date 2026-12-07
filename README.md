# Agentic Robotic Simulator

2026 台灣機器人挑戰賽（TRC）決賽作品「Agentic 互動分揀助手」：一支 SO-101 單臂，聽懂中文訂單，從粉盤挑出指定的方塊或玩偶，放進米盤，缺料時回問操作者。

這個 repo 包含：
- **實機決賽系統**：聊天網頁、任務執行器、實機任務伺服器、D455 偵測與程式夾取。
- **兩個賽前開發工具**：
  - `grasp-refine`：開發物件的夾法；
  - `rig-setup`：換場地、換手臂時重新校正。
- **模擬環境**：Isaac Sim 與 MuJoCo，用來驗證流程、比較夾法參數。

## 系統概觀

```mermaid
flowchart LR
    subgraph 賽前開發
        GR[grasp-refine<br/>示範與失敗紀錄 → 確認模擬姿勢和實機一樣<br/>MuJoCo 比較 → 人核准 → 實機驗證]
        RS[rig-setup<br/>手臂自走拍攝 → 擬合相機位姿<br/>辨識檢查 → 方塊對準 → 定位補償]
    end
    subgraph 現場執行
        C[聊天網頁<br/>打字或語音] --> L[語言模型<br/>解析訂單]
        L --> E[任務執行器<br/>需求帳本、缺料回問]
        E --> A[實機任務伺服器<br/>D455 選料、程式夾取、核對交付]
    end
    GR --> K[技能庫：方塊、玩偶]
    RS --> K
    K --> A
    A -. 夾取紀錄 .-> GR
```

- **夾取用程式，不用端到端模型**：方塊和玩偶的夾法都寫成程式（Code as Policy）。程式直接用 D455 座標，可以指定「最左那顆藍色」或放進第幾格；換手臂時只要重新校正，夾法照樣沿用。
- **物件和場地分開處理**：
  - `grasp-refine` 只管「這個物件怎麼夾」；
  - `rig-setup` 只管「這支手臂、這張桌子的座標」，用方塊求出的補償由所有夾取技能共用。
- **ACT 保留為選項**：實機資料轉檔、ACT 訓練與模擬評估都有工具，決賽不使用。

## 快速開始

| 要做的事 | 入口 | 說明 |
|---|---|---|
| 實機決賽流程 | `tools/lab_day.sh task-server`、`tools/lab_day.sh chat-web` | [docs/real-task.md](docs/real-task.md) |
| 換場地、換手臂 | `.claude/skills/rig-setup/SKILL.md` | 手臂自走拍攝、相機位姿、托盤框、辨識檢查、方塊補償、演練驗收 |
| 開發或調整夾法 | `tools/lab_day.sh grasp-map`、`.claude/skills/grasp-refine/SKILL.md` | [docs/grasp-refine.md](docs/grasp-refine.md) |
| 模擬選單 | `uv run tools/sim.py` | Isaac Sim 或 MuJoCo 鍵鼠操作、錄示範、讀回；見 [docs/sim-server.md](docs/sim-server.md) |
| 模擬加聊天的整單流程 | `uv run tools/lab.py` | [docs/lab-entry.md](docs/lab-entry.md) |

## 目前狀態（2026-12-05）

| 項目 | 實測 |
|---|---|
| 實驗室手臂決賽演練（不經聊天） | 夾取 12/13（兩天各一輪），每顆約 28 秒 |
| 比賽手臂（Jetson Thor，練習場地，12/04） | 照 rig-setup 重新校正後，方塊 20 次下爪夾起 19 次 |
| 玩偶程式夾取（實驗室手臂，夾法版本 p5） | 獨立夾取：坐姿 2/3、斜傾 3/3、側躺 5/6；聊天任務坐姿確認交付 4/7 |
| 聊天語意（qwen3.5 9B Q4_K_M） | 決賽語句 186/186，隨機決賽組合 100/100；Thor 本機每句回應 2.2–3.1 秒 |

各項的細節、待驗項目與限制見 [docs/status.md](docs/status.md)。

## 執行環境

| 角色 | 用途 |
|---|---|
| 實機執行端 | 連接 SO-101、D455 與腕部相機，執行聊天網頁、任務伺服器與校正工具（比賽時是 Jetson Thor） |
| 模擬端 | Isaac Sim 或 MuJoCo 場景、鍵鼠遙操作、夾法參數的模擬比較 |
| 訓練端 | ACT 訓練與模擬評估（保留的選項） |

各角色使用各自的 Python 環境。機器專屬設定、原始校正檔與大型資料不進 repo；repo 只放程式、範本與資料格式，見 [docs/architecture.md](docs/architecture.md#設定與資料的存放)。

## 文件

**實機決賽**

| 文件 | 內容 |
|---|---|
| [docs/real-task.md](docs/real-task.md) | 實機整單：任務伺服器、模型服務、托盤與格位、操作方式（實機先讀這份） |
| [docs/grasp-refine.md](docs/grasp-refine.md) | 夾法開發：成功率地圖、示範、模擬比較與上機實測 |
| [docs/plush.md](docs/plush.md) | 柴犬玩偶：規格、偵測、三種姿態的夾法、模擬研究 |
| [docs/chat-layer.md](docs/chat-layer.md) | 中文聊天層：模型服務、意圖規則、聊天網頁、語意測試 |
| [docs/task-executor.md](docs/task-executor.md) | 需求帳本與任務執行器：改單、缺料、交付核對 |
| [docs/agent.md](docs/agent.md) | Agent 與執行器的分工 |
| [docs/station-bringup.md](docs/station-bringup.md) | 比賽手臂與 Jetson Thor 上機檢查 |

**系統設計**

| 文件 | 內容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 系統分層、後端、控制權、環境劃分 |
| [docs/interfaces.md](docs/interfaces.md) | 設定規格、命令格式、技能結果 |
| [docs/scenes-and-tasks.md](docs/scenes-and-tasks.md) | 場景、場地配置與任務定義 |
| [docs/perception.md](docs/perception.md) | 模擬端積木分割、顏色估計與追蹤 |

**模擬**

| 文件 | 內容 |
|---|---|
| [docs/sim-server.md](docs/sim-server.md) | 實驗設定檔、選單、模擬伺服器協定 |
| [docs/isaac-ee-teleop.md](docs/isaac-ee-teleop.md) | Isaac Sim 場景與鍵鼠末端操作 |
| [docs/mujoco-backend.md](docs/mujoco-backend.md) | MuJoCo 安裝、模型與入口 |
| [docs/cross-engine-comparison.md](docs/cross-engine-comparison.md) | Isaac 與 MuJoCo 的同軌跡比較 |
| [docs/lab-entry.md](docs/lab-entry.md) | 模擬實驗室一鍵入口與聊天視窗 |
| [docs/finals-shortage.md](docs/finals-shortage.md) | MuJoCo 決賽整單：中途缺料、改色或等補料 |
| [docs/lab-scene-cameras.md](docs/lab-scene-cameras.md) | 實驗室場景與 D455、腕部相機視角 |
| [docs/wrist-alignment.md](docs/wrist-alignment.md) | 抓前定位（模擬） |
| [docs/finals-alignment-benchmark.md](docs/finals-alignment-benchmark.md) | 決賽配置的 MuJoCo 首次提起比較 |
| [docs/random-blocks.md](docs/random-blocks.md) | 隨機積木的數量、顏色與初始位置 |
| [docs/operator-workspace.md](docs/operator-workspace.md) | 全螢幕操作工作區與畫面錄影 |
| [docs/remote-desktop.md](docs/remote-desktop.md) | 瀏覽器遠端桌面 |

**實機資料與 ACT（保留的選項）**

| 文件 | 內容 |
|---|---|
| [docs/real-teleop.md](docs/real-teleop.md) | 實機遙操作、錄製與離線讀回 |
| [docs/real-progress.md](docs/real-progress.md) | 實機採集決定：停放位與起姿路線、示範錄法 |
| [docs/real-training.md](docs/real-training.md) | 實機資料轉 LeRobot 與 ACT 訓練 |
| [docs/real-dagger.md](docs/real-dagger.md) | 自動採集與人工接手 |
| [docs/teleop-data-training.md](docs/teleop-data-training.md) | 遙操作資料、檢查與分割 |
| [docs/inference-dagger-evaluation.md](docs/inference-dagger-evaluation.md) | 自主推論、接手與再訓練評估 |
| [docs/demo-capture.md](docs/demo-capture.md) | 模擬示範採集與讀回 |

**進度**

| 文件 | 內容 |
|---|---|
| [docs/status.md](docs/status.md) | 完成項目、實測、待驗項目與參考來源 |

開發規則見 [AGENTS.md](AGENTS.md)。
