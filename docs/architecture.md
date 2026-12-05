# 系統架構

這份文件說明系統分哪幾層、各層負責什麼、有哪些後端，以及程式、設定與資料放在哪裡。給第一次看這個 repo、想知道各部分怎麼接起來的讀者。各項目前的完成度與實測見[status.md](status.md)。

## 分層

```mermaid
flowchart TD
    IN[Leader／Keyboard／Mouse／Controller] --> OWN[控制權與輸入映射]
    UI[聊天網頁／CLI] --> AG[Agent]
    AG --> EX[任務執行器與需求帳本]
    EX --> SK[技能／Policy adapter]
    SK --> OWN
    OWN --> BK[Backend：isaac／mujoco／real]
    BK --> OB[影像與關節觀察]
    OB --> PE[感知與結果核對]
    PE --> EX
    EX --> AG
    OB --> DATA[Episode recorder／資料檢查]
    OWN --> DATA
    DATA --> TRAIN[ACT 訓練／DAgger 再訓練]
    TRAIN --> CK[Checkpoint 與 Policy manifest]
    CK --> SK
```

| 層 | 責任 | 不負責 |
|---|---|---|
| Agent | 理解需求、選技能、依結果調整剩餘任務、決定重看／詢問／暫停 | 逐週期控制馬達；自行判定物品已送達 |
| 任務執行器 | 技能順序、控制權、取消、重試、結果回報；維護需求帳本 | 解讀自然語言 |
| 技能／Policy adapter | 幾何技能（接近、搬運、放置）、程式夾取與學習政策（ACT 等）；封裝影像、狀態、正規化與動作段 | 決定任務順序 |
| 控制權與輸入映射 | 決定當下由人或政策控制；把各種輸入轉成統一命令 | 任務邏輯 |
| Backend | 把命令送到 Isaac Sim／MuJoCo／實機，回傳觀察 | 決策 |
| 感知與結果核對 | RGB 辨色；深度與外參做位置轉換；核對動作結果，信心不足回報不確定 | 修改任務 |
| 資料與訓練 | 記錄 episode、檢查、分割、訓練、產生 policy manifest | 線上控制 |

**決賽的實機流程**：聊天網頁（打字或語音）→ 任務執行器 → 實機任務伺服器 → SO-101 右臂。D455 俯視相機選料與核對交付；方塊和玩偶都用程式夾取（依觀測算出夾取點與動作），腕部相機記錄夾取。ACT 政策保留為選項，決賽不使用。見[real-task.md](real-task.md)。

**模擬的研究路線**：抓取分為抓前定位與近端抓取。抓前定位用兩次腕部觀測修正懸停位置（B 方案），ACT 預計在手臂停穩後接手近端抓取。實驗入口、資料切段與部署位置見[腕部定位與 ACT 接手](wrist-alignment.md)。

幾何控制與政策控制使用同一個底層命令契約（見[interfaces.md](interfaces.md#命令契約)）。換後端時，上層不需改動。換政策時，只有在新政策的技能範圍與接手條件和原政策一致時，上層才不需改動。如果範圍或條件不同（例如以完整抓取政策取代局部 ACT），任務執行器的技能序列也要調整。

## 後端

| 後端 | 用途 | Reset | 交付核對 |
|---|---|---|---|
| `isaac` | Isaac Sim 場景、遙操作採集與抓前定位評估 | 程式重置場景與隨機種子 | 模擬真值；決賽整單情境可用相機 |
| `mujoco` | MuJoCo 場景（同一份場景設定），在不能跑 Isaac 的電腦上做物理與流程驗證（[mujoco-backend.md](mujoco-backend.md)） | 程式重置場景與隨機種子 | 同上 |
| `real` | SO-101 實機，經實機任務伺服器（`tools/real_task_server.py`），講和模擬伺服器相同的 `task_*` 協定 | 現場復位，不假裝提供與模擬相同的重置 | D455 觀測 |

不接硬體時，實機任務伺服器可用模擬桌面（`FakeArm`）跑完整的聊天與執行器流程。無物理的獨立 `mock` 後端沒有實作。

## 模組

`src/agentic_sim/` 內：

| 模組 | 負責 |
|---|---|
| `isaac/`、`mujoco_backend/`、`teleop/` | 模擬與操作 |
| `capture/` | 示範錄製 |
| `perception/` | 影像感知 |
| `chat/` | 聊天層 |
| `server/` | 模擬服務 |
| `task/` | 任務執行器、需求帳本、技能 |
| `real_task/` | 實機任務執行（執行器的實機版、技能、方塊追蹤、模擬桌面、鍵盤操作） |
| `real_*.py` | 實機硬體、運動學、D455、程式夾取與放置、玩偶、路線、資料採集 |

抓前定位基準與其他工具從 `tools/` 單獨啟動。

## 依賴環境

同一 repo 管理共用程式、設定範本與文件，但三種角色可使用不同 Python 環境，避免 Isaac Sim、訓練框架與實機驅動互相牽制版本：

| 環境 | 主要依賴 | 備註 |
|---|---|---|
| 模擬端 | Isaac Sim／Isaac Lab 或 MuJoCo，各自的 SO-101 資產 | 依所選引擎使用對應環境 |
| 訓練端 | LeRobot、PyTorch | 與資料格式版本一致 |
| 實機執行端 | LeRobot（Feetech 驅動）、相機驅動 | 沿用既有可運作環境，不為整合而升級 |

共用型別與設定應能在三個環境中載入；只有 backend 與特定 adapter 依賴各自環境。具體版本見[status.md](status.md)；比賽平台（Jetson Thor）的環境檢查見[station-bringup.md](station-bringup.md)。

## 設定與資料的存放

| 類型 | 位置 |
|---|---|
| 共用程式、設定範本、schema、文件 | 本 repo |
| 機器專屬設定（序列埠、相機裝置、校正 ID） | 各執行端本機，自範本複製，不進版控 |
| 原始馬達校正、相機內外參原始檔 | 對應設備端或量測來源；repo 只記錄格式與版本引用 |
| Episodes、checkpoint 等大型資料 | 資料儲存位置；repo 只放 manifest 格式與版本規則 |

設定以版本或 ID 引用校正與資料，讓 episode 與 checkpoint 能追溯到當時的場地、校正與政策版本。
