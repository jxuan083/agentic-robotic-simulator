# 遙操作、資料與訓練：規劃與現況

本文件說明本專案對遙操作輸入、示範資料欄位、資料檢查與政策訓練的規劃，以及各項目前做到哪裡。給要接手採集或訓練的人先看整體範圍。決賽的方塊與柴犬玩偶都用**程式夾取**；ACT 等學習政策是保留的選項，決賽不使用。實際的工具用法分別在：

- 模擬示範錄製與讀回：[demo-capture.md](demo-capture.md)
- 實機遙操作與示範錄製：[real-teleop.md](real-teleop.md)、[real-progress.md](real-progress.md)
- 實機資料轉 LeRobot 與 ACT 訓練：[real-training.md](real-training.md)
- 自動收資料與人工接手：[real-dagger.md](real-dagger.md)

## 遙操作

`InputProfile` 與[共用命令契約](interfaces.md#命令契約)是介面規劃。各輸入目前的狀態：

| 輸入 | 內容 | 狀態 |
|---|---|---|
| Keyboard／mouse（EE） | 鍵盤控制 XYZ 增量；滑鼠控制指定平面位置與高度；另有夾爪操作。經受限 IK 轉為關節目標 | Isaac 與 MuJoCo 都已實作，見[操作工作區](operator-workspace.md) |
| SO-101 leader | 實機：leader 直接帶 follower 錄示範，見 [real-teleop.md](real-teleop.md)。模擬：leader 與模擬同機，經[本機輸入 adapter](interfaces.md#leader-輸入-adapter) 接入 | 實機已可用；leader 操作模擬的 adapter 尚未接入 |
| Controller | 接到相同輸入介面 | 型號與映射未定 |

EE 操作原則：

- 先固定可行的抓取方向，不要求 SO-101 達成任意六自由度姿態。
- 明訂操作座標系（相對桌面或基座），寫入 `InputProfile`。
- 不可達目標不執行；放開按鍵、視窗失焦或逾時停止增量。
- 關節鍵盤模式只用於除錯，不取代 EE 操作。

## Episode 資料

模擬端的 Isaac 錄製器與實機錄製都保存原始 episode，兩者格式相近（模擬見 [demo-capture.md](demo-capture.md)，實機見 [real-teleop.md](real-teleop.md#episode-檔案格式)）。轉成 LeRobot 資料集是訓練前的另一步。整理資料時保留下列欄位：

| 欄位 | 說明 |
|---|---|
| 影像 | 各相機串流，名稱與 policy manifest 一致 |
| 狀態／動作 | 實際關節狀態與命令動作，單位依 `RobotProfile` |
| 時間 | 每幀時間戳 |
| 控制來源 | 人工（leader／keyboard／mouse）、程式或政策；`task_is_policy` 標記人工與非人工幀 |
| 環境來源 | `real` 或 `sim`；兩者使用不同命名空間 |
| 版本 | 任務、場地、校正、政策版本 |
| 結果 | 成功／失敗、失敗與修正原因 |

隨機動作接線測試產生的資料不算示範，不進訓練來源。

## 檢查與分割

訓練前逐一檢查：

- 完整性：episode 數大於 0、影像檔存在、幀數與時間戳連續。
- 對齊：影像與狀態時間對齊，動作單位與 `RobotProfile` 一致。
- 標記：控制來源分布合理、成功／失敗標記完整。

分割以**完整 episode** 與**未見配置**（例如沒出現在訓練中的積木位置或場地配置）為單位，不在 episode 內切分。檢查結果與分割寫成資料 manifest（訓練／驗證清單與統計）。實機資料的檢查由轉換工具與訓練資料版本工具完成，見 [real-training.md](real-training.md)。

## 訓練（保留的選項）

| 項目 | 內容 |
|---|---|
| 政策 | ACT（LeRobot）。決賽不使用，工具與資料保留 |
| 技能範圍 | 局部操作：從起姿接近、對準、下降、夾取、抬穩；搬運與放置由程式負責 |
| 輸入 | 關節狀態、global 與腕部影像；目標以 D455 座標條件（`observation.environment_state`）與 global 影像標記指定 |
| 前處理 | 加入目標裁圖、遮罩或標記時，訓練與推論使用同一個函式 |
| 資料 | 停放位輪次示範，只收粉盤 → 米盤；目標隨機，涵蓋 4→1 顆與同色干擾。第一版實機資料集 77 筆（人工 38、程式失敗後人工 7、程式夾取 32），見 [real-training.md](real-training.md#訓練資料版本) |
| 產出 | checkpoint、policy manifest（資料 manifest、相機前處理、正規化、訓練參數） |

標準 ACT 不理解顏色指令：要夾哪一顆由感知與任務執行器決定，再以座標條件和影像標記交給 ACT。

### 其他政策 adapter

| 政策 | 定位 |
|---|---|
| Diffusion Policy | 預留 adapter；LeHome（既有雙臂實機工作區）有訓練設定 |
| π0.5 | 替代方案，可評估 fine-tune；完整抓取政策與局部 ACT 技能範圍不同，替換時需調整執行流程 |
| Control Flow | 預留擴充，不是 ACT 的必要條件；接入時再取得對應程式與權重 |
| RL | 進階項目 |

LeHome 的資料與 checkpoint 來自雙臂衣物任務，不直接作為單臂積木政策或其訓練資料。
