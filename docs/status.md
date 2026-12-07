# 進度、實測與待驗項目

更新：2026-12-05。決賽：2026-12-09。

這份文件列出目前完成的功能、實測結果、決賽前還要驗的項目，以及沿用的外部資源。各項的用法與細節見連結的文件。

## 實機決賽系統

| 功能 | 現況 | 文件 |
|---|---|---|
| 整單流程 | 聊天網頁（打字或語音）→ 任務執行器 → 實機任務伺服器 → SO-101 右臂。D455 俯視相機選料、核對交付；腕部相機畫面顯示在聊天網頁 | [real-task.md](real-task.md) |
| 方塊夾取 | 程式夾取，放進米盤 P1–P4。安全夾取區外的方塊不去夾，改在缺料問題裡說明 | [real-task.md](real-task.md) |
| 玩偶夾取 | 程式夾取。D455 判斷坐姿、斜傾、側躺，三種姿態各用一組夾法，放到米盤 P0 | [plush.md](plush.md) |
| 指定物件 | 「最左邊那顆藍色」「離手臂最近的紅色」等位置指定，由程式依 D455 座標選出 | [chat-layer.md](chat-layer.md) |
| 缺料與改單 | 缺料時回問：改色、等補料或減量；訂單完成後被拿走的方塊會補送 | [task-executor.md](task-executor.md) |
| 聊天網頁 | 訂單看板、照比例的桌面俯視圖、腕部相機、展示模式、鍵盤點動。每次啟動把完整對話與送出的指令記到 `outputs/chat_log/` | [chat-layer.md](chat-layer.md) |
| 模型服務 | 實驗室：Ollama qwen3.5 9B Q4_K_M。比賽平台：Jetson Thor 本機 Qwen3.5-9B Q4 | [real-task.md](real-task.md) |

## 賽前開發工具

| 工具 | 做什麼 | 文件 |
|---|---|---|
| `grasp-refine` | 物件夾法開發：少量人工示範加上每次實機夾取的紀錄（成功率地圖）。先確認模擬的擺放姿勢和實機一樣，再在 MuJoCo 比較參數候選，人核准後上機實測、存下 D455 畫面，反覆迭代 | [grasp-refine.md](grasp-refine.md)、`.claude/skills/grasp-refine/SKILL.md` |
| `rig-setup` | 換場地、換手臂的校正：手臂自走約 14 個姿態拍 D455，從 15 個起點擬合相機位姿，框出兩個托盤，用 D455 預覽確認每種顏色和玩偶擺法都判對（燈光或桌面不同時換白平衡，必要時現場調程式），對準 4 顆方塊求定位補償，最後演練驗收。所有夾取技能共用這組座標、色表與補償 | `.claude/skills/rig-setup/SKILL.md` |

## 實測結果

| 項目 | 結果 | 條件 |
|---|---|---|
| 方塊演練（不經聊天） | 夾取 12/13，每顆約 28 秒 | 實驗室手臂，2026-12-01、12-02 各一輪 |
| 方塊，換到比賽手臂 | 20 次下爪夾起 19 次 | 比賽手臂、Jetson Thor、練習場地，2026-12-04，照 rig-setup 重新校正後 |
| 比賽手臂關節零點偏差 | 手肘約 +3.7°、腕俯仰約 +2.9° | 由 rig-setup 的相機擬合推得，定位補償涵蓋 |
| 玩偶，夾法 p5 獨立夾取 | 坐姿 2/3、斜傾 3/3、側躺 5/6 | 實驗室手臂，2026-12-04；側躺由夾爪讀數判定 |
| 玩偶，聊天任務 | 坐姿首次夾起 5/7，確認交付 4/7 | 實驗室手臂，2026-12-04 |
| 玩偶，比賽手臂 | 夾法 p4：坐姿 2/2、斜傾紀錄 3/4（2 次真的夾住，其餘受腕轉角度錯誤影響，已修正） | 2026-12-04；p5 尚未在比賽手臂上跑 |
| 聊天語意 | 決賽語句 186/186；隨機決賽組合 100/100 | Ollama qwen3.5 9B Q4_K_M |
| 模型回應時間 | 每句 2.2–3.1 秒 | Jetson Thor 本機 Qwen3.5-9B Q4 |
| 玩偶 ACT（模擬） | 坐姿 25 筆示範 50/50；斜傾 ACT 22/50、程式夾法 16/50；側躺 ACT 46/50、程式夾法 47/50 | MuJoCo 剛體玩偶，同一批 50 個場景，只看夾起；決賽不使用 ACT |

夾法版本 p1–p5 是玩偶夾取參數的版本，演進與各版實測見 [plush.md](plush.md)。

## 決賽前待驗

| 日期 | 項目 |
|---|---|
| 12/07（實驗室手臂） | 同一盤面先後說「最左」與「最近」；初審格式連續 10 組計時（每組 2–3 顆，120 秒內完成至少 8 組）；玩偶 p5 三種姿態的聊天任務與交付 |
| 12/08（比賽手臂） | 只用方塊做 rig-setup，玩偶 p5 參數不改，直接驗證坐姿、斜傾、側躺的夾取與交付 |

## 模擬環境

| 功能 | 現況 | 文件 |
|---|---|---|
| Isaac Sim 場景與鍵鼠末端操作 | 抓放、不可達、失焦、暫停、重設都有自動驗收；可傾斜抓取 | [isaac-ee-teleop.md](isaac-ee-teleop.md) |
| MuJoCo 後端 | 和 Isaac 共用場景與控制器、操作方式一致 | [mujoco-backend.md](mujoco-backend.md) |
| 跨引擎比較 | 同一條軌跡在兩個引擎的追蹤誤差與差異 | [cross-engine-comparison.md](cross-engine-comparison.md) |
| 模擬整單 | MuJoCo 決賽整單（中途缺料、改色或等補料），12 種組合驗收通過 | [finals-shortage.md](finals-shortage.md) |
| 實驗室場景與相機 | D455 俯視與腕部相機視角，位姿由實機深度推算 | [lab-scene-cameras.md](lab-scene-cameras.md) |
| 示範採集與讀回 | Isaac 遙操作錄雙相機、命令與狀態，離線讀回 | [demo-capture.md](demo-capture.md) |
| 玩偶模擬研究 | 三種姿態、隨機擺位、D455 深度模型，用來比較夾法參數 | [plush.md](plush.md) |

## 實機資料與 ACT（保留的選項）

實機遙操作錄製、LeRobot 轉檔、ACT 訓練、自動採集與人工接手都有工具，見 [real-teleop.md](real-teleop.md)、[real-training.md](real-training.md)、[real-dagger.md](real-dagger.md)。決賽改用程式夾取，這條路線保留到賽後再評估。

## 待確認

| 項目 | 說明 |
|---|---|
| 腕部相機鏡頭 | 鏡頭參數由實拍推算（fx 400、k1 −0.15），尚未用棋盤格校正 |
| D455 位姿 | 由手臂自走拍攝的深度擬合，未做標定板校正；以方塊對準的誤差驗收 |
| 托盤尺寸 | 外形已由 D455 核對（與商品標示差 1–3%）；盤緣高度、壁厚、內底只有約略值 |
| 關節增益與下垂 | 模擬端的增益不是實機值；實機下垂由定位補償吸收 |

## 參考來源

| 來源 | 用途 | 查閱快照（2026-11-16） |
|---|---|---|
| [NVIDIA Sim-to-Real SO-101 Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop)／[教學](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/index.html) | SO-101 資產、場景、LeRobot 接合 | `ce807d9` |
| [NVIDIA SimReady 資產流程](https://developer.nvidia.com/blog/5-steps-to-create-simready-assets-for-robotics-with-frontier-ai-models/) | 資產尺度、外觀、物理與動態測試 | — |
| [Seeed SO-100M wiki](https://wiki.seeedstudio.com/lerobot_so100m_new/)、[LeRobot ACT](https://huggingface.co/docs/lerobot/act) | 單臂採集與 ACT | — |
| [LeHome solution](https://github.com/IliaLarchenko/lehome_solution) | 實機遙操作與人工接手的參考實作；不沿用其雙臂模型 | `ca73828` |
| [EBiM benchmark](https://github.com/EBiM-Benchmark/benchmark) | 場景與任務組織 | — |
| [EBiM task2 submission](https://github.com/sevleete/ebim-task2-offline-submission) | 推論服務與執行端分離 | `c7d3cd7` |
| [Code as Policies](https://code-as-policies.github.io/) | 用程式表達機器人策略的方法 | — |
