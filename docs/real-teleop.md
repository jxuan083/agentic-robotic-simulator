# SO-101 實機遙操作、路線與示範錄製

本文件給要在實機 SO-101 上錄示範、教路線或檢查錄製資料的人。內容分兩類：

- **決賽流程也會用到的基礎**：停放位 ⇄ 通道位固定路線（`tools/real_route.py`）、`tools/lab_day.sh` 的場地與收工步驟、扭力讀回、托盤疊圖。決賽的夾取本身是程式夾取，流程見 [real-task.md](real-task.md)，換場地的校正見 `.claude/skills/rig-setup/`。
- **ACT 路線的採集工具（保留的選項，決賽不使用）**：leader 示範錄製、任務卡採集台、episode 格式與離線讀回、實機回放。錄到的資料怎麼轉成訓練集見 [real-training.md](real-training.md)，自動採集與人工接手見 [real-dagger.md](real-dagger.md)。

`tools/real_teleop.py` 接上 LeRobot 的 SO-101 校正與 Feetech 驅動。設定檔列出的具名配對決定會開哪些 leader 和 follower；單臂設定只列要操作的一組，雙臂命令按臂名寫入各自的序列埠。關節依肩、肘、腕到夾爪的固定順序排列：五個身體關節是校正後的度數，夾爪是 0–100 的開啟百分比。

## 環境與設備設定

- 需要具備 Feetech 驅動的 LeRobot 環境。單臂使用 conda 環境 `lerobot`（Python 3.10、LeRobot 0.4.4），同一環境也裝了 RealSense SDK；雙臂沿用 LeHome（既有雙臂實機工作區）的硬體 venv（Python 3.11、LeRobot 0.4.3）。額外依賴列於 `requirements-real.txt`。
- 設備設定放在本機 `outputs/single.local.yaml`，不進 repo；範本是 `configs/real_teleop.single.example.yaml` 與 `configs/real_teleop.dual.example.yaml`。序列埠優先用 `by-id` 路徑，同型號腕相機用 `by-path` 區分。
- 上電、扭力關閉時先做唯讀檢查：

```bash
conda activate lerobot
python tools/real_teleop.py check --config outputs/single.local.yaml
```

## 假硬體與離線讀回

只用 Python 3.10 以上的標準函式庫，就能產生樣本、驗證磁碟資料並產生瀏覽器檢視頁：

```bash
python3 -S tools/real_teleop.py fake --arms right --output outputs/fake-right
python3 -S tools/real_teleop.py read outputs/fake-right --frame 2 --html
python3 -S tools/real_teleop.py fake --arms left right --output outputs/fake-dual
```

- 開啟 episode 裡的 `replay.html`，拖曳控制幀可看兩路影像、配對時間差，以及每個關節的命令與實測曲線。時間軸用同一主機的單調時鐘配對最近的相機幀。資料內路徑都相對於 episode 目錄，搬到另一台電腦時帶上整個目錄即可。
- **讀回檢查**：逐路核對每台相機的影格編號與 RGB／深度檔名。重複引用、檔名錯配或影像損毀時 `read` 回傳失敗，報告指出相機與索引；檔名錯配會附上預期與實際檔名。
- **控制時序**：報告的 `control_timing` 列出設定的控制頻率、預期週期，以及最大間隔前後的控制幀與時間。間隔超過 1.5 個設定週期時列在 `warnings`，仍可產生檢視頁；時間重複或倒退則讀回失敗。
- **接管範例**：單臂範例在第 0、1 幀送出肩部轉向 2°、4° 的策略命令；第 2 幀切換為人工，清空剩下的 80°、85° 命令，拒絕舊控制權遲到的策略段，第一筆人工命令取 follower 實測的 2.5°，下一幀起以接管時的 leader 位置為基準追蹤位移。`fake_device_trace.json` 記錄實際送到假裝置的命令與開關紀錄。範例影像都是合成的，manifest 標記 `source: fake`。

## Episode 檔案格式

| 路徑 | 內容 |
| --- | --- |
| `manifest.json` | 資料來源（`real`、`fake`，或轉換來的 `converted`）、程式版本、臂名、關節名與單位、各裝置校正 ID 與版本、幀數 |
| `control.jsonl` | 每個控制幀的命令來源、命令時間、送出的具名命令、送出後讀回的具名狀態與讀回時間 |
| `<camera>/frames.jsonl` | 各相機自己的影格序號、收圖時間、影像路徑；有的話另存裝置時間與序號 |
| `<camera>/*.png` | 相機原生解析度的 RGB；RealSense 啟用深度時另存原生 16-bit 深度 |

- 接管列帶 `event.type=takeover`、`switch_ns`、清空的動作數與對齊姿態；人工修正可依 `task_is_policy=0` 切出。
- 資料來源是 manifest 的欄位，和每一列的命令來源分開記錄。
- RealSense 的 manifest 保留深度單位、內參與 depth-to-color 變換方向。
- 手臂校正以原始校正 JSON 的雜湊比對，episode 只存識別資訊。

## 停放位與通道位路線

`tools/real_route.py` 管理單臂的兩個固定姿態：

- **停放位**：follower 靠在固定支撐上、可以解扭力的收折姿勢。所有正常解扭力都先回到這裡。
- **通道位**（也是標準起姿）：手臂離開收折區、在工作區上方，腕相機沒被擋住，也不擋住 D455 看粉盤。

收折區是最容易碰撞的路段，所以停放位 ⇄ 通道位只走教過的固定路線，其他動作都從通道位出發、回到通道位。路線只錄一次：follower 直接跟隨 leader 的關節角（原版 LeRobot 的絕對映射），從停放位走到通道位後按 `c`；去程照錄下的命令播放，回程反向播放。

```bash
conda activate lerobot
python tools/real_route.py record --config outputs/single.local.yaml --route outputs/routes/right-park-channel.json \
  --layout <layout-id> --support "前臂靠在固定墊塊上" --allow-motion
python tools/real_route.py tune --route outputs/routes/right-park-channel.json --grip <開度%> [--straight-from N]
python tools/real_route.py run --config outputs/single.local.yaml --route outputs/routes/right-park-channel.json --allow-motion
python tools/real_route.py recover --config outputs/single.local.yaml --route outputs/routes/right-park-channel.json --allow-motion
python tools/real_route.py show --route outputs/routes/right-park-channel.json
```

建議順序：`record` 教路線 → `tune` 整理路線 → 需要時用 `--straight-from` 讓後段直線到通道位 → `run --no-leader`（`lab_day.sh route-test`）不帶 leader 驗證。

| 指令 | 作用 |
|---|---|
| `record` | 扭力關閉時讀停放位，顯示 leader 與 follower 各軸差距；各軸都在門檻內（身體 12°、夾爪 40%）才能按 Enter 開扭力。開扭力後 1.5 秒內限速由 20°/s 漸增到 90°/s。到通道位按 `c` 存檔，再按 `r` 反向回停放位，目視確認支撐後按 `y` 解扭力，路線檔記下反向驗證通過。`--replace` 把舊檔封存後重教 |
| `tune` | 去掉教示時的停頓與抖動，並固定通道位的夾爪開度：`--grip <%>`，或給 `--config` 從 leader 夾爪讀取（唯讀）。`--hold-roll` 全程維持停放位的 wrist_roll；`--straight-from N` 從第 N 個路徑點直線走到通道位 |
| `run` | 從停放位去程到通道位並保持。`t` 用 leader 操作一段，按 `c` 沿實走路徑退回通道位；`r` 反向回停放位並解扭力。`--no-leader` 只播放；`--rate` 調整相對錄製時間的播放速度 |
| `recover` | 上一輪中斷、follower 扭力仍開時使用：找出路線上最近的點（8° 以內），沿路線退回停放位再解扭力 |
| `record-drop --tray pink\|beige --out <drop.json>` | 回放到通道位，再用 leader 帶到該盤上方的放開位置（方塊離盤面數公分）按 `c`。`--release` 是放開時的夾爪開度（預設 60%，`lab_day.sh` 用 35%）。存檔後倒放回通道位、回停放位並解扭力 |
| `drop-test --drop <drop.json>` | 不用 leader：停放位 → 通道位 → 放開位（`g` 空爪，或 `b` 放一顆方塊進爪間後閉爪夾住）→ 張到放開開度 → 倒放回通道位 → 停放位解扭力。搬運時夾爪維持比夾住時讀回再緊 3% |
| `setup` | 把路線、放開路線與任務卡合成任務卡採集台用的 setup（見下文） |
| `grasp` | 停放位輪次示範錄製（見〈示範錄製〉） |
| `show` | 離線列出路線摘要 |

共同規則：

- **leader 交接**（預設）：每次要用 leader 接手（`record`、`record-drop`、`run` 的 `t`、暫停後繼續）時，程式先把 leader 的目標設成它目前的姿勢再開 leader 扭力，以 30°/s 把 leader 帶到 follower 的姿勢（手先離開 leader）。到位後倒數 3 秒，操作者握住 leader；倒數結束時 follower 保持不動，解 leader 扭力，再保持 0.8 秒，這段時間 leader 的下垂不算操作。之後 follower 跟隨 leader 從交接姿勢起算的位移。解扭力後 leader 偏離超過 12°（沒扶穩）時改用手動對齊。leader 移動或倒數中按 Esc，leader 原地保持，按 Enter 確認已扶住才解扭力。`--manual-align`（`MANUAL_ALIGN=1`）改回手動對齊。交接順序參考 LeHome 的 DAgger 錄製程式。
- **不停機的限制**：超出校正範圍只截斷命令，畫面顯示「到範圍邊界」。播放時 follower 落後超過 4° 會暫停播放時鐘等它跟上；同一處卡住約 1 秒判定受阻。
- **暫停**：Esc 或 Ctrl-C 一律原地保持扭力，選單提供 `g` 繼續、`b` 原路退回、`x` 緊急原地解扭力（須輸入 OFF）。
- **解扭力**：正常解扭力只發生在停放位 4° 以內、已停穩、操作者按 `y` 之後。
- `--relative`：leader 與 follower 的校正零點不一致、絕對映射無法對齊時，改跟隨位移。
- **紀錄**：每次執行在 `<route>-runs/<時間>-<指令>/` 存 `control.jsonl`（每幀命令、讀回與 leader）、`events.jsonl`、`status.json`。路線檔保存停放位取樣、通道位命令與讀回、簡化後的路徑點（0.35° 容差）、各段錄製時間與兩向驗證紀錄。校正雜湊改變時拒用舊路線。
- **假裝置演練**：`python tools/real_route.py record --fake --route outputs/fake-route.json --layout fake --support test`，之後用 `run --fake --no-leader` 跑同一檔。

## 每日入口 `tools/lab_day.sh`

`tools/lab_day.sh <步驟>` 把每一步的指令包好，不帶參數時列出全部步驟與說明。檔名都帶日期：

- `LAB_DATE`（預設今天，`YYMMDD`）決定 session 資料夾；`RIG_DATE`（預設同 `LAB_DATE`）決定沿用哪一天的路線與盤角。
- 路線 `outputs/routes/right-park-channel-<RIG_DATE>.json`，放開路線 `right-drop-beige|pink-<RIG_DATE>.json`，盤角 `outputs/<RIG_DATE>-trays/trays.json`。
- 場地校正值（`POSE`、`TRAYS`、`CORR`）用 `rig-save` 記在 `outputs/current-rig.sh`，每個終端機都從這裡讀；終端機 export 的值和它不同時，手臂動作前會提醒確認。
- `FAKE=1` 用假手臂演練路線步驟，`REPLACE=1` 重教既有路線，`MANUAL_ALIGN=1` 手動對齊 leader。

| 用途 | 步驟 |
|---|---|
| 開工檢查 | `env`（日期、版本、控制頻率、LeRobot 版本）、`check`（唯讀裝置與校正檢查）、`wristcam`（腕相機白平衡與幀率）、`joints`（唯讀關節讀數，可存標記樣本） |
| 托盤與相機 | `overlay`（D455 即時疊圖對齊托盤）、`reference`（移動托盤後存新的 D455 基準）、`trays`（從乾淨基準固定盤角）、`zone-image`（在基準圖上畫安全夾取區與米盤格位）、`guide`、`locate`、`d455-moved` |
| 路線 | `route`（需 `SUPPORT="…"`）、`route-tune`、`route-test`、`drop-beige`、`drop-pink`、`drop-test-beige`、`drop-test-pink`、`try` |
| ACT 示範錄製（選項） | `grasp`、`plush`、`auto`、`datacheck` |
| 任務卡採集台（選項） | `cards`、`cards-drop`、`setup`、`collect` |
| 決賽與場地校正 | `d455`、`reach`、`task-server`、`chat-web`、`grasp-map`、`screen-rec`、`d455-restore`、`d455-capture`、`d455-fit`、`corr-fit`、`rig-save`：用法見 [real-task.md](real-task.md) 與 `.claude/skills/rig-setup/` |
| 收工 | `torque`（逐軸讀回 follower 扭力，全部為 0 才通過）、`recover`、`status`、`pack`（把當輪 session、路線、盤角與相機資料打包成 ZIP，含 SHA256SUMS 與完整性檢查） |

### 動作規則

示範錄製、任務卡採集台與實機回放的對位、復位、重播共用 `real_motion.Motion`，規則和路線工具相同：

- 路線插值在 follower 落後超過 4° 時暫停等待，同一處卡住約 1 秒才判定受阻，並先原地保持再報錯。
- 遙操作命令只截斷到核准範圍，每幀變化量受限；不會因單筆超出 5° 就停止送令。
- 停穩判定容許 2.5° 的負載下垂；起始走廊 3°；讀回可超出核准範圍 3°（例如靠在支撐上的停放位）。

## 示範錄製（ACT 選項）

`tools/lab_day.sh grasp`（`real_route.py grasp`）錄停放位輪次的方塊示範，資料格式與 `review.json` 欄位見 [real-progress.md](real-progress.md#一筆示範的錄法)：

- 一輪是決賽組合（2 藍 1 紅 1 黃）擺在粉盤。每筆在停放位以 D455 重掃，從粉盤剩下的方塊**隨機抽一顆**當目標；follower 走固定路線到起姿後由 leader 交接，操作者夾起、抬穩後按 `c`，程式以 IK 把方塊放進米盤下一個格位 P1–P4（`--program-place`，預設）。`HAND_PLACE=1` 改為連放置一起示範。
- 不還原場景：一輪 4 筆，粉盤依序剩 4、3、2、1 顆，米盤格位逐步填滿。
- 失敗或取消（`f`）的一筆整個移到 `outputs/<日期>-park-rejected/`，原檔保留並在 `index.jsonl` 記原因；格位不前進，方塊放回粉盤後重錄。
- `PICK=manual` 改為每筆按顏色鍵選目標、人工還原。
- `tools/lab_day.sh plush`：柴犬玩偶示範，每筆一隻，目標取自 D455 深度，程式放到米盤 P0（`configs/real_plush.json`）；見 [plush.md](plush.md)。
- `tools/lab_day.sh auto`：程式夾取並錄製、失敗時由人以 leader 示範同一顆，見 [real-dagger.md](real-dagger.md)。
- `tools/lab_day.sh datacheck`：每收 5 輪執行一次（唯讀），用訓練端的同一套選段規則檢查最新 20 筆（`LAST` 可改）能否收錄，以及現場要修正的問題。

## 任務卡採集台（ACT 選項，較早的流程）

`tools/real_collection.py` 是較早的採集方式：每張任務卡指定一個目標位置，從標準起姿示範夾到抬穩。之後的 ACT 示範改用上面的停放位輪次錄製，這個採集台保留供需要涵蓋固定位置格點時使用。

```bash
python tools/real_collection.py --config outputs/single.local.yaml --setup outputs/<日期>-right.setup.json --teach 1
python tools/real_collection.py --config outputs/single.local.yaml --setup outputs/<日期>-right.setup.json \
  --session outputs/<日期>-right --allow-motion
python3 -S tools/real_collection.py --fake --demo --session outputs/fake-session   # 不接硬體
```

- **setup**：用 `real_route.py setup --route <park-channel.json> --drop <pink.json> --drop <beige.json> --cards <cards.json> --version <起姿版本> --workspace <工作區> --out <setup.json>`（`lab_day.sh setup`）從實走路線合成：停放位、途經點、通道位與放開路線取自路線檔，關節範圍取自校正，輸出前用採集端的同一套檢查驗證。也可參考 [設定範例](../configs/real_collection.setup.example.json)。`--teach N` 在扭力關閉時讀取 N 個中途點的實測值（只讀位置與扭力），教示時手扶或支撐手臂。
- **任務卡**：`configs/real_collection.cards.template.json` 是由托盤尺寸產生的候選擺位（20 mm 格、擺角 0°／30°／60°），每點為 `[x_mm, y_mm, yaw_deg]`，座標原點是托盤內緣離基座最近的右側角，+x 朝前、+y 朝左。現場用 `tools/real_cards.py`（`lab_day.sh cards`、`cards-drop`）刪掉夾不到的點，例如 `cards-drop pink_far:3,5` 或 `cards-drop --max-x pink=200`；每次刪完檢查是否仍能產生 120 張卡與 20 個保留擺位，舊檔另存。系統依固定 seed 留保留擺位，相鄰位置以 60 mm 格歸成同一個 `layout_group`，`dataset_groups.json` 依群組切訓練與驗證。盤面依卡片輪替三種：只有目標、一顆鄰近方塊（中心距 55–75 mm，一半同色）、一到三顆遠處方塊（≥ 90 mm）。
- **流程**：桌面終端開啟視窗，先跑「空桌動作驗證」，確認只動右臂、方向、限位、開合、停止與支撐。開始任務前把 follower 放在教示位置附近；程式承接實測姿態，沿通道限速到起姿，停穩才開始寫任務列。正常或可控取消先保持目前姿態，等操作者確認空爪與退場路徑；復位逆走實測路徑，到停放位確認支撐與停穩後逐軸卸扭力並讀回。狀態不明時停送，保存原因與最後的有效姿態，由現場依急停或支撐程序處理。
- **審查**：每筆完成後自動讀回。首筆先標接手、閉爪與抬穩，並按「實機重播」（顯示開場圖，等盤面還原、人手離開後才啟動 follower）；首筆合格後有效示範自動換卡，待確認的筆可循環抽查、修正標幀或重錄。關閉再開要沿用同一個 `--session`。有可辨識的原生深度時，可在讀回視窗點選方塊頂面與盤底，保存沿視線的深度。
- **保存**：`session.json`、`held_out.json`、`held_out.html`、`dataset_groups.json`；每筆 `episodes/` 保留原始影像、`control.jsonl`、`motion.jsonl`、`readback.json`、可選的 `review.json` 與深度比對；重播結果在 `replays/`，DAgger 回合在 `dagger/`。訓練用 `review.json` 的起訖幀。
- 實機 ACT 策略接進採集台尚未上機驗收；假裝置流程中，假策略在接管前排入多步，人工接手以當前 follower 實測為基準並插入切換標記。

## 指定 follower 的實機回放

`tools/replay_real_follower.py` 是獨立的硬體入口：先檢查 episode、臂名、校正、起姿版本與首幀實測，回放與採集共用對齊、停放與扭力流程。舊版 episode 可以做資料讀回，實機重播需要有相符起姿版本的 episode。

```bash
python tools/replay_real_follower.py outputs/<日期>-right/episodes/D001-01 \
  --config outputs/single.local.yaml --setup outputs/<日期>-right.setup.json --arm right --allow-motion
```

`tools/real_teleop.py record` 的單臂入口也使用 `--setup` 與同一套動作流程，適合任務卡以外的手動短錄；雙臂沿用原有入口。LeHome 的回放程式讀它自己的 12 軸 LeRobot 資料集；本 repo 的 `tools/read_episode.py` 讀 Isaac 模擬示範格式（見 [demo-capture.md](demo-capture.md)）。

## 盤位參考與腕部標定

- `tools/calibrate_real_cameras.py`：先用 `measure` 輸入標定紙實測尺寸，再用 `global` 存 D455 的三標記（ArUco 40／41／42）RGB-D 參考，或用 `wrist` 收 ChArUco 原圖。預覽需要含 OpenCV GUI 與 ArUco 的 Python 環境，結束時釋放相機。`global --episode <目錄>` 可從已錄的標準起姿影格讀盤位參考。
- `fit-wrist` 在同一批原圖比較 Brown 與 fisheye 模型，保存留出影格的全畫面與邊緣誤差。腕部手眼外參另需固定板與同期關節。D455 有實測的 `base_from_marker40_m` 時，`check-global --links <JSON> --holdout <點位 JSON>` 分別報告獨立近／遠點的 XY 與 Z 誤差。變換以 `destination_from_source` 命名，平移單位 m。
- **托盤疊圖**：`tools/tray_overlay.py <基準圖> --serial <D455 序號>` 即時疊圖（`lab_day.sh overlay`，基準圖預設是最近一次 `reference` 存的圖），用滑桿調基準比例，把盤緣移到和基準重合；`s` 存疊圖與當前原圖，`q` 離開。離線比較用 `--image <新圖> --output <疊圖.png>`，兩張圖須是相同原生解析度、未裁切未鏡像的全局 RGB。
