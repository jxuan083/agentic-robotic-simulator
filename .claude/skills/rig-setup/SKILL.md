---
name: rig-setup
description: Set up or restore the real SO-101 rig after the D455, the trays, the table or the arm changed (practice room, finals venue, a bumped tripod, another SO-101) — arm and device check, camera levelling, camera pose fit from the arm, a new tray reference and corners, a recognition check of the blocks' colours and the plush's resting states under this site's light and table (white balance, a site colour palette, on-site threshold changes), the sag correction CORR from a few aim checks, and a short finals drill that proves the grasps. Use when the user moves the camera or trays, arrives at a new site, swaps the arm, sees program grasps miss in one direction, or mentions d455-restore, d455-capture, d455-fit, overlay, trays, d455-check, D455_PALETTE, corr-fit, CORR, D455_WB, 辨識檢查, 顏色認錯, 相機調整, 擺放, 抓取補償, 練習場地, 場地還原, 換手臂.
---

# 實機場地設定（手臂、相機、托盤、夾取補償）

每一步做完、檢查通過，才做下一步。Agent 讀輸出、判斷能不能進下一步；操作者動手和開扭力。指令都在 repo 根目錄執行，全部用 `tools/lab_day.sh`。

目標：換了桌面、換了 SO-101 手臂、相機重裝，都用同一套流程，只靠手臂自己拍的深度和幾次對準就調好。所有夾取技能（方塊、玩偶）共用這組相機位姿、托盤框和補償 `CORR`。實測：比賽手臂在練習場地演練夾取 16/16（2026-12-01）；重新校正後方塊 20 次下爪 19 次夾起（2026-12-04）。

## 規則

- **安全**：照 `AGENTS.md` 的實機規則。
  - 開扭力前跟操作者確認：手臂在停放位、扭力關、工作區淨空。
  - 有人手要伸進托盤時，手臂一定要在停放位。
  - 收工用 `torque` 逐軸確認扭力全關。
- **不要回頭對舊的參考影像擺盤子**：相機只要動過，就不要用 `overlay` 對舊參考影像擺盤子。在新畫面裡對齊舊影像，盤子實際會偏掉。實例（2026-11-30）：相機移了 6.8°、5.6 cm，對齊後盤子會偏約 5 cm。這時盤子擺在實體位置，重拍參考影像、重框盤子。
- **日期**：每一步的輸出照日期分開。
  - 新的一套用新的 `RIG_DATE`，輸出寫到新日期的資料夾，舊的保留。
  - 路線（`route`）跟手臂和停放支撐，相機或托盤動了不用重教；換手臂或停放位就要重教。路線用 `RIG_DATE` 指定日期，新的托盤框用 `export TRAYS=...` 指定，之後每一步都會讀。
- **環境變數**：開新終端先 `unset LAB_DATE`，避免輸出被寫到別的日期。`POSE`、`CORR`、`TRAYS`、`D455_WB` 要 export，後面每一步都會讀。`POSE`、`TRAYS`、`CORR`（和 `RIG_DATE`）定好後跑 `rig-save` 記進 `outputs/current-rig.sh`：沒 export 的終端會自動讀它；已 export 的值和它不同時，`reach`、`task-server`、`grasp-map` 動手臂前會停下來問（實例：另一個終端還留著舊的 `POSE`，每次夾取都偏 2 cm）。
- **相機有沒有動**：看畫面，不要看深度。D455 的深度會隨時間、溫度漂移約 ±3%（實測 2026-12-01：相機完全沒動，桌面卻讀出 −17 mm、+21 mm；ArUco 標記像素差 0 px）。程式每張影像都用桌面把深度校正回來（`real_d455.table_scale`），所以漂移不影響辨識和夾取。要判斷相機有沒有被碰到，用 `d455-moved`：比對桌上 ArUco 標記在畫面上的像素位置和這一套的 `REFERENCE`，中位數差超過 2 px 才算移動，這時回第 1 步（2026-12-01 整天最多差 1.6 px）。第 3 步存好參考影像後，每輪演練前、有人碰到桌子或支架、換線或重開電腦後、突然連續夾空時都跑一次（約 2 秒，手臂不用動）；結束碼 0 沒動、1 動了、2 看到的標記少於 2 張。只有一張標記偏掉，是那張標記被碰到，不是相機。`d455-restore` 的高度差會被深度漂移影響，只用來調傾角；調高度前先讓 D455 串流 1–2 分鐘暖機。

## 步驟

| # | 誰 | 指令 | 通過條件 |
|---|---|---|---|
| 0 | Agent 讀，操作者確認 | 換手臂或換電腦時：`check`、`joints`（停放位讀一次） | 設定檔的 follower id 就是這隻手臂的校正檔（`lab_day.sh` 會把它傳給決賽工具）；校正檔在 lerobot 版本讀的資料夾（0.4.4 是 `robots/so_follower/`）；停放位 wrist_roll 接近 0°（比賽手臂第一次讀到 −91°）；路線的 `SUPPORT` 寫的是真正的支撐 |
| 1 | 操作者 | `d455-restore`（盤子先拿開，手臂在停放位） | 高度差 3 mm 內，兩個傾角 ±0.5° 內。**只調高度和傾角**：手臂相對桌面的位置換了場地就不同，水平位置和轉向交給第 2 步（實例：還原後還差 5°、4 cm，由第 2 步找到） |
| 2 | 操作者確認空桌、開扭力，手臂自己拍，Agent 看結果 | 先教好路線（`route`）。桌面淨空（方塊拿開）。`d455-capture --auto --dry-run` 看預覽 `plan-*/plan.png`，點都落在兩個盤子區域；再 `d455-capture --auto`：停放位拍一張，手臂沿路線到起姿，自己走約 14 個點，每個停住才拍，最後回停放位解扭力（約 1 分鐘）。然後 `d455-fit`（試 15 個起點，約 7 分鐘） | 姿勢大多拍到（少於 8 個不會拍）；殘差中位數 ≤ 9 mm（比賽手臂實測 8.2–8.6 mm）；看輸出的「camera moved」：相機重裝或換場地，移了幾度、幾公分是正常的。輸出的位姿用 `export POSE=...`，再 `rig-save`。**殘差小不代表位姿對**，第 5 步的對準點才是驗收 |
| 3 | 操作者擺盤子（空盤、手離開） | ArUco 標記 40/41/42 先貼死在桌上（盤外、手臂碰不到、畫面看得到，整場不動）。`locate`，拿它的 `rgb.png` 當這一套的參考影像：`echo <locate 資料夾>/rgb.png > outputs/current-reference.txt`（`overlay`、`d455-moved` 都讀它；沒寫的話 `d455-moved` 會跟舊場地比，一定顯示 moved），馬上跑一次 `d455-moved`。再 `export TRAYS=outputs/<新日期>-trays/trays.json` 後跑 `trays`（框在盤緣外側，有 `POSE` 時印出尺寸）和 `zone-image` | `d455-moved` 顯示 still、看到 3 張標記；`<新日期>-trays/annotated.png` 兩個框貼著盤緣外側，印出的尺寸接近登記尺寸（實測：實驗室粉盤差 ≤ 6 mm，米盤差 10–19 mm，照樣夾得到）；`overlay-zone.png` 米盤 P1–P4 都在橘色弧線內（不在就把米盤往手臂挪，重拍） |
| 4 | 操作者擺方塊和玩偶，Agent 判讀、必要時現場改程式 | **辨識檢查**（見下一節）：`RIG_DATE=<新日期> d455` 預覽逐顆對照 | 方塊數對、每顆顏色對、玩偶三種擺法都判對；尺量一顆，差 ≤ 5 mm |
| 5 | 操作者用鍵盤對準，Agent 擬合 | 先 `d455-moved` 確認相機沒被碰到。`RIG_DATE=<路線日期> reach`（`TRAYS` 已 export）：選方塊 → `g` → 用 `w/s a/d` 微調到夾爪正對方塊中心 → `l` 再用 `r/f` 校高度 → `k`。**先 4 顆**：兩個盤子各一近一遠。`q` 回停放位。然後 `corr-fit` | 「left with the new CORR」多數 ≤ 8 mm。改成 `export CORR=...`，再 `rig-save`。沒過、或兩個盤子結果差很多，再補 2–4 顆。記下總共用了幾顆 |
| 6 | 操作者開 task-server，Agent 跑演練 | 先 `d455-moved` 確認相機沒被碰到。`RIG_DATE=<路線日期> LABEL=<版本> task-server`，再 `uv run tools/finals_drill.py --rounds 3` | 夾取 ≥ 9 成；夾空沒有集中在同一方向。集中的話回第 5 步，在那一區多對幾顆 |

## 辨識檢查（第 4 步）

換場地時燈光和桌面顏色不同，D455 的辨識可能和原場地不一樣。對準之前先確認，不對就現場改。

1. 粉盤放決賽會用到的每種顏色各一顆（彼此至少 3 cm、離盤壁 1 cm），玩偶依序擺坐姿、斜傾、側躺。
2. `RIG_DATE=<新日期> d455` 開預覽：每顆方塊顯示顏色和編號，玩偶顯示 `plush sitting／tilted／side`。逐顆對照實物。
3. 不對時照順序處理，改完重開預覽再看：
   1. 方塊數不對（盤緣、桌面被當成方塊，或少了一顆）：回第 3 步重框托盤，或重擺方塊；
   2. 顏色不對：先換白平衡（白桌面 `unset D455_WB`，木紋桌面 `export D455_WB=5400`）；
   3. 還是不對，或玩偶擺法判錯：Agent 現場改程式。按 `s` 存一張，讀印出的 HSV、色距、玩偶高度，改造成誤判的那一個值：方塊顏色在 `src/agentic_sim/real_d455.py` 的 `COLOR_REF`；玩偶擺法在 `src/agentic_sim/real_plush.py` 的 `SIDE_MAX_MM`、`SITTING_MIN_MM`、`TAN_TOP`；托盤顏色在 `src/agentic_sim/real_locate.py`。旁邊註明場地、日期、實測值，跑相關測試，回來後經使用者同意再提交。
   - 也可以一次量整個場地的色表：存好畫面後 `tools/lab_day.sh d455-check <畫面> --tray pink --expect <從手臂看過去左到右的顏色> --fit-palette outputs/<新日期>-palette.json`，再 `export D455_PALETTE=<該檔>`、`rig-save`。
4. 全部判對才進第 5 步。

第 6 步的夾取都記進成功率地圖（版本名稱就是 `LABEL`）。接下來的優化照 `grasp-refine` skill 做。

## 判斷

- **方塊時有時無、本來夾得到突然一直夾空**：先跑 `d455-moved`，看相機有沒有被碰到。沒動的話，多半是深度漂移：確認程式版本有桌面校正（`depth_scale` 會記在偵測結果裡）。
- **顏色突然變差**（某個顏色認不到，顏色距離從 0.1–0.2 變成 0.4 以上）：檢查白平衡。D455 會記住上一次固定的白平衡；`D455_WB` 沒設時，程式會把自動白平衡打開。白桌面用自動，木紋桌面才用 5400。燈光整個換了（例如比賽場地）就重做第 4 步的辨識檢查。
- **夾空集中在某一個方向**（例如都偏外或偏同一側）：多半是補償或位姿的問題，回第 5 步，不是夾取參數的問題。
- **放置後沒確認到**、**米盤某格被重複使用**、**粉盤的方塊時有時無**：先看相機和托盤框。
  - 第 3 步的框是否貼合盤緣；
  - 方塊有沒有靠在盤壁上；
  - 看桌面時手臂是否在停放位（在起姿看桌面，手臂可能被誤認成玩偶）。
- **對準時每顆都要往同一方向推好幾公分**（實例：只從單一起點擬合時，每顆推 30–45 mm）：位姿收斂錯了，不是手臂的問題。確認 `d455-fit` 有跑 15 個起點（輸出有 `start i/15`），而且挑中的不是第 1 個；兩次拍攝結果應該一致。不要用對準點去修相機位姿當正式做法，那是最後手段。
- **`corr-fit` 警告誤差隨位置變化**：本來對準的點，套用新 `CORR` 後反而變差。先照上一條檢查位姿；位姿沒問題時，換一隻手臂常會剩 8–10 mm 隨位置變化的誤差（比賽手臂的關節零點偏差：手肘約 +3.7°、腕俯仰約 +2.9°），`CORR` 修不掉，但演練照樣夾得到（16/16、19/20）。演練通過就先用，記進報告。
- **擬合殘差偏大**（> 10 mm）：
  - 畫面裡有手或有方塊；
  - 有些點手臂大半跑出畫面（米盤左遠的點曾有 15–35 mm 殘差，已從預設點移除）。場地不同時先看 `--dry-run` 的預覽，點要落在相機看得到手臂的範圍；
  - 位姿收斂錯（看上兩條）。
  不要拿偏大的位姿進第 5 步，補償會把誤差吸收進去，換個位置就失效。
- **為什麼用 `--auto`**：扭力關時伸出去的手臂會掉，手扶的姿勢最後都變成收著的手臂只轉底座。手扶拍的 9 個姿勢曾有 8 個是停放位的 lift／elbow。開扭力讓手臂自己撐住遠處和高處的姿勢，人也不用進畫面。
- **不能開扭力時**（還沒教路線）：`d455-capture` 不加 `--auto`，扭力關手擺。只擺放手後會停住的姿勢，例如夾爪尖輕靠桌面、或手臂收直立；等它停住、手離開畫面再按 Enter（拍攝中動超過 1° 會被拒收）。
- **`trays` 框不出來**（例如木紋桌面：桌面符合米盤的顏色條件，第二個盤子偏灰綠）：`trays` 先用顏色框出盤子，再沿盤緣外側重新擬合（`real_locate.outer_quad`）；第一步的顏色框就失敗時，Agent 依色相，在每個盤子一個大致範圍內找遮罩，每邊取中段 60% 擬合直線，交點當角點，寫進 `trays.json`，`method` 欄位記下做法。量到的盤子尺寸要跟登記尺寸差 ≤ 1 cm。

## 報告

最後給操作者一張表：
- 手臂（follower id）、桌面、`D455_WB`、`D455_PALETTE`；
- 辨識檢查：顏色和玩偶擺法是否都判對；現場改了哪些程式的值（改前、改後、依據）；
- 位姿殘差、相機相對起始位姿移了多少、挑中第幾個起點；
- 托盤框和 P1–P4 的檢查結果；
- 用了幾顆對準點；新舊 `CORR` 和每個對準點補償前、補償後的誤差（mm）；
- 演練的夾取 k/n 和每顆耗時；
- 這一套的檔案：`POSE` 位姿檔、`TRAYS` 托盤框、`REFERENCE` 參考影像，以及 `rig-save` 記下的 `outputs/current-rig.sh`。
