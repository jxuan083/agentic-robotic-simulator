---
name: grasp-refine
description: Write and improve a robot program strategy on the SO-101 (where and how it grasps — the plush by its resting state, blocks; placing) through one loop with two data sources — in MuJoCo (match the simulation to the real D455 frames, run many randomized cases of poses, angles, positions, softness, sensor noise and camera / arm error with every candidate on the same scene, pick a new version, check it on held-out cases) and on the real arm (per-cell success map, the operator's leader demonstrations at the failing cells, before / after on the same cells). Use when the user asks to design, train, tune, search or quantify a grasp strategy, mentions simulation strategy tuning, grasp-map, success map, failure cells, demonstrations, "寫策略", "模擬調策略", "擺角", "更多情況", "示範引導", "成功率地圖", "夾空", "盤緣". Camera pose, trays and the sag correction CORR after the rig changed belong to rig-setup.
---

# 機器人策略：模擬與實機的一輪迭代

做法的核心：
1. **用程式寫策略**（code as policy）：夾法是看得懂的規則和參數，例如「坐姿夾頭、後傾沿窗帶方向夾頂端、側躺夾電車」。新物件、新姿態很快就能寫出第一版，換場地也照樣能用，只要重做 `rig-setup`。
2. **少量人工示範，加上自動記下的失敗情境**。
3. **在模擬端構思新策略、篩選、定版**。
4. **部署到實機量測**。
5. **反覆迭代**：每一輪的失敗變成下一輪的情況。

所以不用像 ACT／VLA 收大量示範，失敗的原因也看得到。

這個 skill 寫夾取策略：在哪裡、用什麼方向和深度夾，夾哪個部位。相機位姿、托盤框和下垂補償 `CORR` 屬於手臂和場地的校正，用 `rig-setup`；開始調策略前，先確認那邊是好的，不然策略會去補校正的誤差。

方法、驗收規則與紀錄格式：`docs/grasp-refine.md`。玩偶夾法和歷次結果：`docs/plush.md`。

```
實機失敗（k/n、紀錄、實拍）──► A 模擬：找原因 → 候選策略 → 大量情況 → 定版 → 換一批驗證
        ▲                                                        │
        │                                              操作者核准新版
        └──── B 實機：同一組格子量 k/n ◄──────────────────────┘
               失敗格請操作者示範 → 讀出參數或規則 → 回到 A 檢查
```

| 情況 | 從哪裡開始 |
|---|---|
| 實機失敗了，或要一版新策略，手臂今天不能用 | A1 |
| 有新版要上機量；或某一版還沒有實機數字 | B1 |
| 實機某些格子一直失敗，模擬找不到原因 | B3（示範） |
| 全新的物件或技能，還沒有任何紀錄 | B3：在決賽會用的位置示範 3–5 筆 → A 定第一版 → B2 |

## 規則

- **安全**：照 `AGENTS.md` 的實機規則。開扭力前跟操作者確認：
  - 手臂在停放位、扭力關；
  - 工作區淨空、米盤淨空；
  - 粉盤只放這次要試的物件。
- **上機前**：新參數要先過模擬（A）和測試，並由操作者核准。Agent 不自行上機。
- **模擬只排除錯的方向、縮小範圍**：
  - 剛體加滾動摩擦只是軟布偶的近似；
  - 渲染的深度也只是近似。
  - 最後以實機 k/n 為準，報告要寫明模擬的限制。
- **先對齊實拍，再比策略**：模擬讀出的偵測數字要先和實拍對得上（高度、外形、頂端尺寸、角度）。對不上時，比出來的策略沒有意義。
- **公平比較**：
  - **模擬**：所有候選在同一個擺好的場景上試（複製場景狀態），誤差也相同。
  - **實機**：同一組格子、同樣次數、同樣擺法。
  - 兩邊都寫 k/n。單格差 1 次不算改善；示範格進步、其他格沒退步，才算有效。
- **挑參數和報成功率用不同情況**：模擬定版後換 seed 再跑一批，新版和現行版並排比。
- **版本**：
  - 每一版用新的標籤：玩偶改 `configs/real_plush.json` 的 `grasp.version`，實機量測時 `LABEL=` 用同一個名字。
  - 依據寫在 `_note_<版本>`，舊版留在紀錄和 git 歷史。
  - 不提供新參數時，舊行為要完全不變，並由測試確認。
- **研究工具和實機呼叫同一份程式**：候選策略寫成正式程式的參數（例如 `real_plush.grasp_plan`），不要只在研究腳本裡另寫一份。
- **Isaac Sim**：目前工具只做了 MuJoCo（`tools/sim_plush_study.py`）。要在 Isaac 跑同一套，先移植場景、感測模型和成功判定，不要宣稱已經支援。
- **用詞**：這是有人在迴路裡的技能修正，不稱 recursive self-improvement，也不宣稱是新方法。

## A. 模擬：找原因、出新版（不用手臂）

1. **讀實機失敗**，找出共同點：
   - 讀 `outputs/grasp_trials.jsonl`。每次夾取都自動記下：
     - 當時看到的（`seen`：姿態、高度、外形、頂端外形、部位）；
     - 怎麼夾（`plan`）；
     - 結果（`success`、`reason`、`gripper_pct`、`held_by`）；
     - 那次看桌面的畫面（`look`：`outputs/looks/<run>/look-*.npz`）。
   - 例：p2 的後傾夾空 3 次，`plan.yaw` 剛好是 0° 或 90°（格線方向），代表方向的來源退化了。
   - 夾爪方向看起來差 90° 時，先比對控制紀錄的腕轉角和計畫的開合方向：玩偶要照計畫方向轉腕（`exact_yaw`），用方塊的 `hover` 會被折到徑向 ±45° 以內。
   - 有存檔的實拍（`look` 或 `outputs/d455/*/locate-*.npz`）就直接跑偵測器：
   ```
   uv run --with opencv-python-headless tools/sim_plush_study.py real --frames <資料夾> --pose <位姿>
   ```
2. **對齊模擬和實拍**：
   - 同樣的姿態，比較模擬渲染和實拍的偵測數字。
   - 看實拍影像，確認真實的姿態長什麼樣子。例：實機的後傾是柴犬頭朝上、繞電車長軸往後倒、停在半途，不是直立在電車端面上；模擬要用 `--family tilt_up` 才擺得出來。
   - 調整項目：
     - 姿態類別和角度範圍；
     - 軟度：滾動摩擦讓布偶停在放下的姿態；
     - 深度模型：平滑、雜訊、邊緣破洞。平滑太重時外形會變胖，要比實拍外形的短邊。
3. **情況要夠多**（`sample_case`）。
   - 每個參數都隨機：
     - 姿態類別與連續角度；
     - 朝向 0–360°；
     - 位置撒滿可達區，靠牆也算；
     - 摩擦、重量、軟度；
     - 深度雜訊、色偏；
     - 相機位姿誤差：約 0.3°、3 mm；
     - 手臂執行誤差：約 4 mm。
   - 數量：至少 600 種情況，每種狀態 100 種以上。不要只用幾個手挑的姿態。
4. **候選策略要有物理理由**：
   - 每個候選只改一件事：方向的來源、夾哪個部位、夾取點、深度或張開量。
   - 參數格寫在 `GRIDS`。每種情況固定試現行版，再隨機抽 K 組（部分因子設計），每個參數值都會在很多姿態上被試到。
5. **跑**：8 核約每分鐘 15–20 種情況。同一個 `--out` 可以續跑。
   ```
   export MENAGERIE_DIR=$PWD/outputs/mujoco_menagerie MUJOCO_GL=egl
   uv run --with opencv-python-headless tools/sim_plush_study.py run --cases 600 --k 8 --out outputs/grasp_map/study-<日期>
   uv run --with opencv-python-headless tools/sim_plush_study.py report outputs/grasp_map/study-<日期> --json <摘要>
   ```
6. **看失敗過程，不只看數字**：
   - 挑幾個失敗的情況，把四個時間點（上方、下降、閉爪、抬起）拍成圖：被手指推倒、被斜面擠出去，還是滑落？
   - 找到原因再改，不要只靠掃參數。
   - 例：後傾時固定指壓在電車頂角，把玩偶推倒。
7. **定版**：
   - 每種狀態取信賴下限最高、試過夠多次的組合（`report` 的 best）。
   - 邊際成功率要和它一致，避免只靠少數幾次。
   - 寫進設定，換新版本，補測試，跑相關測試。
8. **換一批情況驗證**：換 `--seed`，用新版當 `--params`、`--k 0` 再跑一批，和現行版並排比。新版在每種狀態都不退步，才交給操作者。
9. **請操作者核准**：
   - 說明改了什麼、物理理由、模擬的 k/n 和限制。
   - 指出實機要特別看的地方，例如後傾的夾爪方向、側躺夾哪塊。
   - 核准後到 B2。

## B. 實機：量測與示範

1. **現況**：先讀紀錄，不要重量已經有的版本。
   ```
   tools/lab_day.sh grasp-map report plush      # 或 block
   ```
   讀 `outputs/grasp_map/<object>.png` 和 `.json`，指出失敗的格子和原因（`reason`、`gripper_pct`、玩偶的 `plan`）。
2. **量測**（這一版還沒有數字時）：請操作者執行，並說明每次要做什麼。
   ```
   LABEL=<版本> tools/lab_day.sh grasp-map plush
   ```
   - 主控台會指定格子和朝向，D455 畫面上用黃框標出。
   - 操作者擺好物件後按 `g`；`s` 跳過這次，`q` 結束。
   - 預設次數：玩偶自由擺放 12 次（`--count` 可改），程式自己判斷姿態；方塊每格 2 次。
   - 只量部分格子時加 `--cells i,j ...`；玩偶指定格子時每格 3 次（朝向 0／60／120°）。
   - 玩偶要涵蓋各種姿態和朝向，不要只擺坐姿。
3. **示範**：請操作者在失敗的格子用 leader 示範，每格 2–3 筆。
   - 玩偶用 `tools/lab_day.sh plush`，方塊用 `tools/lab_day.sh grasp`。
   - 示範要一致：同一套動作，抬穩 6 cm 以上再按 `c`。
4. **讀示範**：
   ```
   tools/grasp_map.py demos outputs/<日期>-plush
   ```
   - 這一步把每筆閉爪時的抓點換成程式參數：徑向、切向、頭頂下深度、張開量、夾住讀數。
   - 比較示範的中位數和現行參數。
   - 再看失敗那幾次的腕相機閉爪畫面，判斷原因，例如：
     - 合在物件前面：徑向偏短；
     - 夾到偏側：切向偏移或定位誤差；
     - 壓到頭：抓點太低；
     - 滑落：夾不緊或抬太快。
5. **改**：
   - 示範一致時，改全域參數（新 `version`）；只有某區不同時，寫依位置的規則，並加測試。
   - 新參數回到 A：用同一套模擬情況比新舊版。示範和模擬不一致時（例如軟布偶被手指撥開，剛體做不到），寫進 `_note_<版本>`，以實機為準。
6. **報告**：見下一節。

## 報告

這份報告也是簡報的素材，用同樣的順序寫：

1. **實機失敗**：版本、k/n、失敗的共同點。
2. **找到的原因**：實拍和模擬的比對、失敗過程圖。
3. **新版**：改了什麼、物理理由。
4. **模擬驗證**：每種真實姿態新舊版的 k/n（換一批情況），以及模擬判錯狀態的比例。
5. **實機驗證**：同一組格子新舊版的 k/n、示範格和其他格、退步的格子，附 `outputs/grasp_map/<object>.png`。
6. **限制**：模擬和實拍對不上的地方。例：剛體比實機高 6–10 mm，軟布偶被手指壓開的效果模擬不到。
7. **下一輪**：要示範或量測哪裡。
