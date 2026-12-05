# 隨機積木配置

這份文件給要在模擬中產生隨機積木擺位的人，說明怎麼啟動、哪些位置算合法、怎麼用 seed 重現，以及這個模式的限制。

開啟隨機模式後，啟動環境、重新載入實驗，以及按 **R／Reset** 都會抽一組新的積木配置。預設在粉紅儲存托盤內產生 1–8 顆，顏色從八色色盤獨立抽取，同色可以重複，米色放置盤保持空白。每輪的總數均勻抽取，各色數量由抽樣結果決定，不保證每種顏色都出現。

## 啟動

一鍵入口（實驗室場景與相機）：

```bash
uv run tools/lab.py --backend isaac --random-blocks --no-chat
# 需要聊天介面時，拿掉 --no-chat
```

直接啟動個別引擎：

```bash
docker/isaac/run.sh /isaac-sim/python.sh scripts/isaac_ee_teleop.py \
  --scene configs/scenes/lab_20261120.yaml --random-blocks
uv run scripts/mujoco_ee_teleop.py \
  --scene configs/scenes/lab_20261120.yaml --random-blocks
```

兩個引擎共用 `agentic_sim.random_blocks`，相機、機械臂與托盤沿用原場景。不加 `--random-blocks` 時維持固定配置，既有驗收情境照舊執行。

## 合法位置

積木保持直立、平放、不堆疊；每顆獨立抽取設定範圍內的 yaw（預設 −180° 到 +180°），不抽 roll 和 pitch。產生器用包住方塊水平投影的外接圓做保守檢查：

- 整顆積木位於桌面與粉紅托盤內側，距離邊界至少 8 mm；托盤有旋轉時也會換算。
- 積木底面在托盤底板上方 0.5 mm 生成，再由物理引擎落穩。
- 積木外接圓之間至少留 6 mm，避免初始重疊；避開其他托盤及機械臂基座區域。
- 中心落在設定的工作區內，上方接近點和夾取點都要通過 SO-101 的關節限制與傾斜 IK；方塊邊向對齊時允許立方體的 90° 對稱，所用朝向記在 `ik_orientation`。

這些只是初始配置與端點檢查，不保證任意抓取順序或整段搬運路徑無碰撞，也沒有檢查手臂每一段的掃掠體積；路徑與碰撞由動作執行器處理。

設定檔是 `configs/random_blocks.yaml`，可用 `--random-config <路徑>` 換掉，可調整總數區間、候選顏色、間距、取樣工作區及重試次數。空間不足或找不到足夠的 IK 合法位置時，有限次重試後會報錯，不會減少數量、重疊放置或只產生一部分場景。`check_ik: false` 只適合感知或幾何實驗，此時不保證抓取端點可達。

`--random-region table` 改在托盤外的裸桌面取樣。這個區域不符合任務執行器「只從儲存盤取料」的規則，所以預設與分揀任務都使用 `storage`。

## 重現與 Reset

- **seed**：不指定時，每次啟動取得新的隨機 seed。`--random-seed 42` 可重現同一串配置：首次為 episode 0，之後每次 Reset 依序為 1、2……。同樣的 seed、設定檔、場景及 Reset 次數，在兩個引擎產生同一組配置（含每顆的角度）；物理運動仍可能不同。程式重新啟動且帶同一個 seed 時，回到 episode 0。
- **紀錄**：每輪啟動會記錄 seed、episode、總數、各色數量、初始座標及每顆的 `yaw_degs`；常駐伺服器 `get_state` 的 `random_spawn` 也提供這份資料。
- **Reset**：會重建場景，以支援積木數量改變，所以比固定配置的位置重設慢。

## 和其他選項的關係

- 隨機模式由產生器決定顆數與顏色，`--blocks` 和面板的積木數量不會固定它。
- 不能同時指定 `--block-colors`（`--block_colors`）、固定的任務情境或顏色隨機化（color DR）。隨機模式下 Reset 會關閉面板的 color DR，避免畫面顏色與任務認定的顏色不一致。
- 顏色與位置不會在操作途中改變。

這個模組只負責產生模擬配置，感知仍需從相機影像辨識；`random_spawn` 是場景真值，不能當作視覺定位結果。固定決賽顏色組合（4 顆）的布局另有設定檔，以 `--random-config` 選用（`lab_20261120` 用 `configs/random_blocks_finals.yaml`，`lab_20261125` 用 `configs/random_blocks_finals_20261125.yaml`），見 [finals-shortage.md](finals-shortage.md)。
