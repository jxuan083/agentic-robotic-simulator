# 場景、資產與任務

這份文件給要載入或修改模擬場景的人，說明有哪些場地配置、共用資產的建模值與來源標記，以及模擬中的任務類型。場地與任務分開：同一組資產，以場地配置描述「東西擺在哪」，以任務描述「要做什麼」。

實機決賽不讀這些場景檔：實機的相機位姿、托盤位置與定位補償由 `rig-setup` 在現場校正（見 `.claude/skills/rig-setup/SKILL.md`）。模擬場景用來驗證流程、比較夾法參數。

## 場地配置

場景檔在 `configs/scenes/`，Isaac 與 MuJoCo 共用。

| 配置 | 內容 | 用途 |
|---|---|---|
| `lab_current_minimal` | 最小桌面場景（暫定參數），手臂沒有腕部相機座，沒有感測相機 | 既有驗收情境 |
| `lab_20261120` | 2026-11-20 實驗室單臂（右臂）配置：托盤擺位、桌面、D455 global 與腕部相機（含腕部鏡頭變形）、從實驗室休息姿態起步 | 相機視角、感知、一鍵入口；見 [lab-scene-cameras.md](lab-scene-cameras.md)、[lab-entry.md](lab-entry.md)。部分數值仍為 `estimated`／`provisional` |
| `lab_20261125` | 以 `lab_20261120` 為底，改成 2026-11-25 決賽演練的配置：托盤位置、實機停放位起步、待命點、徑向夾爪方向、米盤放置格位 | MuJoCo 決賽整單；見 [finals-shortage.md](finals-shortage.md) |
| `lab_20261128_plush` | `lab_20261125` 加上決賽柴犬玩偶，方塊初始位置避開玩偶 | 玩偶夾法的模擬比較；見 [plush.md](plush.md) |

- 比賽場地沒有獨立的模擬場景；比賽使用單臂，模擬沿用 `lab_20261125`。
- 兩地使用同一組托盤、相近的相機視角與操作區配置，以減少背景差異；光照、影像尺度與位置變化仍須測試。

## 資產

| 資產 | 建模值與來源 |
|---|---|
| SO-101 | Isaac 用 NVIDIA SO-101 Workshop 資產，MuJoCo 用 Menagerie 模型；實驗室場景使用帶官方腕部相機座的版本。關節讀值的換算見 [lab-scene-cameras.md](lab-scene-cameras.md#關節讀值的換算) |
| 積木 | 八色各八顆，邊長約 2.9–3.0 cm，整批平均 16.69 g。以參數化立方體建模，含碰撞、質量與材質；建模值邊長 0.0295 m、質量 0.01669 kg（非逐顆實測）。八色依實物照片與量測紀錄為紅 red、橘 orange、黃 yellow、淺綠 light_green（偏黃綠）、深綠 dark_green、藍 blue、淺藍／青 cyan（偏青綠）、紫 purple；沒有實測色號，模擬用 RGB 是暫定值，見 `configs/palettes/block_colors.yaml`（`color_id` 固定，調整 RGB 不改 ID） |
| 柴犬玩偶 | 柴犬坐在江之電 305 電車裡的布面玩偶，車身以圓角方塊、頭部以橢球作碰撞形狀；規格見 [plush.md](plush.md) |
| 放置區 | 米色大托盤，商品標示 36.5 × 26.5 cm |
| 儲存區 | 粉色中托盤，商品標示 30.5 × 23 cm |
| 托盤細節 | 盤緣高度約 17 mm（粉）、23 mm（米），內外尺寸差約 10 mm，盤底離桌面不超過 5 mm（操作者約略值）；內底與圓角未量 |
| 桌面 | 淺白色靜態長方體，材質接近實際 |
| 相機 | Global：RealSense D455 俯拍桌面；腕部：官方 SO-101 相機座上的 USB 相機。內參、位姿與來源見 [lab-scene-cameras.md](lab-scene-cameras.md#相機) |

建模原則：

- 托盤碰撞保留內部空間，不以整體凸包封住盤口。
- 摩擦、馬達動態與材質反射依實機表現調整。
- 參考 NVIDIA SimReady 資產流程的尺度、外觀、物理與動態測試；簡單道具不做完整的 CAD 或照片重建。文章與 Workshop 的軟體版本分開核對。
- Replicator 可用於影像標註與視覺變化；合成圖片本身不是 ACT 的動作示範。

本文只記錄建模採用的值，原始量測紀錄不放在 repo。

## 來源標記

場景可以先用暫定參數建立，不必等量測完成。`SceneSpec` 中每個尺寸、位置與相機參數都標記來源：

| 標記 | 意義 |
|---|---|
| `provisional` | 暫定值（商品標示、估計、近似建模值），附說明 |
| `measured` | 實測值，附量測日期或版本 |
| `estimated` | 由採集資料推算的值（例如深度與關節讀值的 ICP、影像投影），附方法 |

量測與相機校正是做實機對照的前提，不影響鍵鼠 EE 模擬操作。要讓模擬結果能和實機對照，需要：

1. 桌面長寬高、基座安裝位置。
2. 托盤內外尺寸與擺位。
3. 相機內參、外參與解析度（馬達校正不等於相機外參校正）。
4. 附尺度參考的俯視與側視照片。

評估報表要註明場景版本含哪些暫定參數，不把暫定場景的結果當成實機對照結果。

## 任務

模擬中的任務類型如下。任務情境檔在 `configs/tasks/`，執行入口與驗收見 [task-executor.md](task-executor.md)。

| 任務類型 | 內容 | 對應 |
|---|---|---|
| 基本分揀 | 依顏色與數量從粉盤抓放到米盤，托盤固定、積木位置改變 | 隨機積木配置見 [random-blocks.md](random-blocks.md) |
| 改單 | 抓放途中改需求：兩次抓取之間、下降途中、搬運中、已交付後 | `change_between_picks`、`change_during_descend`、`hold_*`、`retrieve_over_delivery`、`no_return_*` |
| 缺料 | 庫存不足時回問：改色、等補料或減量；待命時有人移料，重新觀察後修改剩餘任務 | `shortage_substitute`、`finals_shortage`；流程見 [agent.md](agent.md#缺料流程)，MuJoCo 整合見 [finals-shortage.md](finals-shortage.md) |

辨色測例：粉盤上的紅積木、米色盤上的黃積木。整盤放得上桌不代表每個角落都抓得到，可達範圍需另外測試（見 [perception.md](perception.md#抓取範圍)）。
