# 模擬端積木感知：分割、八頂點與指定顏色定位

這份文件給使用或修改模擬端感知的人，說明 `agentic_sim.perception` 的兩種分割後端、輸出格式、由單張影像推算積木八個頂點、模擬器裡的即時預覽，以及「指定顏色找一顆積木」的 global＋wrist 定位流程與 MuJoCo 評估結果。

適用範圍：這些模組在模擬端（Isaac Sim、MuJoCo）和離線影像上使用。實機決賽的 D455 選料與交付核對由實機任務伺服器的 D455 彩色＋深度偵測負責，不經過本文的模組，見 [real-task.md](real-task.md)。本文的顏色規則與門檻都依模擬渲染影像訂定，尚未在實拍影像上驗證。

## 總覽

| 功能 | 入口 | 依賴 |
|---|---|---|
| YOLO 實例分割（需自備權重） | `python -m agentic_sim.perception.cli` | 獨立環境 `requirements-perception.txt` |
| 傳統視覺分割（HSV 閾值） | 同上，加 `--backend classical` | 獨立環境 `requirements-perception-classical.txt` |
| 單張影像推算八頂點 | `tools/estimate_block_vertices.py` | 同傳統視覺 |
| 鍵盤操作時的即時預覽 | `scripts/isaac_ee_teleop.py`、`scripts/mujoco_ee_teleop.py` 加 `--live-perception` | 模擬器環境 |
| 指定顏色定位（global 粗找、wrist 精修） | `tools/locate_target_color.py`（MuJoCo） | `.venv-mujoco` |

所有模組只接收 RGB `uint8` NumPy 影像，不讀取模擬器真值或積木位姿。結果 mask 是原始影像大小的 bool array，留在記憶體中，可交給後續的 RGB-D 對應模組。

## YOLO 實例分割

Ultralytics 內部把輸入當作 OpenCV BGR，因此推論前會明確轉換；CLI 用 OpenCV 讀圖後也會先轉成 RGB 再呼叫核心。

### 安裝與權重

建立獨立的感知環境，避免把 Ultralytics、OpenCV 或 ByteTrack 依賴裝進模擬器或實機的 Python：

```bash
python3 -m venv .venv-perception
.venv-perception/bin/python -m pip install -r requirements-perception.txt
```

`requirements-perception.txt` 明列追蹤依賴 `lap`。推論時會設定 `YOLO_AUTOINSTALL=False`；追蹤依賴不存在時，程式會報錯並要求在這個獨立環境安裝，不會自動安裝套件。

設定範本是 [`../configs/perception.yaml`](../configs/perception.yaml)。把自己訓練的單一 block 類別 segmentation 權重放在 `weights/block-seg.pt`，或修改 `model_path`。模型、資料集及輸出檔不提交到 repo。一般 YOLO COCO segmentation 權重沒有本專案的積木類別，不能拿來辨識積木。repo 目前沒有適用的權重，也還沒有用真實積木的相機影像驗證辨識準確率。

已有 Isaac Sim 時，可以擷取只做渲染的 8 色 RGB 場景，當作程式流程的樣本（不是實拍，也不含偵測標註）：

```bash
docker/isaac/run.sh /isaac-sim/python.sh tools/capture_block_scene.py \
  --output outputs/block-scene-capture --frames 48 --fps 16 --width 1280 --height 720
```

這個工具另外建一個靜態的桌面、托盤與積木場景，只擷取 RGB，不含 SO-101 機械臂或任何運動，不能代表完整模擬場景的驗證。積木座標與顏色只用來建立渲染場景，不會輸出成偵測結果。

### 推論

```bash
PYTHONPATH=src .venv-perception/bin/python -m agentic_sim.perception.cli path/to/image.jpg --config configs/perception.yaml --output outputs/perception
PYTHONPATH=src .venv-perception/bin/python -m agentic_sim.perception.cli path/to/video.mp4 --track --jsonl --output outputs/perception-video
```

預設不開視窗，有桌面的環境可加 `--preview`。每個影格輸出 JSON、每個偵測的 PNG 二值 mask 與 overlay JPEG；影片加 `--jsonl` 時輸出逐影格的 `detections.jsonl`。沒有偵測時是 `"detections": []`。缺少權重、不是 segmentation 模型或讀不到輸入時，會顯示明確的錯誤。

### 標註與微調

用 CVAT、Label Studio 或其他 polygon 標註工具逐顆描出積木實例。資料要涵蓋預期的相機高度、背景、照明、遮擋、積木旋轉與顏色；不要把同一場景的相鄰影格同時切到 train 和 val，以免資料洩漏。匯出 Ultralytics segmentation polygon 格式：每張圖一個同名 `.txt`，每列為 `class_id x1 y1 ... xn yn`，座標正規化到 0–1。單一 block 類別的 `data.yaml` 可以寫成：

```yaml
path: /data/block-seg
train: images/train
val: images/val
names:
  0: block
```

在獨立感知環境裝好 `requirements-perception.txt` 後，用官方 Ultralytics CLI 微調並驗證：

```bash
yolo segment train model=yolo11n-seg.pt data=/data/block-seg/data.yaml imgsz=640 epochs=100
yolo segment val model=runs/segment/train/weights/best.pt data=/data/block-seg/data.yaml
```

挑驗證集 mask mAP 與目標環境表現都可接受的 `best.pt`，把路徑寫進設定檔。官方 `yolo11n-seg.pt` 只是 segmentation 的初始化權重，本身不會辨識本專案的積木。

## 傳統視覺分割

`--backend classical` 用 HSV 飽和度／亮度閾值找彩色前景，再做形態閉合與去噪、連通元件，並以面積、最小邊長、長寬比及 solidity 篩選。可在 [`../configs/perception-classical.yaml`](../configs/perception-classical.yaml) 設正規化的 ROI；ROI 在形態處理後會再套用一次，候選不會長出 ROI。輪廓內部會填洞，並盡量把同一連通前景的明暗面保留為一個候選。預設 `close_kernel: 3` 在合成測試中能分開間隔 4 像素的兩個不同色物件；貼在一起或間隔極窄的積木仍可能被閉合成一個，需依影像調參。

這個後端不載入 YOLO、PyTorch 或權重，只需要 NumPy、PyYAML、OpenCV。同樣用另外的環境安裝：

```bash
python3 -m venv .venv-perception-classical
.venv-perception-classical/bin/python -m pip install -r requirements-perception-classical.txt
PYTHONPATH=src .venv-perception-classical/bin/python -m agentic_sim.perception.cli \
  path/to/image.png --backend classical --config configs/perception-classical.yaml \
  --output outputs/classical-image
PYTHONPATH=src .venv-perception-classical/bin/python -m agentic_sim.perception.cli \
  path/to/video.mp4 --backend classical --track --jsonl --fps 30 \
  --config configs/perception-classical.yaml --output outputs/classical-video
```

- **`confidence`**：飽和度與形狀品質組合成的排序分數，**不是模型機率**。
- **追蹤**：以「顏色相同」加「中心像素距離最近」做一對一配對，可設定最大距離和允許漏掉的影格數。ID 在同一個 detector 執行期間遞增、不重用；`reset_tracker()` 清空活躍配對，但不重設 ID 計數。同色積木交錯、互相遮擋、快速移動或分割合併時，ID 可能交換或遺失，不保證遮擋前後是同一顆。
- **限制**：這是只用 RGB、以像素尺度判斷的前景基線，面積與形狀門檻不是 RGB-D 幾何驗證。同色物件相貼、背景有相近飽和色、陰影讓飽和度下降或鏡面高光，都可能造成合併、漏檢或誤檢。顏色依可設定的 HSV 區間判斷，亮暗綠與黃綠在不同照明下可能混淆；場景測試中有一顆偏黃綠的積木被分成 yellow。一次靜態渲染成功不代表真實相機下的準確率。

### 匯出候選標註

可以輸出 YOLO segmentation 格式的候選標註，給人工審核：

```bash
PYTHONPATH=src .venv-perception-classical/bin/python -m agentic_sim.perception.cli \
  path/to/video.mp4 --backend classical --track --fps 30 \
  --config configs/perception-classical.yaml --output outputs/classical-video \
  --export-yolo outputs/block-label-candidates
```

- `images/` 與 `labels/` 同名；一張圖一個 label txt，同一影格的候選各佔一列。影片會保存對應的原始 RGB 影格 PNG。
- `manifest.jsonl` 逐筆偵測記錄 `label_line_index`、略過原因及 `needs_review` 狀態。沒有候選的影格也要人工判定，不能預設為負樣本。
- 含洞或由多個不連通元件組成、無法用單一 polygon 表示的候選會略過，該影格標為 `incomplete_needs_review`。
- 每次執行只清除上一份 manifest 列出、且位於這個匯出目錄內的檔案；如果輸入本身就是要被清除的已匯出影像，會拒絕執行。
- 候選標註不是 ground truth。請人工修正 polygon、檢查漏檢與誤檢後再納入資料集；程式不會啟動訓練。

## 輸出格式

`FrameDetections` 包含 `frame_id`、`timestamp_s`、`image_size`（height, width）及 `detections`。每筆偵測包含 `detection_id`、`track_id`、`class_name`、`confidence`、`color`、`bbox_xyxy`、`centroid_uv` 和記憶體中的 `mask`。

- **像素座標**：原點在左上角，u 向右、v 向下；質心是二值 mask 像素座標的平均。
- **bbox**：模型輸出的連續 xyxy 邊界，順序 x1,y1,x2,y2，右／下邊界依半開區間解讀。
- **時間**：`timestamp_s` 可以是 null；`timestamp_source` 標記 `image`、`caller`、`frame_rate`、`media_position`，來源沒有有效時間時為 null。影片 FPS 有效時用「影格索引／FPS」；否則只採用遞增的解碼器媒體位置，不拿推論耗時當影片時間。可用 CLI `--fps` 指定影格率。
- **ID**：
  - `detection_id` 每張影格從 0 起算，只在該影格有效。省略 `frame_id` 時，detector 會自動遞增影格編號。
  - YOLO 後端的 `reset_tracker()` 清除關聯並把自動影格編號歸零；傳統視覺後端清空活躍配對，但保留不重用的 track ID 計數。
  - YOLO `track=False` 不追蹤，`track_id` 一律為 null；在追蹤與純預測之間切換不會清除偵測。YOLO 的 `track_id` 由 ByteTrack 產生，傳統視覺的由顏色與像素中心配對產生；沒有追蹤結果時為 null。
  - 遮擋太久、ID 重用或視角、影像中斷時，不保證仍是同一顆積木。
- **mask**：JSON 不內嵌大型 mask；CLI 把 mask 寫成 PNG，並在 JSON 以 `mask_path` 指向檔案。

Python 呼叫範例：

```python
import cv2
from agentic_sim.perception import BlockPerception, PerceptionConfig

detector = BlockPerception(PerceptionConfig.from_yaml("configs/perception.yaml"))
rgb = cv2.cvtColor(cv2.imread("frame.jpg"), cv2.COLOR_BGR2RGB)
frame = detector.predict(rgb, timestamp_s=0.0, timestamp_source="caller")
for item in frame.detections:
    print(item.detection_id, item.track_id, item.color, item.centroid_uv)
    depth_for_this_mask = depth_image[item.mask]  # RGB-D geometry is a separate module
```

### 接 RGB-D

深度模組可以直接沿用 `FrameDetections` 的影格、時間、影像大小，以及每筆偵測同尺寸的 bool `mask`：在對齊後的深度影像上，取 `mask` 範圍內的有效深度計算 3D 幾何。相機內外參、深度尺度、RGB-D 對齊、抓取點與座標轉換由後續模組負責；本模組不假設相機型號或安裝位置。

## 八個幾何頂點

`tools/estimate_block_vertices.py` 對一張已校正相機的 RGB 影像做傳統視覺分割，再把**已知邊長、直立、平放在已知支撐面上**的立方體投影到影像，擬合每個 mask 的完整外輪廓（頂面與看得到的側面）。最佳化的未知數是 x、y、yaw；高度由支撐面與邊長決定。不使用積木的初始位置、模擬真值或隨機抽樣紀錄，也不假設 mask 質心就是頂面中心。

```bash
# 使用 classical 環境；輸入必須是完整的相機畫面，不能截取或縮放 GUI 小視窗
PYTHONPATH=src .venv-perception-classical/bin/python tools/estimate_block_vertices.py wrist.png \
  --camera wrist --scene configs/scenes/lab_20261120.yaml \
  --joints <pan_rad> <lift_rad> <elbow_rad> <wrist_pitch_rad> <wrist_roll_rad> \
  --output outputs/block-vertices
```

- **關節角度**：`--joints` 是和照片**同一曝光時刻**的五個實際關節角度，採本 repo 的共用定義（弧度），不能用目標關節命令，也不能直接傳 LeRobot 的度數。也可以用 `--joint-state snapshot.json`，內容含 `joint_positions_rad` 五個值和可選的 `timestamp_s`。腕部相機用 FK 和場景裡的相機安裝位姿算出 `mount_from_cv`；缺少關節讀值時拒絕估計。照片和讀值是否同步由呼叫端保證，工具本身無法驗證。
- **鏡頭**：鏡頭模式預設沿用場景；理想針孔影像要加 `--wrist-lens pinhole`。原始變形影像會先依內參與畸變參數校正 mask，再擬合投影，最後把八點投影回原始影像。`--camera global` 改用固定的 global 相機，不需要關節角度。輸入影像解析度必須和相機設定一致。

輸出 `vertices.png`（八點與線框）和 `vertices.json`，後者含各筆偵測的 `geometry`：

- `vertices[0..3]` 是底面四點，`vertices[4..7]` 是對應的頂面四點。由上往下看，局部座標依 (-x,-y)、(+x,-y)、(+x,+y)、(-x,+y) 編號。
- `xyz_m` 是 mount 座標（公尺）；`uv_px` 是原圖左上角為原點的像素座標。
- 八點的 `source` 一律是 `geometry_inferred`，包括落在看得到的面上的點；它們不是直接觀測到的角點。`self_visible` 只檢查立方體自身的遮擋，判斷不了機械臂或其他物體造成的遮擋。
- 圖上底面點為橘色、頂面為青色；自身遮擋的點為空心，隱藏邊為虛線。標籤是 `detection_id:vertex_id`。
- `fit_iou` 是投影與 mask 的吻合程度，不是三維定位準確率或抓取信心。低於 `--min-iou`（預設 0.82）、被畫面邊界截斷或支撐面在相機後方時，輸出 `rejected` 和空的頂點清單。

**適用範圍與精度**：不支援未知高度、傾倒、堆疊或明顯的外部遮擋；兩顆相貼時也可能分割不開。結果取決於邊長、支撐面高度、相機內外參與關節校正是否正確；目前腕部相機的參數仍有推算值與暫定值，所以輸出是估計值。立方體有 90° 旋轉對稱，yaw 以 π/2 取模，頂點編號不保證對應固定的實體角點，也不保證跨影格不變。

這些頂點可作為離線標記或抓取技能的幾何輸入，目前沒有作為 ACT 的模型輸入。若要給 ACT 使用，訓練與推論必須採用一致的座標系、編號與輸入格式。

**外參來源**：離線工具由關節 FK 計算腕部相機外參；即時預覽則用同一渲染影格的相機 view matrix。Isaac 的腕部相機由 `WristCameraFollower` 在每次物理更新後，以實際夾爪連桿位姿設定相機的 world pose（使用 reset transform stack），所以手臂移動後相機位姿與畫面一致。兩者都不讀取積木真值。

## 鍵盤操作時的即時預覽（Isaac、MuJoCo）

```bash
docker/isaac/run.sh /isaac-sim/python.sh scripts/isaac_ee_teleop.py \
  --scene configs/scenes/lab_20261120.yaml --random-blocks --random-seed 42 \
  --live-perception --perception-camera both --perception-hz 2 \
  --perception-json outputs/perception-live/isaac-latest.json
uv run scripts/mujoco_ee_teleop.py \
  --scene configs/scenes/lab_20261120.yaml --random-blocks --random-seed 42 \
  --live-perception --perception-camera both --perception-hz 2 \
  --perception-json outputs/perception-live/mujoco-latest.json
```

也可以用一鍵入口：

```bash
python tools/lab.py --backend mujoco --no-chat --random-blocks --live-perception --perception-camera both
```

- **顯示**：Isaac 的 global／wrist 預覽是兩個同時可見、標題不同的視窗；MuJoCo 在兩個相機小畫面上疊圖，旁邊列出各鏡頭的積木中心 XYZ、被拒絕的候選、結果年齡與是否過舊。`--perception-camera global` 或 `wrist` 只開一台。兩個引擎都只用影像估算，不讀積木位姿。
- **輸出檔**：`--perception-json <路徑>` 定期覆寫最新結果；每台相機記錄影格、取像時間、相機矩陣、候選中心、八頂點、擬合結果或拒絕原因，以及結果年齡。Reset 會清除前一場景的顯示與 JSON 內容。
- **操作工作區（M）**：進入後收起這些預覽浮窗，改在相機格內切換原圖或標註快照（按 1／2）。標註只畫在產生它的那張影格上，結果超過 2 秒就改顯示原圖並註明，見 [operator-workspace.md](operator-workspace.md)。`--annotations off` 讓相機格一開始顯示原圖；`--perception-stage capture` 只取圖不估測，給效能對照用；`--perception-delay` 是測試用的估測延遲。
- **取像**：每次擷取感測器完整解析度的 RGB，以及**同一渲染影格**的 view／projection matrix，由這張影格的 view matrix 決定外參，不會把較晚的關節角度套到舊影像上。理想針孔的內參取該次渲染的 projection；有畸變的相機沿用場景的鏡頭內參與畸變。不使用深度影像。
- **更新節奏**：一次最多一個背景估算工作，忙碌時不排隊累積舊影像；`--perception-hz` 是更新頻率上限，不保證每秒達到。疊圖和數字來自同一張處理後的快照。`Snapshot age` 從取像完成回報時起算，超過 2 秒標示 `STALE`，不會把舊的八點畫到正在移動的新畫面上。畫面截斷、分割合併或擬合不佳的候選顯示為 rejected；沒有候選時清空上一幀的座標。
- **支撐面高度**：兩個引擎都用當次場景的支撐面（`agentic_sim.scene_layout.block_support_top`，和產生積木時同一個值）。固定配置與 `--random-region storage` 是粉紅托盤底板 0.004 m；`--random-region table` 是桌面 0 m。估測的中心高度是支撐面加半個邊長。
- **伺服器狀態**：`get_state` 回傳的 `perception.cameras.global` 與 `.wrist` 各自包含 `latest`（相機矩陣、候選、中心、八點）、`age_s`、`stale`、`processing` 與 `error`，和模擬真值欄位分開。偵測 ID 只在該影格有效；移動中的腕部畫面不靠像素距離追蹤來假裝維持同一顆積木。MuJoCo 的 `--perception-json` 內容就是這份 `perception` 狀態。
- **限制**：八點受上一節「直立、已知邊長、已知支撐面」的假設限制；積木被抬起、搬離托盤、傾倒或被遮擋時，結果不能當作可靠的抓取座標。

透過 VS Code Remote 使用時，改用 `docker/isaac/remote.sh run` 啟動並轉發 6080，就能在瀏覽器同時操作手臂和觀看八點預覽，見 [remote-desktop.md](remote-desktop.md)。

## 指定顏色定位：global 粗找、wrist 精修

給一個場景中存在的顏色，找出一顆該色積木並輸出位姿（mount 座標，公尺／弧度），交給抓取技能；找不到或抓不到時，由 wrist 確認後回報。核心在 `agentic_sim.perception.localize`，參數在 [`../configs/target_localization.yaml`](../configs/target_localization.yaml)，MuJoCo 的執行與評估入口是 `tools/locate_target_color.py`。

### 流程

1. **global 粗找**：手臂在 home，拍一張 global 影像，取擬合成功、顏色相符的積木當候選，**離手臂底座近的先試**（最可能抓得到）。渲染評估中 global 只有兩種混淆：深綠看成淺綠、淺綠看成黃。所以找深綠時也試 global 標為淺綠的積木，找淺綠時也試標為黃、深綠的（`global_lookalikes`），排在同色候選之後。最多 4 個候選。
2. **wrist 精修**：對每個候選，算出讓它落在 wrist 畫面中央的 EE 位置（`plan_wrist_view`：控制器 IK 加相機座 FK，求光軸與積木高度平面的交點並迭代修正）。EE 高度 0.10 m，夾爪保持垂直，相機約在積木上方 0.10 m、俯角約 45–57°；拍不到時改用 0.12 m。經控制器（IK、限速、物理步進）移到定位後拍一張 wrist：
   - 候選 3 cm 內有該色的 wrist 擬合 → 確認，位姿取 wrist。
   - 有其他顏色的 wrist 擬合 → 這個候選是混色，換下一個。
   - 沒有擬合，但有一個至少一顆積木大小的輪廓蓋住候選，且候選頂面投影處的 wrist 像素是目標色（例如兩顆同色積木在畫面中相貼）→ 確認顏色，位姿取 global（`source.pose: global`）。黃、淺綠、深綠單看頂面分不出來，不走這條路（`color_only_excluded`），必須有完整擬合。
   - 都不符合 → 換高度或換下一個候選。
3. **抓不抓得到**：確認後，用確認的位姿檢查抓取 IK（`random_blocks.grasp_ik_checker`：上方接近點與夾取點都要有解，試立方體四個 90° 朝向）。抓得到 → `found`；抓不到 → 記下後繼續試下一個候選（可能還有同色、抓得到的）。
4. **結果** `target.json`：
   - `found`：有一顆確認過、抓得到的積木。
   - `unreachable`：wrist 確認過該色積木，但都在抓取範圍外；附第一顆的位姿作為證據。只有 wrist 確認後才會這樣回報。
   - `not_found`：沒有一顆被 wrist 確認，包括 global 看到但 wrist 看不到（遮擋、拍不到）的情況；`reason` 說明原因，由上層（語言模型）決定怎麼回應。
   - 位姿欄位：`center_xyz_m`、`yaw_rad_mod_pi_over_2`（立方體 90° 對稱）、八頂點 `vertices_xyz_m`、`fit_iou`、`graspable`，以及 `source`（位姿來自 wrist 或 global、影格號、相機外參、同一顆積木的 global 估計）。若要給 ACT 當輸入，格式尚未定案。

**wrist 的分層分割**：wrist 近拍時，不同顏色的積木常在畫面中相貼，合成一個擬合失敗的輪廓。因此 wrist 的分割分三層：先整塊擬合；失敗的輪廓再依色相區段切開（`ClassicalConfig.split_by_hue`）；仍失敗且是綠色時，再依亮度分淺綠／深綠（`split_green_by_value`）。只有上一層失敗才往下切，避免把側面偏暗、色相落到相鄰區段的積木切壞；切開後仍擬合不了的部分保留為 rejected（顏色仍可作為證據）。在同一批評估影像上，分層後 wrist 擬合成功數由 Isaac 12/80 提高到 44/80、MuJoCo 由 6/24 提高到 14/24，沒有多出誤檢或辨色錯誤。global 不分層（全部切開會讓 Isaac global 少 3 顆）。

**顏色相關的規則**（global 混色、哪些顏色不能只看頂面）都依模擬調色盤的渲染結果訂定；實機積木的色差明顯，換成實拍時要重新檢查這些設定。

### 使用

```bash
# 評估：每場 8 顆隨機積木，目標色從當場存在的顏色隨機選；真值只在 target.json 寫出後用來評分
MUJOCO_GL=egl PYTHONPATH=src .venv-mujoco/bin/python tools/locate_target_color.py --episodes 20 --seed 7
# 積木可放在托盤任何位置，包括抓不到的遠角（預設只放抓得到的位置）
MUJOCO_GL=egl PYTHONPATH=src .venv-mujoco/bin/python tools/locate_target_color.py --episodes 20 --seed 3 --anywhere
# 在瀏覽器桌面看一場（VS Code 轉發 6080，見 remote-desktop.md）
tools/mujoco_remote.sh --locate --seed 7
# 不開視窗、錄成影片：每場 episode_*/video.webm（左：場景與狀態列；右：最近一次 global／wrist 拍攝與擬合）
MUJOCO_GL=egl PYTHONPATH=src .venv-mujoco/bin/python tools/locate_target_color.py --episodes 3 --seed 99 --video
```

輸出預設寫到 `outputs/target-localization/<時間>/`（`--output` 可改）：`evaluation.json`、`evaluation.csv`，以及每場一個目錄，內含 global 與每次 wrist 拍攝的原圖、疊圖、`target.json` 與事後評分。

### 抓取範圍

以抓取 IK 檢查粉紅托盤內每 1 cm 的積木中心（468 點，4 種朝向）：78% 任何朝向都抓得到，21% 完全抓不到，集中在遠離手臂的角落；分界約在離底座 0.44 m（托盤最遠的內角 0.56 m）。這是運動學結果（傾斜上限 60°，暫定值；不含自身碰撞與桌面），實機的範圍只會更小。預設的隨機積木只放在抓得到的位置，`--anywhere` 才會放到遠角。

### 結果（MuJoCo，2026-11-21）

5 組共 110 場，每場 8 顆積木。預期結果由真值決定：目標色有任何一顆抓得到 → 應回報 `found`，否則應回報 `unreachable`。「正確」指回報與預期相同，且位姿與一顆目標色積木的中心、八頂點誤差都 ≤ 5 mm（`found` 時該積木還要抓得到）。

| 設定 | 場數 | 正確 | 預期 found → 回報 | 預期 unreachable → 回報 |
|---|---:|---:|---|---|
| 只放抓得到的位置（seed 20261121／7／99） | 50 | 48 | found 48、not_found 2 | — |
| `--anywhere`（seed 3／11） | 60 | 59 | found 54 | unreachable 6（其中 1 場位姿誤差 6.1 mm） |
| 合計 | 110 | **107** | | |

- **抓得到卻回報抓不到：0 次**；拿錯顏色：0 次。
- 失敗的 3 場：2 場 `not_found`（目標與鄰近積木在 wrist 畫面中相貼、無法擬合，且是不允許只看頂面的黃／綠）；1 場正確回報 `unreachable`，但遠角只能從近側斜看、目標被部分遮擋，位姿誤差 6.1 mm。
- 遠角的積木 wrist 只能從靠手臂這一側斜看，被前面的積木擋住時無法確認，會回報 `not_found` 而不是 `unreachable`。

| 量測（有位姿的 107 場） | 平均 | 中位數 | 最大 |
|---|---:|---:|---:|
| 中心誤差 | 0.51 mm | 0.31 mm | 6.11 mm |
| 八頂點 RMSE | 0.70 mm | 0.48 mm | 6.12 mm |
| yaw 誤差（mod 90°） | 1.1° | 0.7° | 7.7° |
| wrist 拍攝次數（110 場） | 1.4 | 1 | 7 |
| 模擬時間（110 場） | 1.9 s | 1.6 s | 6.2 s |

- 對照：只用 wrist 在 11 個固定點掃描的指定顏色搜尋成功 5/10；這個流程的成功率明顯較高，多半只需一次 wrist 拍攝。
- 在模擬中 global 位姿本身就很準（中心誤差最大約 1.4 mm）；wrist 位姿平均略好，但偶有較大誤差。wrist 的主要貢獻是確認顏色，以及回報抓不到之前的確認。實機 global 相機的外參是推算值（殘差中位數 4.6 mm，見 [lab-scene-cameras.md](lab-scene-cameras.md)），wrist 近拍的價值預期更大，需實機驗證。
- 整個掃描過程機械臂沒有碰到積木（接觸 0 幀），積木最大位移小於 0.001 mm。
- 限制：只用 RGB、已知邊長、直立平放在粉紅托盤；只在 MuJoCo 渲染影像上評估，Isaac 尚未接上這個入口，實體相機尚未驗證。
