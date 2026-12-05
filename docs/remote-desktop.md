# VS Code Remote：用瀏覽器操作 Isaac 與 MuJoCo

這份文件給透過 VS Code Remote（SSH）連到模擬主機、需要看到模擬器視窗的人，說明怎麼啟動瀏覽器遠端桌面、連線、停止，以及連線的存取範圍。

Isaac 和 MuJoCo 都是桌面程式，VS Code Remote 的終端機本身不會傳回視窗。這個入口建立一個獨立的 Xvfb／Openbox 桌面，以 [x11vnc](https://github.com/LibVNC/x11vnc) 與 [noVNC](https://github.com/novnc/noVNC) 把畫面和鍵盤滑鼠輸入傳到瀏覽器；Isaac 仍在原本的 NVIDIA GPU 容器裡執行。

## 啟動 Isaac

在 VS Code 的遠端終端機，於 repo 根目錄執行：

```bash
docker/isaac/remote.sh run
```

預設啟動 `lab_20261120` 場景、粉紅托盤隨機積木，以及 global＋wrist 的即時頂點預覽。第一次沒有桌面映像時，會先建置包含 Ubuntu、Xvfb、Openbox、noVNC 的小型映像。需要 Docker 與既有的 Isaac 資產。

1. 開啟 VS Code 的 **Ports／連接埠** 面板。
2. 選 **Forward a Port／轉發連接埠**，輸入 `6080`。
3. 在該列選 **Open in Browser／在瀏覽器開啟**，網址後接 `/vnc.html?autoconnect=1&resize=scale`。
4. 若本機轉發到的也是 `6080`，直接開 `http://localhost:6080/vnc.html?autoconnect=1&resize=scale`。
5. 點一下 Isaac 畫面讓它取得焦點，再使用面板列出的按鍵：W/S、A/D、E/Q 移動，O/C 開合夾爪，R 重設。建議用外部瀏覽器，避免 VS Code 編輯器攔截按鍵。

VS Code 若配了另一個本機 port，以 Ports 面板顯示的轉發位址為準。畫面上可以同時看到 Isaac 的相機 viewport，以及兩個分別標示 global／wrist 的 `Block perception` 視窗。

### 自訂啟動

```bash
docker/isaac/remote.sh run /isaac-sim/python.sh scripts/isaac_ee_teleop.py \
  --scene configs/scenes/lab_20261120.yaml --random-blocks --random-seed 8 \
  --live-perception --perception-camera global
```

`run` 會準備 DISPLAY、Xauthority 和共用的 X11 socket，再呼叫原本的 `docker/isaac/run.sh`；不改主機桌面，也不改主機 X server 的權限。已經有 `ars-isaac` 容器在跑時，先在它的終端機按 Ctrl+C 停止，再執行這個命令：已啟動、沒有掛載這個 X11 的程序無法搬到這個桌面。

其他子命令：`docker/isaac/remote.sh up` 只開桌面；`status` 查看狀態；`logs` 查看桌面服務的日誌。模擬器的日誌仍在啟動它的終端機。

## 在同一個瀏覽器桌面啟動 MuJoCo

MuJoCo 在主機上執行，使用獨立的 Python venv，不裝進 Isaac 容器或實機環境。第一次先建立環境並取得 SO-101 模型：

```bash
python3 -m venv .venv-mujoco
.venv-mujoco/bin/pip install -r requirements-mujoco.txt
tools/fetch_mujoco_assets.sh   # Menagerie 預設放在 ~/ref/mujoco_menagerie，可用 MENAGERIE_DIR 改
```

`tools/mujoco_remote.sh` 沿用 `ars-isaac-desktop` 桌面：從桌面容器把 Xauthority 複製到只有使用者可讀的暫存檔，再連到主機的 `:99` X socket。不帶參數時啟動 `lab_20261120`、隨機積木、雙相機即時感知，最新結果寫到 `outputs/perception-live/latest.json`：

```bash
tools/mujoco_remote.sh
```

也可以指定場景與相機模式，例如：

```bash
tools/mujoco_remote.sh --scene configs/scenes/lab_20261120.yaml --live-perception \
  --perception-camera wrist --perception-json outputs/perception-live/wrist.json
```

第一個參數是下列模式時，改跑對應的感知工具（開一個視窗跑一場）：

| 模式 | 執行 |
|---|---|
| `--locate` | `tools/locate_target_color.py`：指定顏色定位，見 [perception.md](perception.md#指定顏色定位global-粗找wrist-精修) |
| `--explore-wrist` | `tools/search_target_color.py`：只用影像、有次數上限的指定顏色搜尋 |
| `--full-scan` | `tools/evaluate_perception_exploration.py`：wrist 固定視角與控制器驅動多視角的對照評估 |

缺 SO-101 資產時，工具會列出要執行的 Menagerie 取得命令。這個啟動器不啟動、不重建也不停止 Isaac 容器。

## 停止

先在執行 `remote.sh run` 的終端機按 Ctrl+C 停止 Isaac，再執行：

```bash
docker/isaac/remote.sh down
```

`down` 只刪除桌面容器，不會停止 Isaac；關閉瀏覽器也不會停止模擬器。

## 連線範圍

- 瀏覽器端只發布到遠端主機的 `127.0.0.1:6080`，經 VS Code 的 SSH tunnel 連入；VNC 的 5900 不對外發布。
- 這個端點有完整的鍵盤滑鼠控制，所以維持在 VS Code 轉發的私人範圍。VNC 沒有密碼，和同主機 localhost 的其他服務一樣，主機上的本地使用者都能連入。
- `ISAAC_DESKTOP_PORT` 可改主機 port；改了之後 VS Code 也要轉發相同的值。
- `ISAAC_DESKTOP_DIR`（預設 `$HOME/docker/ars-isaac-desktop`）保存專用的 X11 socket 與授權檔。
- 桌面映像內的 `NVIDIA_VISIBLE_DEVICES=void` 不影響獨立 Isaac 容器的 `--gpus all`。
