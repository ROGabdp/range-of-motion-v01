# 人體工學數據採集工具 - Range of Motion v01

測量使用者拇指在 Gamepad 握把上的活動範圍 (Range of Motion) 的電腦視覺工具。

---

## 功能特色

| 功能 | 說明 |
|------|------|
| 手部追蹤 | MediaPipe HandLandmarker 追蹤拇指指尖 (Landmark 4) |
| Marker 追蹤 | ArUco 4x4 字典, ID: 0 作為座標原點 |
| 座標轉換 | `P_local = R^(-1) × (P_thumb - P_marker)`，輸出單位為 mm |
| 狀態機控制 | n/r/m/s/q 鍵盤控制不同錄製模式 |
| 數據記錄 | CSV 格式：`Timestamp, Phase_Label, Local_X_mm, Local_Y_mm` |
| 視覺化 | 座標軸、追蹤點、除錯連線、即時數值顯示 |

---

## 系統需求

- Python 3.10+
- Webcam
- ArUco Marker (4x4 字典, ID: 0)

### 依賴套件

```
opencv-python >= 4.12.0
mediapipe >= 0.10.31
numpy >= 2.0
```

安裝指令：
```bash
pip install opencv-python mediapipe numpy
```

---

## 檔案結構

```
range-of-motion-v01/
├── gamepad_data_recorder.py   # 主程式
├── hand_landmarker.task       # MediaPipe 手部模型 (7.8MB)
├── README.md                  # 本文件
└── data/                      # 數據輸出目錄 (自動建立)
    └── gamepad_data_*.csv
```

---

## 使用方式

### 執行程式

```powershell
cd d:\000-github-repositories\range-of-motion-v01
python gamepad_data_recorder.py
```

### 鍵盤控制

| 按鍵 | 功能 | 狀態 |
|------|------|------|
| `n` | 錄製自然擺放位置 | NEUTRAL |
| `r` | 錄製舒適畫圓軌跡 | ROTATION |
| `m` | 錄製極限觸及邊界 | MAX_REACH |
| `s` | 停止錄製 | STANDBY |
| `q` | 離開程式 | - |

### 調整 Marker 尺寸

若 ArUco Marker 實體尺寸非 30mm，請修改 `gamepad_data_recorder.py` 第 519 行：

```python
recorder = GamepadDataRecorder(marker_size_mm=40.0)  # 改為實際尺寸
```

---

## 座標轉換原理

### 數學公式

1. **平移** (Translation): `P_relative = P_thumb - P_marker_center`
2. **逆旋轉** (Rotation): `P_local = R^(-1) × P_relative`
3. **單位轉換**: `P_local_mm = P_local_pixels / pixels_per_mm`

### 旋轉矩陣

```
R^(-1) = [[cos(-θ), -sin(-θ)],
          [sin(-θ),  cos(-θ)]]
```

其中 θ 為 ArUco Marker 的旋轉角度。

### 校正原理

- 程式自動偵測 Marker 在畫面中的像素寬度
- 根據已知的實體尺寸計算 `pixels_per_mm`
- 所有輸出座標自動轉換為毫米 (mm)

---

## 輸出格式

### CSV 檔案

- 檔名格式：`gamepad_data_YYYYMMDD_HHMMSS.csv`
- 儲存位置：`./data/`

```csv
Timestamp,Phase_Label,Local_X_mm,Local_Y_mm
2025-12-25T10:30:00.123,NEUTRAL,15.24,-8.72
2025-12-25T10:30:00.156,NEUTRAL,15.31,-8.65
2025-12-25T10:30:05.789,ROTATION,22.45,12.33
```

---

## 技術細節

### MediaPipe 版本相容性

本專案使用 **MediaPipe 0.10.x Task API** (HandLandmarker)，而非舊版 `mp.solutions.hands`。

- 模型檔案：`hand_landmarker.task`
- 執行模式：`LIVE_STREAM` 即時追蹤

### ArUco Marker

- 字典：`DICT_4X4_50`
- 追蹤 ID：`0`
- 角點順序：Top-Left → Top-Right → Bottom-Right → Bottom-Left

---

## 開發進度

### 已完成 ✓

- [x] 核心類別 `GamepadDataRecorder` 實作
- [x] MediaPipe HandLandmarker 整合 (Task API)
- [x] ArUco Marker 偵測與追蹤
- [x] 座標轉換數學 (平移 + 逆旋轉)
- [x] 自動校正 pixels_per_mm
- [x] 狀態機與鍵盤控制
- [x] CSV 數據記錄
- [x] 視覺化回饋

### 待測試

- [ ] 實體 Webcam + ArUco Marker 測試
- [ ] 多種 Marker 尺寸校正驗證
- [ ] 長時間錄製穩定性

---

## 授權

本專案為人體工學研究用途開發。

---

*最後更新：2025-12-25*
