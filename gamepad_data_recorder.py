"""
人體工學數據採集工具 - GamepadDataRecorder
============================================
用於測量使用者拇指在 Gamepad 握把上的活動範圍 (Range of Motion)。

功能：
  - 使用 MediaPipe Hands 追蹤拇指指尖 (Landmark 4)
  - 使用 ArUco Marker (4x4, ID: 0) 作為座標原點
  - 將拇指像素座標轉換為相對於 Marker 的局部座標 (毫米)
  - 支援多種錄製模式：自然擺放、舒適畫圓、極限觸及
  - 數據輸出為 CSV 格式

鍵盤控制：
  - 'n': 錄製「自然擺放 (Neutral)」位置
  - 'r': 錄製「舒適畫圓 (Rotation)」軌跡
  - 'm': 錄製「極限觸及 (Max Reach)」邊界
  - 's': 停止錄製 (Standby)
  - 'q': 離開程式

作者：人體工學實驗室
日期：2025-12-24

注意：此版本使用 MediaPipe 0.10.x Task API (HandLandmarker)
"""

import cv2
import numpy as np
import math
import csv
from datetime import datetime
from enum import Enum
from pathlib import Path

# MediaPipe 新版 Task API
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class RecordingState(Enum):
    """錄製狀態列舉"""
    STANDBY = "STANDBY"          # 待機狀態，不錄製
    NEUTRAL = "NEUTRAL"          # 錄製自然擺放位置
    ROTATION = "ROTATION"        # 錄製舒適畫圓軌跡
    MAX_REACH = "MAX_REACH"      # 錄製極限觸及邊界


class GamepadDataRecorder:
    """
    人體工學數據採集器
    
    整合 MediaPipe 手部追蹤與 ArUco Marker 追蹤，
    計算拇指相對於握把 Marker 的局部座標，
    並將數據記錄至 CSV 檔案。
    """
    
    def __init__(self, marker_size_mm: float = 30.0, camera_id: int = 0,
                 model_path: str = "hand_landmarker.task"):
        """
        初始化數據記錄器
        
        參數：
            marker_size_mm: ArUco Marker 的實體邊長（毫米），用於校正
            camera_id: 攝影機 ID（預設為 0）
            model_path: MediaPipe 手部模型路徑
        """
        # ===== 攝影機設定 =====
        self.camera_id = camera_id
        self.frame_width = 1280
        self.frame_height = 720
        
        # ===== 校正參數 =====
        self.marker_size_mm = marker_size_mm
        self.pixels_per_mm = None  # 將在偵測到 Marker 後自動計算
        
        # ===== 狀態機 =====
        self.recording_state = RecordingState.STANDBY
        
        # ===== CSV 記錄器 =====
        self.csv_file = None
        self.csv_writer = None
        self.output_dir = Path("./data")
        
        # ===== 手部偵測結果暫存 =====
        self.detection_result = None
        
        # ===== 初始化追蹤模組 =====
        self._init_mediapipe(model_path)
        self._init_aruco()
        
    def _init_mediapipe(self, model_path: str):
        """
        初始化 MediaPipe HandLandmarker
        使用 LIVE_STREAM 模式進行即時追蹤
        """
        # 確認模型檔案存在
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"找不到手部模型檔案: {model_path}\n"
                "請下載模型: https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            )
        
        # 設定手部偵測器選項
        base_options = python.BaseOptions(model_asset_path=model_path)
        
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
            result_callback=self._on_hand_result
        )
        
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options)
        self.frame_timestamp = 0
        
    def _on_hand_result(self, result, output_image, timestamp_ms):
        """
        手部偵測結果回呼函數 (LIVE_STREAM 模式使用)
        
        參數：
            result: HandLandmarkerResult 物件
            output_image: 輸出影像 (未使用)
            timestamp_ms: 時間戳記
        """
        self.detection_result = result
        
    def _init_aruco(self):
        """初始化 ArUco Marker 偵測器（使用 4x4 字典）"""
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.aruco_detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
        
    def _create_csv_file(self):
        """建立新的 CSV 檔案，檔名包含時間戳記"""
        # 確保輸出目錄存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 產生時間戳記檔名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"gamepad_data_{timestamp}.csv"
        
        # 開啟檔案並建立 CSV 寫入器
        self.csv_file = open(filename, 'w', newline='', encoding='utf-8')
        self.csv_writer = csv.writer(self.csv_file)
        
        # 寫入標題列
        self.csv_writer.writerow(['Timestamp', 'Phase_Label', 'Local_X_mm', 'Local_Y_mm'])
        
        print(f"[INFO] CSV 檔案已建立: {filename}")
        return filename
        
    def _close_csv_file(self):
        """關閉 CSV 檔案"""
        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None
            self.csv_writer = None
            print("[INFO] CSV 檔案已關閉")
            
    def get_thumb_position(self, image, frame_width, frame_height):
        """
        偵測手部並回傳拇指指尖 (Landmark 4) 的像素座標
        
        參數：
            image: BGR 影像
            frame_width: 影像寬度
            frame_height: 影像高度
            
        回傳：
            thumb_pos: numpy array [x, y] 或 None（未偵測到手部）
        """
        # 轉換為 RGB（MediaPipe 需要 RGB 格式）
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 建立 MediaPipe Image 物件
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        
        # 非同步處理
        self.frame_timestamp += 1
        self.hand_landmarker.detect_async(mp_image, self.frame_timestamp)
        
        thumb_pos = None
        
        # 檢查偵測結果
        if self.detection_result is not None and len(self.detection_result.hand_landmarks) > 0:
            # 取得第一隻手的 landmarks
            hand_landmarks = self.detection_result.hand_landmarks[0]
            
            # 繪製手部骨架
            self._draw_hand_landmarks(image, hand_landmarks, frame_width, frame_height)
            
            # 取得拇指指尖 (Landmark 4)
            thumb_landmark = hand_landmarks[4]
            x = int(thumb_landmark.x * frame_width)
            y = int(thumb_landmark.y * frame_height)
            thumb_pos = np.array([x, y])
            
            # 繪製拇指追蹤點（大綠色圓圈）
            cv2.circle(image, (x, y), 10, (0, 255, 0), -1)
            cv2.circle(image, (x, y), 12, (0, 200, 0), 2)  # 外框
                
        return thumb_pos
        
    def _draw_hand_landmarks(self, image, hand_landmarks, width, height):
        """
        繪製手部骨架連線
        
        參數：
            image: BGR 影像
            hand_landmarks: MediaPipe 手部 landmarks
            width: 影像寬度
            height: 影像高度
        """
        # 手指連線定義
        connections = [
            # 拇指
            (0, 1), (1, 2), (2, 3), (3, 4),
            # 食指
            (0, 5), (5, 6), (6, 7), (7, 8),
            # 中指
            (9, 10), (10, 11), (11, 12),
            # 無名指
            (13, 14), (14, 15), (15, 16),
            # 小指
            (0, 17), (17, 18), (18, 19), (19, 20),
            # 手掌橫向
            (5, 9), (9, 13), (13, 17)
        ]
        
        # 繪製連線
        for start_idx, end_idx in connections:
            start = hand_landmarks[start_idx]
            end = hand_landmarks[end_idx]
            pt1 = (int(start.x * width), int(start.y * height))
            pt2 = (int(end.x * width), int(end.y * height))
            cv2.line(image, pt1, pt2, (0, 255, 0), 2)
            
        # 繪製關節點
        for landmark in hand_landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(image, (x, y), 4, (255, 0, 0), -1)
        
    def get_marker_transform(self, image):
        """
        偵測 ArUco Marker (ID: 0) 並計算其變換資訊
        
        參數：
            image: BGR 影像
            
        回傳：
            marker_center: Marker 中心點 numpy array [x, y] 或 None
            marker_angle: Marker 旋轉角度（弧度）
            marker_pixel_width: Marker 在畫面中的像素寬度（用於校正）
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = self.aruco_detector.detectMarkers(gray)
        
        marker_center = None
        marker_angle = 0.0
        marker_pixel_width = 0.0
        
        if ids is not None:
            # 尋找 ID 為 0 的 Marker
            for i, marker_id in enumerate(ids):
                if marker_id[0] == 0:
                    # 取得四個角點 (順序: Top-Left, Top-Right, Bottom-Right, Bottom-Left)
                    c = corners[i][0]
                    
                    # ===== 計算中心點 =====
                    cx = np.mean(c[:, 0])
                    cy = np.mean(c[:, 1])
                    marker_center = np.array([cx, cy])
                    
                    # ===== 計算旋轉角度 =====
                    # 使用 Top-Left 到 Top-Right 的向量作為 X 軸方向
                    dx = c[1][0] - c[0][0]  # Top-Right.x - Top-Left.x
                    dy = c[1][1] - c[0][1]  # Top-Right.y - Top-Left.y
                    marker_angle = math.atan2(dy, dx)  # 弧度
                    
                    # ===== 計算 Marker 像素寬度（用於校正） =====
                    # 使用上邊緣的長度
                    top_edge_length = math.sqrt(dx**2 + dy**2)
                    marker_pixel_width = top_edge_length
                    
                    # ===== 視覺化繪製 =====
                    # 繪製 Marker 邊框
                    cv2.aruco.drawDetectedMarkers(image, corners, ids)
                    
                    # 繪製中心點（紅色）
                    cv2.circle(image, (int(cx), int(cy)), 6, (0, 0, 255), -1)
                    
                    # 繪製局部座標軸
                    self._draw_marker_axes(image, int(cx), int(cy), marker_angle)
                    
                    break  # 找到 ID 0 後就停止
                    
        return marker_center, marker_angle, marker_pixel_width
        
    def _draw_marker_axes(self, image, cx, cy, angle, axis_length=60):
        """
        在 Marker 中心繪製座標軸
        
        參數：
            image: BGR 影像
            cx, cy: Marker 中心座標
            angle: Marker 旋轉角度（弧度）
            axis_length: 座標軸長度（像素）
        """
        # X 軸端點（紅色）
        x_end = (
            int(cx + axis_length * math.cos(angle)),
            int(cy + axis_length * math.sin(angle))
        )
        cv2.line(image, (cx, cy), x_end, (0, 0, 255), 3)
        cv2.putText(image, "X", x_end, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Y 軸端點（綠色，垂直於 X 軸，順時針 90 度）
        y_end = (
            int(cx + axis_length * math.cos(angle - math.pi/2)),
            int(cy + axis_length * math.sin(angle - math.pi/2))
        )
        cv2.line(image, (cx, cy), y_end, (0, 255, 0), 3)
        cv2.putText(image, "Y", y_end, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
    def update_calibration(self, marker_pixel_width):
        """
        更新 pixels_per_mm 校正值
        
        參數：
            marker_pixel_width: Marker 在畫面中的像素寬度
        """
        if marker_pixel_width > 0:
            self.pixels_per_mm = marker_pixel_width / self.marker_size_mm
            
    def transform_to_local_mm(self, thumb_pos, marker_center, marker_angle):
        """
        將拇指的螢幕像素座標轉換為相對於 Marker 的局部座標（毫米）
        
        數學原理：
        1. 平移 (Translation): P_relative = P_thumb - P_marker_center
        2. 旋轉 (Rotation): P_local = R^(-1) * P_relative
           其中 R^(-1) 是逆旋轉矩陣，將座標系對齊至 Marker 的方向
        3. 單位轉換: P_local_mm = P_local_pixels / pixels_per_mm
        
        參數：
            thumb_pos: 拇指像素座標 [x, y]
            marker_center: Marker 中心像素座標 [x, y]
            marker_angle: Marker 旋轉角度（弧度）
            
        回傳：
            local_mm: 局部座標 [x_mm, y_mm] 或 None
        """
        if thumb_pos is None or marker_center is None:
            return None
            
        if self.pixels_per_mm is None or self.pixels_per_mm <= 0:
            return None
            
        # 步驟 1: 平移 - 計算相對向量
        relative_vector = thumb_pos - marker_center
        
        # 步驟 2: 逆旋轉 - 使用 -marker_angle 將座標系轉正
        # 旋轉矩陣：
        # R^(-1) = [[cos(-θ), -sin(-θ)],
        #           [sin(-θ),  cos(-θ)]]
        cos_neg_angle = math.cos(-marker_angle)
        sin_neg_angle = math.sin(-marker_angle)
        
        local_x_pixels = relative_vector[0] * cos_neg_angle - relative_vector[1] * sin_neg_angle
        local_y_pixels = relative_vector[0] * sin_neg_angle + relative_vector[1] * cos_neg_angle
        
        # 步驟 3: 像素轉毫米
        local_x_mm = local_x_pixels / self.pixels_per_mm
        local_y_mm = local_y_pixels / self.pixels_per_mm
        
        return np.array([local_x_mm, local_y_mm])
        
    def handle_keypress(self, key):
        """
        處理鍵盤輸入，切換錄製狀態
        
        參數：
            key: cv2.waitKey 回傳的按鍵碼
            
        回傳：
            should_quit: 是否應該結束程式
        """
        if key == ord('n'):
            # 開始錄製「自然擺放」
            self.recording_state = RecordingState.NEUTRAL
            if self.csv_file is None:
                self._create_csv_file()
            print("[STATE] 錄製模式: NEUTRAL (自然擺放)")
            
        elif key == ord('r'):
            # 開始錄製「舒適畫圓」
            self.recording_state = RecordingState.ROTATION
            if self.csv_file is None:
                self._create_csv_file()
            print("[STATE] 錄製模式: ROTATION (舒適畫圓)")
            
        elif key == ord('m'):
            # 開始錄製「極限觸及」
            self.recording_state = RecordingState.MAX_REACH
            if self.csv_file is None:
                self._create_csv_file()
            print("[STATE] 錄製模式: MAX_REACH (極限觸及)")
            
        elif key == ord('s'):
            # 停止錄製
            self.recording_state = RecordingState.STANDBY
            print("[STATE] 錄製模式: STANDBY (待機)")
            
        elif key == ord('q'):
            # 結束程式
            print("[INFO] 程式準備結束...")
            return True
            
        return False
        
    def record_data(self, local_x_mm, local_y_mm):
        """
        將數據記錄到 CSV 檔案
        
        參數：
            local_x_mm: 局部 X 座標（毫米）
            local_y_mm: 局部 Y 座標（毫米）
        """
        if self.csv_writer is None:
            return
            
        if self.recording_state == RecordingState.STANDBY:
            return  # 待機狀態不記錄
            
        # 產生時間戳記
        timestamp = datetime.now().isoformat(timespec='milliseconds')
        
        # 寫入一列數據
        self.csv_writer.writerow([
            timestamp,
            self.recording_state.value,
            f"{local_x_mm:.2f}",
            f"{local_y_mm:.2f}"
        ])
        
        # 即時刷新（確保數據寫入磁碟）
        self.csv_file.flush()
        
    def draw_visualization(self, image, marker_center, thumb_pos, local_pos_mm):
        """
        繪製視覺化回饋資訊
        
        參數：
            image: BGR 影像
            marker_center: Marker 中心座標
            thumb_pos: 拇指像素座標
            local_pos_mm: 局部座標（毫米）
        """
        h, w = image.shape[:2]
        
        # ===== 繪製狀態列（頂部背景列） =====
        cv2.rectangle(image, (0, 0), (w, 80), (40, 40, 40), -1)
        
        # ===== 顯示錄製狀態 =====
        if self.recording_state == RecordingState.STANDBY:
            state_text = "狀態: STANDBY (待機)"
            state_color = (128, 128, 128)  # 灰色
        else:
            state_text = f"錄製中: {self.recording_state.value}"
            state_color = (0, 0, 255)  # 紅色
            # 錄製中閃爍指示器
            if int(datetime.now().timestamp() * 2) % 2 == 0:
                cv2.circle(image, (w - 30, 40), 12, (0, 0, 255), -1)
                
        cv2.putText(image, state_text, (20, 35), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, state_color, 2)
        
        # ===== 顯示校正資訊 =====
        if self.pixels_per_mm is not None:
            calib_text = f"Cal: {self.pixels_per_mm:.2f} px/mm"
            cv2.putText(image, calib_text, (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # ===== 顯示局部座標 =====
        if local_pos_mm is not None:
            coord_text = f"Local: X={local_pos_mm[0]:+.1f}mm, Y={local_pos_mm[1]:+.1f}mm"
            cv2.putText(image, coord_text, (350, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        else:
            cv2.putText(image, "Local: ---", (350, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 100), 2)
        
        # ===== 繪製 Marker 到拇指的連線（除錯用） =====
        if marker_center is not None and thumb_pos is not None:
            cv2.line(image, 
                     (int(marker_center[0]), int(marker_center[1])),
                     (int(thumb_pos[0]), int(thumb_pos[1])),
                     (0, 255, 255), 2)  # 黃色
                     
        # ===== 顯示偵測狀態提示 =====
        status_y = h - 30
        if marker_center is None:
            cv2.putText(image, "[!] Marker not detected", (20, status_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)
        if thumb_pos is None:
            cv2.putText(image, "[!] Hand not detected", (350, status_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 100, 255), 2)
                        
        # ===== 顯示操作說明（底部） =====
        help_text = "[n]Neutral [r]Rotation [m]MaxReach [s]Stop [q]Quit"
        cv2.putText(image, help_text, (20, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        
    def run(self):
        """
        主程式迴圈
        
        開啟攝影機並持續處理影像，直到使用者按下 'q' 離開。
        """
        # 開啟攝影機
        cap = cv2.VideoCapture(self.camera_id)
        
        if not cap.isOpened():
            print("[ERROR] 無法開啟攝影機！")
            return
            
        # 設定解析度
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        # 啟動訊息
        print("=" * 60)
        print("人體工學數據採集工具 - GamepadDataRecorder")
        print("=" * 60)
        print(f"Marker 尺寸設定: {self.marker_size_mm} mm")
        print("請將印有 ArUco ID 0 的 Marker 貼在握把上。")
        print("")
        print("鍵盤控制說明：")
        print("  [n] 錄製「自然擺放」位置")
        print("  [r] 錄製「舒適畫圓」軌跡")
        print("  [m] 錄製「極限觸及」邊界")
        print("  [s] 停止錄製")
        print("  [q] 離開程式")
        print("=" * 60)
        
        try:
            while cap.isOpened():
                success, image = cap.read()
                if not success:
                    print("[WARN] 無法讀取影像幀")
                    continue
                    
                h, w = image.shape[:2]
                
                # ===== 步驟 1: 偵測 ArUco Marker =====
                marker_center, marker_angle, marker_pixel_width = \
                    self.get_marker_transform(image)
                    
                # 更新校正值
                if marker_pixel_width > 0:
                    self.update_calibration(marker_pixel_width)
                    
                # ===== 步驟 2: 偵測手部 =====
                thumb_pos = self.get_thumb_position(image, w, h)
                
                # ===== 步驟 3: 座標轉換 =====
                local_pos_mm = None
                if marker_center is not None and thumb_pos is not None:
                    local_pos_mm = self.transform_to_local_mm(
                        thumb_pos, marker_center, marker_angle
                    )
                    
                # ===== 步驟 4: 數據記錄（僅在錄製狀態時） =====
                if local_pos_mm is not None:
                    self.record_data(local_pos_mm[0], local_pos_mm[1])
                    
                # ===== 步驟 5: 視覺化繪製 =====
                self.draw_visualization(image, marker_center, thumb_pos, local_pos_mm)
                
                # ===== 顯示影像 =====
                cv2.imshow('Gamepad Ergonomics Data Recorder', image)
                
                # ===== 鍵盤事件處理 =====
                key = cv2.waitKey(1) & 0xFF
                if self.handle_keypress(key):
                    break  # 使用者按下 'q'
                    
        except KeyboardInterrupt:
            print("\n[INFO] 接收到中斷訊號，程式準備結束...")
            
        finally:
            # 清理資源
            self._close_csv_file()
            self.hand_landmarker.close()
            cap.release()
            cv2.destroyAllWindows()
            print("[INFO] 程式已正常結束")


# ==================== 主程式入口 ====================
if __name__ == "__main__":
    # 建立記錄器（Marker 尺寸預設為 30mm，可依實際情況調整）
    recorder = GamepadDataRecorder(marker_size_mm=30.0, camera_id=0)
    recorder.run()
