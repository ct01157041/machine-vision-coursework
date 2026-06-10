"""
hw3_ar.py
讀取 ArUco_marker.mp4，偵測六個 ArUco marker（DICT_7X7_50，ID 1~6），
在每個 marker 上用透視變換（Homography）疊加不同的彩色動態影像（AR 效果）。
因資料夾無外部素材影片，每個 marker 疊加不同彩色動態漸層。
- 輸入：ArUco_marker.mp4、calibration.npz
- 輸出：ar_output.mp4
"""

import cv2
import cv2.aruco as aruco
import numpy as np
import os

# ── 路徑設定 ───────────────────────────────────────────────
VIDEO_IN   = 'ArUco_marker.mp4'
CALIB_FILE = 'calibration.npz'
VIDEO_OUT  = 'ar_output.mp4'

# ── ArUco 參數 ─────────────────────────────────────────────
MARKER_SIZE = 6.0   # 實際 marker 邊長（公分）

# 每個 marker ID 對應的 AR 覆蓋主色（BGR）
# ID 1~6 分別對應：紅、橙、綠、藍、紫、青
MARKER_COLORS = {
    1: (0,   0,   220),   # 紅
    2: (0,   140, 255),   # 橙
    3: (0,   200,  60),   # 綠
    4: (220,  80,   0),   # 藍
    5: (160,   0, 180),   # 紫
    6: (200, 180,   0),   # 青
}

# 每個 marker ID 對應的文字標籤
MARKER_LABELS = {
    1: 'Marker #1',
    2: 'Marker #2',
    3: 'Marker #3',
    4: 'Marker #4',
    5: 'Marker #5',
    6: 'Marker #6',
}

# AR 覆蓋圖的像素大小
AR_SIZE = 200


def make_ar_overlay(marker_id: int, frame_idx: int, size: int = AR_SIZE) -> np.ndarray:
    """
    根據 marker ID 與目前幀號，產生一張動態彩色 AR 覆蓋影像。
    使用 NumPy 向量化運算（避免 Python 雙層迴圈，速度提升約 100 倍）。
    """
    color_bgr = np.array(MARKER_COLORS.get(marker_id, (128, 128, 128)), dtype=np.float32)

    # 動態旋轉角度（依幀號製造動畫效果）
    t = (frame_idx * 3) % 360

    # 建立像素網格座標（向量化）
    cx = cy = size // 2
    ys, xs = np.mgrid[0:size, 0:size]
    dx = (xs - cx).astype(np.float32)
    dy = (ys - cy).astype(np.float32)

    # 計算極座標：距離與方位角
    dist  = np.sqrt(dx**2 + dy**2) / (size / 2.0)
    angle = (np.degrees(np.arctan2(dy, dx)) + t) % 360.0

    # 亮度漸層（中心亮、邊緣暗）與旋轉混合係數
    bright = np.clip(1.0 - dist * 0.5, 0.0, 1.0)
    blend  = (np.sin(np.radians(angle)) + 1.0) / 2.0

    # 向量化計算每像素顏色（H×W×3）
    factor  = (bright * (0.5 + 0.5 * blend))[..., None]
    extra   = (60.0 * blend * bright)[..., None]
    overlay = np.clip(color_bgr * factor + extra, 0, 255).astype(np.uint8)

    # 畫外框（比主色亮一些）
    border_color = tuple(int(min(255, c + 80)) for c in MARKER_COLORS.get(marker_id, (128, 128, 128)))
    cv2.rectangle(overlay, (2, 2), (size - 3, size - 3), border_color, 3)

    # 標示 Marker 文字
    label = MARKER_LABELS.get(marker_id, f'ID {marker_id}')
    cv2.putText(overlay, label,
                (10, size // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, f'ID: {marker_id}',
                (10, size // 2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return overlay


def warp_overlay_onto_marker(frame: np.ndarray,
                              overlay: np.ndarray,
                              corners: np.ndarray) -> np.ndarray:
    """
    將 overlay 圖透過透視變換（Homography）貼到 marker 四個角點所定義的區域上。
    corners 形狀為 (4, 2)，順序：左上、右上、右下、左下（ArUco 標準順序）。
    """
    h, w = overlay.shape[:2]
    # 來源點：overlay 四角（依 ArUco corners 的角點順序）
    src_pts = np.array([
        [0,     0    ],
        [w - 1, 0    ],
        [w - 1, h - 1],
        [0,     h - 1]
    ], dtype=np.float32)

    # 目標點：偵測到的 marker 四角
    dst_pts = corners.astype(np.float32)

    # 計算透視變換矩陣（4對點 → Homography）
    H, _ = cv2.findHomography(src_pts, dst_pts)
    if H is None:
        return frame

    # 透視扭曲 overlay 到 frame 大小
    fh, fw = frame.shape[:2]
    warped = cv2.warpPerspective(overlay, H, (fw, fh))

    # 建立 marker 區域遮罩
    mask = np.zeros((fh, fw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)

    # 只在遮罩區域內用 warped 覆蓋 frame
    mask_3ch = cv2.merge([mask, mask, mask])
    result = np.where(mask_3ch > 0, warped, frame)
    return result


def main():
    # 開啟輸入影片
    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        print(f'[錯誤] 無法開啟影片：{VIDEO_IN}')
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps     = cap.get(cv2.CAP_PROP_FPS)
    frame_w = orig_w // 2
    frame_h = orig_h // 2
    print(f'影片解析度：{orig_w}x{orig_h}，處理解析度：{frame_w}x{frame_h}')
    print(f'FPS：{fps:.2f}，總幀數：{total_frames}')

    # 載入相機校正參數
    if os.path.exists(CALIB_FILE):
        data = np.load(CALIB_FILE)
        camera_matrix = data['camera_matrix']
        dist_coeffs   = data['dist_coeffs']
        print(f'已載入校正參數：{CALIB_FILE}')
        print('Camera Matrix:')
        print(camera_matrix)
    else:
        print(f'[警告] 找不到 {CALIB_FILE}，使用預估內參矩陣（請先執行 hw3_calibration.py）')
        camera_matrix = np.array([
            [frame_w * 0.8, 0.,            frame_w / 2.],
            [0.,            frame_w * 0.8, frame_h / 2.],
            [0.,            0.,            1.           ]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    # 建立 ArUco 偵測器（DICT_7X7_50）
    aruco_dict   = aruco.getPredefinedDictionary(aruco.DICT_7X7_50)
    aruco_params = aruco.DetectorParameters()
    aruco_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector = aruco.ArucoDetector(aruco_dict, aruco_params)

    # 建立輸出影片寫入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (frame_w, frame_h))

    frame_idx    = 0
    detected_ids = set()
    print('\n開始處理 AR 效果...')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        # 縮小畫面
        frame = cv2.resize(frame, (frame_w, frame_h))

        # 偵測 ArUco marker
        corners_list, ids, rejected = detector.detectMarkers(frame)

        if ids is not None and len(ids) > 0:
            # 在每個偵測到的 marker 上疊加 AR 效果
            for i, marker_id in enumerate(ids.flatten()):
                marker_id = int(marker_id)
                detected_ids.add(marker_id)

                # 取得該 marker 的四個角點（shape: (4, 2)）
                corners = corners_list[i][0]

                # 產生動態 AR 覆蓋影像
                overlay = make_ar_overlay(marker_id, frame_idx)

                # 透視貼圖（Homography warp）
                frame = warp_overlay_onto_marker(frame, overlay, corners)

            # 繪製偵測到的 marker 外框與 ID
            aruco.drawDetectedMarkers(frame, corners_list, ids)

        # 顯示幀號與偵測資訊
        cv2.putText(frame, f'Frame: {frame_idx}/{total_frames}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2, cv2.LINE_AA)
        detected_str = 'IDs: ' + str(sorted(detected_ids)) if detected_ids else 'No markers'
        cv2.putText(frame, detected_str,
                    (10, 62), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 200, 255), 2, cv2.LINE_AA)

        writer.write(frame)

        if frame_idx % 50 == 0:
            print(f'  {frame_idx}/{total_frames} 幀，本幀偵測：{ids.flatten().tolist() if ids is not None else []}，累計：{sorted(detected_ids)}')

    cap.release()
    writer.release()
    print(f'\n全部偵測到的 Marker IDs：{sorted(detected_ids)}')
    print(f'AR 輸出影片已儲存至：{VIDEO_OUT}')


if __name__ == '__main__':
    main()
