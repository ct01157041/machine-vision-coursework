"""
hw3_calibration.py
使用 ChArUco Board 影片進行相機校正（Camera Calibration）
- 輸入：ChArUco_board.mp4
- 輸出：calibration.npz（包含 camera_matrix 和 dist_coeffs）
- ChArUco Board 規格：5×7 格，每格 4cm，ArUco marker 為 2cm（DICT_6X6_250）
"""

import cv2
import cv2.aruco as aruco
import numpy as np

# ── 影片路徑設定 ──────────────────────────────────────────
VIDEO_PATH  = 'ChArUco_board.mp4'
OUTPUT_PATH = 'calibration.npz'

# ── ChArUco Board 規格（與錄影時使用的 board 一致）────────
GRID_X      = 5          # 水平方向格數
GRID_Y      = 7          # 垂直方向格數
SQUARE_SIZE = 4.0        # 每格邊長（公分）
MARKER_SIZE = 2.0        # ArUco marker 邊長（公分）= squareSize / 2

# 每隔幾幀取樣一次，避免連續幀高度相關性
SAMPLE_INTERVAL = 30     # 每 30 幀取一次

# ─────────────────────────────────────────────────────────
def main():
    # 開啟影片
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f'[錯誤] 無法開啟影片：{VIDEO_PATH}')
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # 縮小至一半以加快運算
    frame_w = orig_w // 2
    frame_h = orig_h // 2
    print(f'影片解析度：{orig_w}x{orig_h}，處理解析度：{frame_w}x{frame_h}，共 {total_frames} 幀')

    # 建立 ArUco 字典與 ChArUco board
    aruco_dict    = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
    charuco_board = aruco.CharucoBoard((GRID_X, GRID_Y), SQUARE_SIZE, MARKER_SIZE, aruco_dict)

    # ArUco 偵測參數（角點精細化）
    aruco_params = aruco.DetectorParameters()
    aruco_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX

    # ChArUco 偵測器的初始猜測內參矩陣
    camera_matrix_init = np.array([
        [frame_w / 2., 0.,           frame_w / 2.],
        [0.,           frame_w / 2., frame_h / 2.],
        [0.,           0.,           1.           ]
    ], dtype=np.float64)
    dist_coeffs_init = np.zeros((5, 1), dtype=np.float64)

    # 建立 ChArUco 偵測器（帶初始內參，有助於提升角點精度）
    charuco_params = aruco.CharucoParameters()
    charuco_params.tryRefineMarkers = True
    charuco_params.cameraMatrix    = camera_matrix_init
    charuco_params.distCoeffs      = dist_coeffs_init
    charuco_detector = aruco.CharucoDetector(charuco_board, charuco_params, aruco_params)

    # 收集各幀的 3D 物體點與 2D 影像點
    obj_points_list = []
    img_points_list = []
    used_frames     = 0
    frame_id        = 0

    print('開始擷取校正資料...')
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        # 縮小畫面
        frame = cv2.resize(frame, (frame_w, frame_h))

        # 每隔 SAMPLE_INTERVAL 幀取一次
        if frame_id % SAMPLE_INTERVAL != 0:
            continue

        # 偵測 ChArUco 角點
        charuco_corners, charuco_ids, _, _ = charuco_detector.detectBoard(frame)

        # 需要至少 6 個角點才能做有效校正
        if charuco_corners is not None and charuco_ids is not None and len(charuco_ids) >= 6:
            obj_pts, img_pts = charuco_board.matchImagePoints(charuco_corners, charuco_ids)
            if obj_pts is not None and obj_pts.shape[0] >= 6:
                obj_points_list.append(obj_pts)
                img_points_list.append(img_pts)
                used_frames += 1
                print(f'  幀 {frame_id:4d}：收集到 {len(charuco_ids)} 個角點（累計 {used_frames} 幀）')

    cap.release()

    if used_frames < 5:
        print(f'[錯誤] 有效校正幀數不足（{used_frames} 幀），無法進行校正。')
        return

    print(f'\n共使用 {used_frames} 幀進行校正，開始執行 calibrateCamera...')

    # 執行相機校正
    ret_rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points_list,
        img_points_list,
        (frame_w, frame_h),
        camera_matrix_init.copy(),
        dist_coeffs_init.copy(),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS
    )

    # 顯示校正結果
    print('\n' + '=' * 50)
    print('【相機校正結果】')
    print('=' * 50)
    print(f'重投影誤差（RMS）：{ret_rms:.4f} 像素')
    print('\nCamera Matrix（相機內參矩陣）：')
    print(camera_matrix)
    print(f'\n  焦距 fx = {camera_matrix[0,0]:.2f} px')
    print(f'  焦距 fy = {camera_matrix[1,1]:.2f} px')
    print(f'  主點 cx = {camera_matrix[0,2]:.2f} px')
    print(f'  主點 cy = {camera_matrix[1,2]:.2f} px')
    print('\nDistortion Coefficients（畸變係數）[k1, k2, p1, p2, k3]：')
    print(dist_coeffs.T)

    # 儲存校正結果
    np.savez(OUTPUT_PATH,
             camera_matrix=camera_matrix,
             dist_coeffs=dist_coeffs,
             rms=ret_rms,
             frame_size=np.array([frame_w, frame_h]))
    print(f'\n校正結果已儲存至 {OUTPUT_PATH}')
    print('=' * 50)


if __name__ == '__main__':
    main()
