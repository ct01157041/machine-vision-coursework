"""
hw3_bonus_generate_marker.py
【Bonus】自行產生 ArUco Marker 影像並儲存
- 使用 DICT_7X7_50 字典，產生 ID 1~6 的 marker（與作業影片一致）
- 同時示範如何產生 ChArUco Board
- 輸出：markers/ 資料夾下的 PNG 圖片
"""

import cv2
import cv2.aruco as aruco
import numpy as np
import os

# ── 輸出設定 ───────────────────────────────────────────────
OUTPUT_DIR   = 'markers'            # 儲存資料夾
MARKER_IDS   = list(range(0, 7))    # 產生 ID 0~6
MARKER_PX    = 300                  # 每張 marker 的像素大小
BORDER_BITS  = 1                    # 邊框寬度（格數）

# ChArUco Board 規格（同校正時使用）
GRID_X      = 5
GRID_Y      = 7
SQUARE_SIZE = 4.0    # cm
MARKER_SIZE = 2.0    # cm


def generate_aruco_markers():
    """產生 DICT_7X7_50 的 ArUco Marker 影像（ID 0~6）"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_7X7_50)

    print('產生 ArUco Marker（DICT_7X7_50）...')
    for marker_id in MARKER_IDS:
        # 產生 marker 影像（尺寸 MARKER_PX × MARKER_PX）
        marker_img = aruco.generateImageMarker(aruco_dict, marker_id, MARKER_PX, borderBits=BORDER_BITS)

        # 轉成 BGR 三通道（方便加標籤）
        marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

        # 在下方加白色標籤區
        label_h = 40
        label_area = np.ones((label_h, MARKER_PX, 3), dtype=np.uint8) * 255
        cv2.putText(label_area,
                    f'DICT_7X7_50  ID={marker_id}',
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 1, cv2.LINE_AA)

        # 組合 marker + 標籤
        combined = np.vstack([marker_bgr, label_area])

        # 儲存
        save_path = os.path.join(OUTPUT_DIR, f'aruco_7x7_50_id{marker_id:02d}.png')
        cv2.imwrite(save_path, combined)
        print(f'  儲存：{save_path}')

    print(f'共產生 {len(MARKER_IDS)} 張 ArUco Marker')


def generate_charuco_board():
    """產生 5×7 ChArUco Board 影像（同校正時使用的 board）"""
    aruco_dict    = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
    charuco_board = aruco.CharucoBoard((GRID_X, GRID_Y), SQUARE_SIZE, MARKER_SIZE, aruco_dict)

    # 每格 100 像素
    board_img = charuco_board.generateImage((GRID_X * 100, GRID_Y * 100), marginSize=10, borderBits=1)

    save_path = os.path.join(OUTPUT_DIR, 'charuco_board_5x7_6x6_250.png')
    cv2.imwrite(save_path, board_img)
    print(f'\n產生 ChArUco Board：{save_path}')
    print(f'  規格：{GRID_X}x{GRID_Y} 格，每格 {SQUARE_SIZE}cm，Marker {MARKER_SIZE}cm，DICT_6X6_250')


def generate_aruco_sheet():
    """將 ID 1~6 的 marker 排成一張 2×3 的拼版（模擬作業影片版面）"""
    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_7X7_50)
    cell_size  = 200    # 每格大小
    pad        = 20     # 格間距
    rows, cols = 3, 2   # 3 列 2 行

    sheet_h = rows * cell_size + (rows + 1) * pad
    sheet_w = cols * cell_size + (cols + 1) * pad
    sheet   = np.ones((sheet_h, sheet_w, 3), dtype=np.uint8) * 240  # 淺灰背景

    marker_ids_ordered = [1, 2, 3, 4, 5, 6]  # 與影片中順序對應
    idx = 0
    for row in range(rows):
        for col in range(cols):
            if idx >= len(marker_ids_ordered):
                break
            marker_id = marker_ids_ordered[idx]
            marker_img = aruco.generateImageMarker(aruco_dict, marker_id, cell_size, borderBits=1)
            marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

            # 在左上角標示 ID
            cv2.putText(marker_bgr, str(marker_id),
                        (5, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (50, 50, 200), 2)

            y0 = pad + row * (cell_size + pad)
            x0 = pad + col * (cell_size + pad)
            sheet[y0:y0 + cell_size, x0:x0 + cell_size] = marker_bgr
            idx += 1

    save_path = os.path.join(OUTPUT_DIR, 'aruco_sheet_id1to6.png')
    cv2.imwrite(save_path, sheet)
    print(f'產生 ArUco 拼版（ID 1~6）：{save_path}')


def main():
    print('=' * 50)
    print('【Bonus】ArUco & ChArUco Marker 產生程式')
    print('=' * 50)

    # 1. 產生單張 ArUco Marker（ID 0~6）
    generate_aruco_markers()

    # 2. 產生 ChArUco Board
    generate_charuco_board()

    # 3. 產生 2×3 拼版
    generate_aruco_sheet()

    print('\n所有 marker 已儲存至 markers/ 資料夾')
    print('=' * 50)


if __name__ == '__main__':
    main()
