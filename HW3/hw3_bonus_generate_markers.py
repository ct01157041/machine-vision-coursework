"""
HW3 - Task 3 (Bonus): 自訂 ArUco Marker 產生器
使用 DICT_7X7_50 字典，產生 ID 1~6 的 ArUco marker 圖片
輸出至 custom_markers/ 資料夾
"""

import cv2
import cv2.aruco as aruco
import numpy as np
import os

OUTPUT_DIR   = "custom_markers"
ARUCO_DICT   = aruco.DICT_7X7_50
MARKER_IDS   = list(range(1, 7))
MARKER_SIZE  = 400   # 像素
BORDER_BITS  = 1     # 外框格數（黑色邊框寬度）

os.makedirs(OUTPUT_DIR, exist_ok=True)
aruco_dict = aruco.getPredefinedDictionary(ARUCO_DICT)

print(f"使用字典：DICT_7X7_50，產生 ID {MARKER_IDS}")

# 逐一產生並儲存
for marker_id in MARKER_IDS:
    img = np.zeros((MARKER_SIZE, MARKER_SIZE), dtype=np.uint8)
    img = aruco.generateImageMarker(aruco_dict, marker_id, MARKER_SIZE, img, BORDER_BITS)

    # 加白色邊距（印出時識別用）
    padded = cv2.copyMakeBorder(img, 40, 40, 40, 40,
                                 cv2.BORDER_CONSTANT, value=255)
    color = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    cv2.putText(color, f"DICT_7X7_50  ID={marker_id}",
                (10, color.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    path = os.path.join(OUTPUT_DIR, f"marker_id{marker_id}.png")
    cv2.imwrite(path, color)
    print(f"  已儲存：{path}")

# 產生 2×3 排版總覽圖
cols, rows = 3, 2
cell = MARKER_SIZE + 80 + 30
sheet = np.ones((rows * cell, cols * cell, 3), dtype=np.uint8) * 255

for i, marker_id in enumerate(MARKER_IDS):
    r, c = divmod(i, cols)
    img = np.zeros((MARKER_SIZE, MARKER_SIZE), dtype=np.uint8)
    img = aruco.generateImageMarker(aruco_dict, marker_id, MARKER_SIZE, img, BORDER_BITS)
    padded = cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    color = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    cv2.putText(color, f"ID={marker_id}",
                (10, color.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    y1 = r * cell + 15
    x1 = c * cell + 15
    h, w = color.shape[:2]
    sheet[y1:y1+h, x1:x1+w] = color

sheet_path = os.path.join(OUTPUT_DIR, "all_markers_sheet.png")
cv2.imwrite(sheet_path, sheet)
print(f"\n總覽圖已儲存：{sheet_path}")
print("完成！")
