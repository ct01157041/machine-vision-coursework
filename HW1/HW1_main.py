import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yt_dlp
import os


# =========================
# 下載 YouTube
# =========================
def download_youtube(url, output_name="youtube_video.mp4"):
    print("開始下載 YouTube...")

    ydl_opts = {
        'format': 'mp4',
        'outtmpl': output_name
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    print("下載完成：", output_name)


# =========================
# PyTorch 邊緣 + 疊回
# =========================
def pytorch_edge_overlay(frame, alpha_original=0.8, alpha_edge=0.2):

    img = torch.tensor(frame, dtype=torch.float32) / 255.0
    img = img.permute(2, 0, 1).unsqueeze(0)

    img_gray = img.mean(dim=1, keepdim=True)

    kernel = torch.tensor(
        [[[[-1, -1, -1],
           [-1,  12, -1],
           [-1, -1, -1]]]],
        dtype=torch.float32
    )

    edge = F.conv2d(img_gray, kernel, padding=1)

    edge = edge.squeeze().numpy()
    edge = np.clip(edge * 255.0, 0, 255).astype(np.uint8)

    edge_bgr = cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR)

    overlay = cv2.addWeighted(frame, alpha_original, edge_bgr, alpha_edge, 0)

    return overlay


# =========================
# 處理影片
# =========================
def process_video(input_video, output_prefix, do_blur=True, do_hist=True, do_edge=True, do_torch=True):

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        print(f"錯誤：無法開啟影片 {input_video}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps == 0:
        fps = 30

    print(f"正在處理：{input_video}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    out_blur = None
    out_hist = None
    out_edge = None
    out_torch = None

    if do_blur:
        out_blur = cv2.VideoWriter(f"{output_prefix}_blur.mp4", fourcc, fps, (width, height))

    if do_hist:
        out_hist = cv2.VideoWriter(f"{output_prefix}_hist.mp4", fourcc, fps, (width, height))

    if do_edge:
        out_edge = cv2.VideoWriter(f"{output_prefix}_edge.mp4", fourcc, fps, (width, height))

    if do_torch:
        out_torch = cv2.VideoWriter(f"{output_prefix}_torch.mp4", fourcc, fps, (width, height))

    frame_count = 0
    max_frames = fps * 9

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count >= max_frames:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Blur
        if do_blur:
            blur = cv2.GaussianBlur(frame, (9, 9), 0)
            out_blur.write(blur)

        # Histogram
        if do_hist:
            hist = cv2.equalizeHist(gray)
            hist_bgr = cv2.cvtColor(hist, cv2.COLOR_GRAY2BGR)
            out_hist.write(hist_bgr)

        # Edge
        if do_edge:
            edges = cv2.Canny(gray, 100, 200)
            edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
            out_edge.write(edges_bgr)

        # Torch
        if do_torch:
            torch_img = pytorch_edge_overlay(frame)
            out_torch.write(torch_img)

        frame_count += 1

    cap.release()

    if out_blur: out_blur.release()
    if out_hist: out_hist.release()
    if out_edge: out_edge.release()
    if out_torch: out_torch.release()

    print(f"{input_video} 完成")


# =========================
# 主程式
# =========================
def main():

    youtube_url = "https://www.youtube.com/watch?v=lLY46UGteJ0"

    # 如果沒下載才下載（避免你一直重抓）
    if not os.path.exists("youtube_video.mp4"):
        download_youtube(youtube_url)

    # 本地影片
    process_video(
        input_video="homework_1_test_video.mp4",
        output_prefix="local",
        do_blur=True,
        do_hist=False,
        do_edge=True,
        do_torch=False
    )

    # YouTube影片
    process_video(
        input_video="youtube_video.mp4",
        output_prefix="youtube",
        do_blur=False,
        do_hist=True,
        do_edge=False,
        do_torch=True
    )

    print("全部完成")


if __name__ == "__main__":
    main()