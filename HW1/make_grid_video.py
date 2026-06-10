from moviepy import (
    VideoFileClip,
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    clips_array,
)
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import pyttsx3
import os
import math


# =========================
# 可調參數
# =========================
TARGET_SIZE = (640, 360)   # 每格影片大小
FPS = 30
VOICE_FILE = "voice.wav"
OUTPUT_FILE = "final_demo.mp4"

VIDEO_FILES = [
    ("homework_1_test_video.mp4", "Original"),
    ("local_blur.mp4", "Gaussian Blur"),
    ("local_edge.mp4", "Canny Edge"),
    ("youtube_video.mp4", "YouTube Original"),
    ("youtube_hist.mp4", "Histogram Equalization"),
    ("youtube_torch.mp4", "PyTorch Edge Overlay"),
]

NARRATION_TEXTS = [
    "This demo shows six video panels with different image processing operations.",
    "The top row contains the original video, Gaussian blur, and Canny edge detection.",
    "The original video serves as a reference for comparison.",
    "Gaussian blur smooths the image, reducing noise but making it appear blurred.",
    "Canny edge detection extracts object boundaries and highlights edges.",
    "The bottom row contains the YouTube video, histogram equalization, and PyTorch edge overlay.",
    "The YouTube video is used as a real-world input example.",
    "Histogram equalization enhances contrast and reveals more details.",
    "PyTorch edge overlay emphasizes edges while preserving the original structure.",
    "These operations demonstrate smoothing, contrast enhancement, and edge extraction.",
    "This completes the homework demonstration."
]

VOICE_TEXT = (
    "This demo shows six video panels with different image processing operations. "
    "The top row contains the original video, Gaussian blur, and Canny edge detection. "
    "The original video serves as a reference for comparison. "
    "Gaussian blur is applied to smooth the image, which reduces noise but makes the image appear more blurred. "
    "Canny edge detection extracts object boundaries, highlighting edges while removing most texture details. "
    "The bottom row contains the YouTube source video, histogram equalization, and PyTorch edge overlay. "
    "The YouTube video is used as an additional real-world input. "
    "Histogram equalization enhances image contrast, making details more visible. "
    "The PyTorch edge overlay uses convolution filtering to emphasize edges while preserving the original structure. "
    "These operations demonstrate smoothing, contrast enhancement, edge extraction, and convolution based filtering effects. "
    "This completes the homework demonstration."
)

def build_narration_segments(text_list, total_duration, gap=0.15):
    """
    根據每段文字長度，依比例分配字幕顯示時間
    total_duration: 旁白總長度
    gap: 每段字幕之間留一點小空隙，避免切得太硬
    """
    weights = [len(t) for t in text_list]
    total_weight = sum(weights)

    segments = []
    current_time = 0.0

    for i, text in enumerate(text_list):
        portion = weights[i] / total_weight
        seg_duration = total_duration * portion

        start = current_time
        end = current_time + seg_duration

        # 留一點空隙，但避免 end <= start
        adjusted_end = max(start + 0.3, end - gap)

        segments.append((start, adjusted_end, text))
        current_time = end

    return segments
# =========================
# 找字型
# =========================
def get_font(font_size=32):
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\Arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, font_size)
    return ImageFont.load_default()


# =========================
# 產生文字框圖片
# =========================
def make_text_box(
    text,
    width,
    height,
    font_size=32,
    text_color=(255, 255, 255, 255),
    bg_color=(0, 0, 0, 170),
):
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font = get_font(font_size)

    draw.rounded_rectangle(
        [(0, 0), (width - 1, height - 1)],
        radius=18,
        fill=bg_color
    )

    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=6)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    x = (width - text_w) // 2
    y = (height - text_h) // 2

    draw.multiline_text(
        (x, y),
        text,
        font=font,
        fill=text_color,
        spacing=6,
        align="center"
    )

    return np.array(img)


# =========================
# 每格左上角標題
# =========================
def add_panel_label(clip, label_text):
    label_img = make_text_box(
        text=label_text,
        width=320,
        height=56,
        font_size=24,
        bg_color=(0, 0, 0, 150)
    )

    label_clip = (
        ImageClip(label_img)
        .with_duration(clip.duration)
        .with_position((12, 12))
    )

    return CompositeVideoClip([clip, label_clip])


# =========================
# 底部字幕
# =========================
def make_subtitle_clip(text, start, end, video_width, video_height):
    subtitle_img = make_text_box(
        text=text,
        width=video_width - 160,
        height=84,
        font_size=28,
        bg_color=(0, 0, 0, 180)
    )

    subtitle_clip = (
        ImageClip(subtitle_img)
        .with_start(start)
        .with_end(end)
        .with_position(("center", video_height - 100))
    )

    return subtitle_clip


# =========================
# 生成旁白
# =========================
def generate_voice(text, output_file):
    if os.path.exists(output_file):
        print(f"旁白檔已存在，略過生成：{output_file}")
        return

    print("正在生成旁白...")
    engine = pyttsx3.init()

    rate = engine.getProperty("rate")
    engine.setProperty("rate", max(120, rate - 30))

    engine.save_to_file(text, output_file)
    engine.runAndWait()
    print("旁白生成完成")


# =========================
# 影片循環到指定長度
# moviepy 2.x 沒有舊版的 loop 用法時，手動拼接最穩
# =========================
def loop_clip_to_duration(clip, target_duration):
    if clip.duration >= target_duration:
        return clip.subclipped(0, target_duration)

    repeat_count = math.ceil(target_duration / clip.duration)
    clips = [clip] * repeat_count
    from moviepy import concatenate_videoclips
    looped = concatenate_videoclips(clips)
    return looped.subclipped(0, target_duration)


# =========================
# 主流程
# =========================
def main():
    clips = []

    # 1. 讀六支影片
    for filename, label in VIDEO_FILES:
        if not os.path.exists(filename):
            raise FileNotFoundError(f"找不到影片：{filename}")
        clip = VideoFileClip(filename)
        clips.append((clip, label))

    # 2. 先取原始最短長度，讓六格同步
    min_duration = min(clip.duration for clip, _ in clips)

    # 3. 裁同長度 + 縮同尺寸 + 加標題
    processed_clips = []
    for clip, label in clips:
        c = clip.subclipped(0, min_duration)
        c = c.resized(TARGET_SIZE)
        c = add_panel_label(c, label)
        processed_clips.append(c)

    # 4. 排成 2x3
    grid = clips_array([
        processed_clips[:3],
        processed_clips[3:]
    ])

    # 5. 生成旁白
    generate_voice(VOICE_TEXT, VOICE_FILE)

    if not os.path.exists(VOICE_FILE):
        raise FileNotFoundError(f"找不到旁白檔：{VOICE_FILE}")

    audio = AudioFileClip(VOICE_FILE)

    # 6. 影片循環到旁白長度
    final_duration = audio.duration
    looped_grid = loop_clip_to_duration(grid, final_duration)

    # 7. 依最終長度建立字幕
    auto_segments = build_narration_segments(NARRATION_TEXTS, final_duration)

    subtitle_clips = []
    video_w, video_h = looped_grid.size

    for start, end, text in auto_segments:
        subtitle_clips.append(
            make_subtitle_clip(text, start, end, video_w, video_h)
        )

    # 8. 合成
    final = CompositeVideoClip([looped_grid] + subtitle_clips).with_audio(audio)

    # 9. 輸出
    final.write_videofile(
        OUTPUT_FILE,
        fps=FPS,
        codec="libx264",
        audio_codec="aac"
    )

    print(f"完成：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()