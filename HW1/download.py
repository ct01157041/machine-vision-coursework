import yt_dlp

url = "https://www.youtube.com/watch?v=lLY46UGteJ0"

ydl_opts = {
    'format': 'mp4',
    'outtmpl': 'youtube_video.mp4'
}

with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    ydl.download([url])