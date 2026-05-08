from yt_dlp import YoutubeDL

def download_video(url, output_path="downloads"):
    ydl_opts = {
        'format': 'best',
        'extractor_args': {
            'youtube': {
                'player_client': ['android']
            }
        }
    }

    with YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])


if __name__ == "__main__":
    video_url = "https://www.youtube.com/watch?v=zcix91f4lGk"
    download_video(video_url)
