import logging
import os
import tempfile
from typing import Optional

import yt_dlp
from groq import Groq
from config import GROQ_API_KEY

logger = logging.getLogger(__name__)

_groq = None

def _get_groq():
    global _groq
    if _groq is None:
        _groq = Groq(api_key=GROQ_API_KEY)
    return _groq


def download_audio(video_url: str) -> Optional[str]:
    """
    Download audio via Cloudflare WARP proxy.
    No cookies needed — works for all public videos.
    """

    tmp_dir = tempfile.mkdtemp(prefix="yt_audio_")
    out_tmpl = os.path.join(tmp_dir, "audio.%(ext)s")

    opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": out_tmpl,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "64",
        }],
        "postprocessor_args": {"default": ["-ac", "1"]},
        "extractor_args": {"youtube": {"player_client": ["web", "android"]}},
        "proxy": "socks5://warp:1080",
    }

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([video_url])
        for f in os.listdir(tmp_dir):
            if f.endswith(".mp3"):
                logger.info("Downloaded audio via Cloudflare WARP")
                return os.path.join(tmp_dir, f)
        logger.error("No mp3 found after download")
        return None
    except Exception as e:
        logger.error("Download failed: %s", e)
        return None


async def transcribe_audio(audio_path: str) -> Optional[str]:
    groq = _get_groq()
    try:
        with open(audio_path, "rb") as fh:
            result = groq.audio.translations.create(
                model="whisper-large-v3",
                file=("audio.mp3", fh),
                response_format="text",
            )
            text = result.strip() if isinstance(result, str) else str(result).strip()
            if text:
                logger.info("Whisper translated: %d chars", len(text))
                return text
    except Exception as e:
        logger.warning("Whisper translation failed: %s — trying transcription", e)

    try:
        with open(audio_path, "rb") as fh:
            result = groq.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=("audio.mp3", fh),
                response_format="text",
            )
            text = result.strip() if isinstance(result, str) else str(result).strip()
            return text
    except Exception as e:
        logger.error("Whisper transcription failed: %s", e)
        return None