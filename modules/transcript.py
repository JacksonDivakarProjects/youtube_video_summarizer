import logging
import os
from typing import Optional

from youtube_transcript_api import YouTubeTranscriptApi
from modules.audio_utils import download_audio, transcribe_audio

logger = logging.getLogger(__name__)


def get_captions(video_id: str) -> Optional[str]:
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        text = " ".join(e["text"] for e in transcript if e.get("text"))
        if text.strip():
            logger.info("Captions: %d chars", len(text))
            return text
    except Exception:
        pass
    return None


async def get_transcript(video_id: str, video_url: str) -> Optional[str]:
    text = get_captions(video_id)
    if text:
        return text

    logger.info("No captions — downloading audio for Whisper…")
    audio_path = download_audio(video_url)
    if not audio_path:
        return None

    try:
        return await transcribe_audio(audio_path)
    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)