import logging
import re
from typing import Optional

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from config import YOUTUBE_API_KEY

logger = logging.getLogger(__name__)

_youtube = None

def _get_youtube():
    global _youtube
    if _youtube is None:
        _youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
    return _youtube


def extract_video_id(url: str) -> Optional[str]:
    patterns = [
        r"(?:youtube\.com/watch\?.*v=|youtu\.be/|youtube\.com/shorts/|youtube\.com/embed/|youtube\.com/v/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def _parse_duration(iso: str) -> int:
    m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso)
    if not m:
        return 0
    return int(m.group(1) or 0)*3600 + int(m.group(2) or 0)*60 + int(m.group(3) or 0)


def get_video_info(video_id: str) -> Optional[dict]:
    if not video_id or len(video_id) != 11:
        return None

    yt = _get_youtube()
    try:
        resp = yt.videos().list(
            part="snippet,contentDetails",
            id=video_id
        ).execute()
        items = resp.get("items", [])
        if not items:
            return None

        item = items[0]
        duration_iso = item["contentDetails"]["duration"]
        duration_sec = _parse_duration(duration_iso)
        title = item["snippet"]["title"]

        return {
            "video_id": video_id,
            "title": title,
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "duration_sec": duration_sec,
        }
    except Exception as e:
        logger.error("get_video_info failed: %s", e)
        return None