"""YouTube transcript fetching and formatting.

This module has one external dependency (youtube-transcript-api) and
no knowledge of LLMs, embeddings, or any other layer.
"""

import re
from youtube_transcript_api import YouTubeTranscriptApi

# Matches both full URLs and short youtu.be links
_VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})")


def extract_video_id(url: str) -> str | None:
    match = _VIDEO_ID_RE.search(url)
    return match.group(1) if match else None


def fetch_transcript(url: str) -> str:
    """Return the English transcript as a formatted string.

    Prefers manually-created transcripts over auto-generated ones.
    Raises ValueError if no English transcript is available.
    """
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError(f"Cannot extract video ID from URL: {url!r}")

    api = YouTubeTranscriptApi()
    available = api.list(video_id)
    chosen = _select_english(available)

    if chosen is None:
        raise ValueError("No English transcript found for this video.")

    return _format(chosen.fetch())


def _select_english(transcripts):
    """Pick manual transcript first, fall back to auto-generated."""
    auto_generated = None
    for t in transcripts:
        if t.language_code != "en":
            continue
        if not t.is_generated:
            return t
        auto_generated = t
    return auto_generated


def _format(entries) -> str:
    lines = []
    for e in entries:
        try:
            lines.append(f"[{e.start:.1f}s] {e.text}")
        except AttributeError:
            pass
    return "\n".join(lines)
