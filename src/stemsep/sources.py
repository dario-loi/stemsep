"""Turn user input (local file, Spotify link, any yt-dlp URL) into a local audio file."""

from __future__ import annotations

import html
import logging
import re
import urllib.request
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

logger = logging.getLogger(__name__)

BLOCKED_MESSAGE = (
    "Download blocked by YouTube from this server. Upload the file instead, or run stemsep locally."
)

_SPOTIFY_TRACK_RE = re.compile(
    r"^(?:https?://open\.spotify\.com/(?:intl-[a-z]{2}(?:-[a-z]{2})?/)?track/|spotify:track:)"
    r"(?P<id>[A-Za-z0-9]{22})"
)
_BLOCKED_PATTERNS = (
    "sign in to confirm",
    "not a bot",
    "http error 403",
    "http error 429",
    "requested format is not available",
    "this content isn't available",
)
_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) stemsep"


class SourceError(Exception):
    """Input could not be turned into a local audio file. The message is user-facing."""


class Kind(StrEnum):
    FILE = "file"
    SPOTIFY = "spotify"
    URL = "url"


def classify(value: str) -> Kind:
    value = value.strip()
    if _SPOTIFY_TRACK_RE.match(value):
        return Kind.SPOTIFY
    if "spotify.com/" in value or value.startswith("spotify:"):
        raise SourceError("Only Spotify track links are supported (not albums or playlists).")
    if re.match(r"^https?://", value):
        return Kind.URL
    return Kind.FILE


def _http_get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _meta(page: str, key: str) -> str | None:
    m = re.search(rf'<meta (?:property|name)="{re.escape(key)}" content="([^"]*)"', page)
    return html.unescape(m.group(1)).strip() if m else None


def parse_spotify_page(page: str) -> tuple[str, str | None]:
    """Return (title, artist) from a public open.spotify.com track page."""
    title = _meta(page, "og:title")
    artist = _meta(page, "music:musician_description")
    if not artist:
        desc = _meta(page, "og:description")  # "Artist <middot> Album <middot> Song <middot> 1987"
        if desc and " · " in desc:
            artist = desc.split(" · ", 1)[0]
    if not title:
        raise SourceError("Could not read track info from the Spotify link.")
    return title, artist


def spotify_search_query(url: str, http_get: Callable[[str], str] = _http_get) -> str:
    """Build a YouTube search query for a Spotify track. No API keys needed."""
    track_id = _SPOTIFY_TRACK_RE.match(url.strip()).group("id")
    try:
        page = http_get(f"https://open.spotify.com/track/{track_id}")
    except OSError as e:
        raise SourceError(f"Could not reach Spotify: {e}") from e
    title, artist = parse_spotify_page(page)
    query = f"{artist} - {title}" if artist else title
    logger.info("Spotify track %s -> %r", track_id, query)
    return f"ytsearch1:{query} audio"


def _is_blocked(message: str) -> bool:
    message = message.lower()
    return any(p in message for p in _BLOCKED_PATTERNS)


def download(target: str, out_dir: Path) -> Path:
    """Download audio for a URL or 'ytsearch1:...' query with yt-dlp, as WAV."""
    import yt_dlp

    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "input.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([target])
    except yt_dlp.utils.DownloadError as e:
        if _is_blocked(str(e)):
            raise SourceError(BLOCKED_MESSAGE) from e
        raise SourceError(f"Download failed: {e}") from e
    wav = out_dir / "input.wav"
    if not wav.exists():
        raise SourceError("Download finished but no audio file was produced.")
    return wav


def resolve(value: str | Path, work_dir: Path) -> Path:
    """Return a local audio path for a file path, Spotify track link or media URL."""
    value = str(value).strip()
    if not value:
        raise SourceError("Upload a file or paste a link first.")
    kind = classify(value)
    if kind is Kind.FILE:
        path = Path(value).expanduser()
        if not path.is_file():
            raise SourceError(f"File not found: {value}")
        return path
    target = spotify_search_query(value) if kind is Kind.SPOTIFY else value
    return download(target, work_dir)
