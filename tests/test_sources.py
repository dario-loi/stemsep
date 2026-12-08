from pathlib import Path

import pytest
import yt_dlp

from stemsep import sources
from stemsep.sources import BLOCKED_MESSAGE, Kind, SourceError, classify

SPOTIFY_PAGE = """
<html><head>
<meta property="og:title" content="Never Gonna Give You Up"/>
<meta property="og:description" content="Rick Astley · Whenever You Need Somebody · Song · 1987"/>
<meta name="music:musician_description" content="Rick Astley"/>
</head></html>
"""


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        ("https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT", Kind.SPOTIFY),
        ("https://open.spotify.com/intl-it/track/4cOdK2wGLETKBW3PvgPWqT?si=x", Kind.SPOTIFY),
        ("spotify:track:4cOdK2wGLETKBW3PvgPWqT", Kind.SPOTIFY),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", Kind.URL),
        ("https://youtu.be/dQw4w9WgXcQ", Kind.URL),
        ("https://soundcloud.com/a/b", Kind.URL),
        ("/music/song.mp3", Kind.FILE),
        ("song.flac", Kind.FILE),
    ],
)
def test_classify(value, kind):
    assert classify(value) is kind


def test_spotify_playlist_rejected():
    with pytest.raises(SourceError, match="track"):
        classify("https://open.spotify.com/playlist/37i9dQZF1DXcBWIGoYBM5M")


def test_parse_spotify_page():
    assert sources.parse_spotify_page(SPOTIFY_PAGE) == ("Never Gonna Give You Up", "Rick Astley")


def test_parse_spotify_page_falls_back_to_description():
    page = SPOTIFY_PAGE.replace('name="music:musician_description"', 'name="x"')
    assert sources.parse_spotify_page(page)[1] == "Rick Astley"


def test_parse_spotify_page_without_title():
    with pytest.raises(SourceError):
        sources.parse_spotify_page("<html></html>")


def test_spotify_search_query_uses_public_page():
    seen = []

    def fake_get(url):
        seen.append(url)
        return SPOTIFY_PAGE

    q = sources.spotify_search_query(
        "https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT?si=abc", http_get=fake_get
    )
    assert seen == ["https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT"]
    assert q == "ytsearch1:Rick Astley - Never Gonna Give You Up audio"


class _FailingYDL:
    def __init__(self, message):
        self.message = message

    def __call__(self, opts):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def download(self, urls):
        raise yt_dlp.utils.DownloadError(self.message)


@pytest.mark.parametrize(
    "message",
    [
        "ERROR: [youtube] abc: Sign in to confirm you're not a bot.",
        "ERROR: unable to download video data: HTTP Error 403: Forbidden",
    ],
)
def test_blocked_download_gives_friendly_message(monkeypatch, tmp_path, message):
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FailingYDL(message))
    with pytest.raises(SourceError) as err:
        sources.download("https://youtu.be/x", tmp_path)
    assert str(err.value) == BLOCKED_MESSAGE


def test_other_download_error_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FailingYDL("ERROR: Unsupported URL"))
    with pytest.raises(SourceError, match="Unsupported URL"):
        sources.download("https://example.com/x", tmp_path)


def test_resolve_local_file(tone_wav, tmp_path):
    assert sources.resolve(str(tone_wav), tmp_path) == tone_wav


def test_resolve_missing_file(tmp_path):
    with pytest.raises(SourceError, match="not found"):
        sources.resolve("/nope/missing.wav", tmp_path)


def test_resolve_empty(tmp_path):
    with pytest.raises(SourceError):
        sources.resolve("  ", tmp_path)


def test_resolve_spotify_searches_youtube(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "spotify_search_query", lambda url: "ytsearch1:x")
    calls = []
    monkeypatch.setattr(sources, "download", lambda t, d: calls.append(t) or Path(d) / "input.wav")
    sources.resolve("https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT", tmp_path)
    assert calls == ["ytsearch1:x"]
