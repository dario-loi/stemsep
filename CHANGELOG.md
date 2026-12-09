# Changelog

## 1.0.0

Rewrite as an installable package.

- New models: BS-RoFormer 6-stem, Demucs fine-tuned 4-stem, BS-RoFormer vocals/instrumental.
  `htdemucs_6s` stays the default.
- The piano stem from `htdemucs_6s` is now returned. Earlier versions dropped it.
- Spotify track links work without API keys and without spotify-dl.
- Any URL yt-dlp supports can be used, not only YouTube.
- Single input panel with a model picker, zip download and progress display.
- `stemsep` command line tool: `stemsep FILE|URL`, `stemsep serve`, `stemsep models`.
- Device is set with `--device` or `STEMSEP_DEVICE` instead of editing the code.
- Old job files are deleted after an hour.
- Docker: Python 3.13, static ffmpeg instead of Debian's ffmpeg package (87 instead of 307
  system packages), smaller CPU image (`:cpu`), non-root user, SBOM and provenance
  attestations, and weekly rebuilds to keep yt-dlp and Debian fixes current. Docker Hub now
  has an overview page.
- Packaging with `pyproject.toml` and `uv.lock`, tests and CI.

## 0.1.0 (2025-04-05)

First release: Gradio UI around Demucs `htdemucs_6s` with upload, YouTube and Spotify inputs.
