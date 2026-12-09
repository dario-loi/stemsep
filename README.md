# stemsep

[![CI](https://github.com/dario-loi/stemsep/actions/workflows/ci.yml/badge.svg)](https://github.com/dario-loi/stemsep/actions/workflows/ci.yml)
[![Docker pulls](https://img.shields.io/docker/pulls/darioloi/stemsep)](https://hub.docker.com/r/darioloi/stemsep)
[![License](https://img.shields.io/github/license/dario-loi/stemsep)](LICENSE)
[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/Neervana/stemsep)

Split a song into separate stems (vocals, drums, bass, guitar, piano, other) from a file, a
YouTube link or a Spotify track link. It has a web UI and a command line tool, and runs on CPU
or an NVIDIA GPU.

Try it online on [Hugging Face Spaces](https://huggingface.co/spaces/Neervana/stemsep) (uploads
only there; see [Hosted demo](#hosted-demo)).

![stemsep web UI with upload, link and model inputs on the left and six stem players on the right](docs/screenshot.png)

## Features

- Inputs: uploaded files, YouTube and any other site [yt-dlp](https://github.com/yt-dlp/yt-dlp)
  supports, and Spotify track links (no Spotify API keys needed)
- Several models: Demucs v4 6-stem, BS-RoFormer 6-stem, Demucs fine-tuned 4-stem, and
  BS-RoFormer vocals/instrumental for karaoke
- Listen to each stem in the browser or download them all as a zip
- `stemsep` command for batch jobs and scripts
- Docker images for GPU and CPU

## Quick start

### Docker

```bash
# NVIDIA GPU (needs the NVIDIA Container Toolkit and a CUDA 12 driver, 525 or newer)
docker run --gpus all -p 7860:7860 darioloi/stemsep

# CPU only, smaller image
docker run -p 7860:7860 darioloi/stemsep:cpu
```

Open http://localhost:7860. The same images are on GHCR as `ghcr.io/dario-loi/stemsep`.

Models other than the default download on first use. Add `-v stemsep-models:/models` to keep
them between runs.

With Docker Compose: `docker compose up` (GPU) or `docker compose -f docker-compose.cpu.yml up`.

### uv

With [uv](https://docs.astral.sh/uv/) and ffmpeg installed:

```bash
uvx --from git+https://github.com/dario-loi/stemsep stemsep serve
```

### From source

```bash
git clone https://github.com/dario-loi/stemsep.git
cd stemsep
uv sync --extra gpu    # or --extra cpu for CPU-only torch
uv run stemsep serve
```

ffmpeg is required: `sudo apt install ffmpeg`, `brew install ffmpeg`, or download it from
[ffmpeg.org](https://ffmpeg.org/download.html). For YouTube links, yt-dlp also needs a
JavaScript runtime such as [Deno](https://deno.com) on your `PATH`.

## Command line

```bash
stemsep song.mp3                                   # writes ./stems/vocals.wav, drums.wav, ...
stemsep https://youtu.be/dQw4w9WgXcQ -o out/       # any yt-dlp URL
stemsep https://open.spotify.com/track/4cOdK2wGLETKBW3PvgPWqT
stemsep a.flac b.flac -m bs_roformer_vocals        # batch, one folder per input
stemsep models                                     # list models
stemsep serve --port 8080 --share                  # web UI
```

`--device cpu|cuda|mps` overrides automatic device selection.

## Models

| Name | Stems | Notes |
| --- | --- | --- |
| `htdemucs_6s` (default) | vocals, drums, bass, guitar, piano, other | Fast. The model stemsep has always used. |
| `bs_roformer_sw` | vocals, drums, bass, guitar, piano, other | Best quality, slower. |
| `htdemucs_ft` | vocals, drums, bass, other | Demucs fine-tuned, cleaner 4-stem split. |
| `bs_roformer_vocals` | vocals, instrumental | Karaoke and acapella. |

Models run through [audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
and download to `~/.cache/stemsep/models` the first time you use them.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `STEMSEP_DEVICE` | `auto` | `auto`, `cpu`, `cuda` or `mps` |
| `STEMSEP_MODEL_DIR` | `~/.cache/stemsep/models` | Where model weights are stored |
| `STEMSEP_WORK_DIR` | `$TMPDIR/stemsep-jobs` | Web UI job files, deleted after an hour |

## Spotify links

stemsep reads the track title and artist from the public Spotify page and downloads the first
YouTube search result for them. You do not need a Spotify developer account. Only single tracks are supported,
not albums or playlists.

## Hosted demo

YouTube blocks downloads from many cloud servers, so on hosted copies (such as a Hugging Face
Space) YouTube and Spotify links may fail. Uploads always work there. On your own machine or in
Docker, links work normally.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version:

```bash
uv sync --extra cpu
uv run pytest            # unit tests
uv run pytest -m slow    # runs a real model
uv run ruff check . && uv run ruff format .
```

## License

[Apache-2.0](LICENSE)
