# Contributing

Bug reports, fixes and new model suggestions are welcome.

## Setup

You need [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
git clone https://github.com/dario-loi/stemsep.git
cd stemsep
uv sync --extra cpu       # or --extra gpu
uv run stemsep serve      # web UI on http://localhost:7860
```

## Before opening a pull request

```bash
uv run ruff format .
uv run ruff check .
uv run pytest             # fast unit tests, no network
uv run pytest -m slow     # downloads htdemucs_6s and separates a short test signal
```

CI runs the same commands.

## Layout

- `src/stemsep/engine.py`: model registry and the audio-separator wrapper
- `src/stemsep/sources.py`: turns files, URLs and Spotify links into a local WAV
- `src/stemsep/ui.py`: Gradio interface
- `src/stemsep/cli.py`: `stemsep` command
- `app.py`: entry point for Hugging Face Spaces

## Adding a model

Add an entry to `MODELS` in `engine.py` with the audio-separator filename and its stem names
(`audio-separator --list_models` shows what is available). Then run it on a real song and
include the separation time and your listening notes in the pull request.

## Maintenance

Docker images are published by `.github/workflows/docker.yml`:

- Pushing a `v*` tag publishes that release as `X.Y.Z`, `X` and `latest` (plus `-cpu` variants
  and `cpu`).
- Every Monday the newest release is rebuilt with the latest yt-dlp and Debian fixes, and only
  `latest` / `cpu` move. Master is built into `nightly` / `nightly-cpu`. Merging to master does
  not change what `latest` users get; tagging a release does.

YouTube changes often and an old yt-dlp stops working, so the weekly run matters. GitHub turns
off scheduled workflows in public repos after 60 days without activity. If you get the
"scheduled workflow disabled" email, re-enable it under Actions -> Docker, or start a rebuild by
hand with "Run workflow".

torch and torchvision are not bumped by Dependabot. The CUDA wheel index lags PyPI, and
`space/overrides.txt` has to stay on a torch version ZeroGPU accepts (the Space's config error
lists them). Update them by hand.
