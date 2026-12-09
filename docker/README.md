# stemsep

Split a song into separate stems (vocals, drums, bass, guitar, piano, other) from a file, a
YouTube link or a Spotify track link. Web UI and command line, on CPU or an NVIDIA GPU.

![stemsep web UI](https://raw.githubusercontent.com/dario-loi/stemsep/master/docs/screenshot.png)

- Source and docs: https://github.com/dario-loi/stemsep
- Project page: https://dario-loi.github.io/projects/stemsep/
- Hosted demo: https://huggingface.co/spaces/Neervana/stemsep

## Quick start

```bash
# NVIDIA GPU (needs the NVIDIA Container Toolkit)
docker run --gpus all -p 7860:7860 darioloi/stemsep

# CPU only, smaller image
docker run -p 7860:7860 darioloi/stemsep:cpu
```

Open http://localhost:7860, upload a song or paste a link, pick a model and press
**Separate**.

The GPU image needs an NVIDIA driver that supports CUDA 12 (version 525 or newer) and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
If the GPU is not usable, stemsep falls back to the CPU. The startup log says which device it
picked.

## Tags

| Tag | Contents |
| --- | --- |
| `latest` | Newest release, CUDA 12.6 build of torch. Uses the GPU with `--gpus all`, otherwise runs on CPU. |
| `cpu` | Newest release, CPU-only torch. Much smaller download. |
| `1.x.y`, `1` / `1.x.y-cpu`, `1-cpu` | A specific release, as built on release day. |
| `nightly` / `nightly-cpu` | Weekly build of the main branch. Newest changes, less tested. |

`latest` and `cpu` always come from the newest release. They are rebuilt every week with the
newest yt-dlp (YouTube changes often) and Debian security fixes, but unreleased changes never
reach them. Every image passes a smoke test (a real separation) before it is pushed. The same
images are on GHCR as `ghcr.io/dario-loi/stemsep`.

## Keep downloaded models

The default model (`htdemucs_6s`) is included in the image. Other models download the first
time you use them. Mount a volume at `/models` to keep them:

```bash
docker run --gpus all -p 7860:7860 -v stemsep-models:/models darioloi/stemsep
```

## Command line inside the container

```bash
docker run --rm -v "$PWD:/data" -w /data darioloi/stemsep:cpu \
  stemsep song.mp3 -o stems/
docker run --rm darioloi/stemsep:cpu stemsep models
```

The container runs as user `stemsep` (uid 1000), so the mounted folder must be writable by
that uid.

## Models

| Name | Stems |
| --- | --- |
| `htdemucs_6s` (default) | vocals, drums, bass, guitar, piano, other |
| `bs_roformer_sw` | vocals, drums, bass, guitar, piano, other (best quality, slower) |
| `htdemucs_ft` | vocals, drums, bass, other |
| `bs_roformer_vocals` | vocals, instrumental |

## Configuration

| Variable | Default in the image | Meaning |
| --- | --- | --- |
| `STEMSEP_DEVICE` | `auto` | `auto`, `cpu`, `cuda` or `mps` |
| `STEMSEP_MODEL_DIR` | `/models` | Where model weights are stored |
| `STEMSEP_WORK_DIR` | `/tmp/stemsep-jobs` | Web UI job files, deleted after an hour |

## Docker Compose

```yaml
services:
  stemsep:
    image: darioloi/stemsep:latest
    ports:
      - "7860:7860"
    volumes:
      - models:/models
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
volumes:
  models:
```

For CPU only, use `darioloi/stemsep:cpu` and drop the `deploy` block.

## Spotify links

Spotify track links work without API keys. stemsep reads the title and artist from the public
Spotify page and downloads the first YouTube search result for them.

## License

Apache-2.0
