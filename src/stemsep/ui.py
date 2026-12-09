"""Gradio web UI."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

import gradio as gr

from stemsep.engine import DEFAULT_MODEL, MODELS, Engine
from stemsep.sources import SourceError, resolve

logger = logging.getLogger(__name__)

MAX_SLOTS = max(len(m.stems) for m in MODELS.values())
JOB_TTL_SECONDS = 3600
ON_SPACE = bool(os.environ.get("SPACE_ID"))

CSS = """
.stem-grid { gap: 8px; }
"""


def jobs_root() -> Path:
    root = Path(os.environ.get("STEMSEP_WORK_DIR", Path(tempfile.gettempdir()) / "stemsep-jobs"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def cleanup_old_jobs(root: Path, ttl: int = JOB_TTL_SECONDS) -> None:
    cutoff = time.time() - ttl
    for job in root.iterdir():
        try:
            if job.is_dir() and job.stat().st_mtime < cutoff:
                shutil.rmtree(job, ignore_errors=True)
        except OSError:
            pass


def gpu_seconds(audio: Path, model_key: str, out_dir: Path) -> int:
    """ZeroGPU time to request per job. Free accounts get a low cap, so keep it short."""
    return 120 if "roformer" in model_key else 60


def _gpu(fn):
    """On Hugging Face ZeroGPU Spaces, request a GPU for each call of fn."""
    if not ON_SPACE:
        return fn
    try:
        import spaces
    except ImportError:
        return fn
    return spaces.GPU(duration=gpu_seconds)(fn)


def build_app(engine: Engine | None = None) -> gr.Blocks:
    engine = engine or Engine()

    @_gpu
    def _separate(audio: Path, model_key: str, out_dir: Path):
        return engine.separate(audio, model_key, out_dir)

    def run(upload, link, model_key, progress=gr.Progress()):  # noqa: B008 (gradio idiom)
        link = (link or "").strip()
        if upload and link:
            raise gr.Error("Use either an uploaded file or a link, not both. Clear one of them.")
        root = jobs_root()
        cleanup_old_jobs(root)
        job = root / uuid.uuid4().hex
        try:
            progress(0.05, desc="Fetching audio" if link else "Reading file")
            audio = resolve(upload or link, job / "input")
            progress(0.25, desc=f"Separating with {model_key} (this can take a few minutes)")
            result = _separate(audio, model_key, job / "stems")
        except SourceError as e:
            shutil.rmtree(job, ignore_errors=True)
            raise gr.Error(str(e)) from e
        except Exception as e:
            logger.exception("Separation failed")
            shutil.rmtree(job, ignore_errors=True)
            raise gr.Error(f"Separation failed: {e}") from e
        progress(1.0, desc="Done")

        stems = list(result.stems.items())
        updates = []
        for i in range(MAX_SLOTS):
            if i < len(stems):
                name, path = stems[i]
                updates.append(gr.update(value=str(path), label=name.title(), visible=True))
            else:
                updates.append(gr.update(value=None, visible=False))
        status = f"Done: {len(stems)} stems with {model_key}."
        return [*updates, gr.update(value=str(result.zip), visible=True), str(audio), status]

    def show_slots(model_key):
        stems = MODELS[model_key].stems
        return [
            gr.update(
                label=stems[i].title() if i < len(stems) else "", visible=i < len(stems), value=None
            )
            for i in range(MAX_SLOTS)
        ]

    link_label = "Link (YouTube, Spotify track, SoundCloud, ...)"
    link_info = None
    if ON_SPACE:
        link_label = "Link (may be blocked on this hosted demo)"
        link_info = (
            "YouTube blocks many cloud servers. "
            "Upload a file here, or run stemsep locally for links."
        )

    with gr.Blocks(title="stemsep", delete_cache=(JOB_TTL_SECONDS, JOB_TTL_SECONDS)) as app:
        gr.Markdown(
            "# stemsep\nSplit a song into vocals, drums, bass, guitar, piano and more. "
            "Upload a file or paste a link, pick a model, press **Separate**."
        )
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.Audio(
                    label="Upload audio", type="filepath", sources=["upload", "microphone"]
                )
                link = gr.Textbox(label=link_label, info=link_info, placeholder="https://...")
                model = gr.Dropdown(
                    choices=[(m.label, key) for key, m in MODELS.items()],
                    value=DEFAULT_MODEL,
                    label="Model",
                )
                button = gr.Button("Separate", variant="primary")
                status = gr.Markdown("")
            with gr.Column(scale=2):
                slots = []
                default_stems = MODELS[DEFAULT_MODEL].stems
                with gr.Group(elem_classes="stem-grid"):
                    for row in range(0, MAX_SLOTS, 2):
                        with gr.Row():
                            for i in range(row, min(row + 2, MAX_SLOTS)):
                                slots.append(
                                    gr.Audio(
                                        label=default_stems[i].title()
                                        if i < len(default_stems)
                                        else "",
                                        visible=i < len(default_stems),
                                        interactive=False,
                                        buttons=["download"],
                                    )
                                )
                with gr.Row():
                    zip_out = gr.File(label="All stems (.zip)", visible=False)
                    original = gr.Audio(label="Original", interactive=False)

        model.change(show_slots, inputs=model, outputs=slots)
        button.click(
            run,
            inputs=[upload, link, model],
            outputs=[*slots, zip_out, original, status],
            concurrency_limit=1,
        )
    return app


def launch(host: str = "0.0.0.0", port: int = 7860, share: bool = False, device: str | None = None):
    engine = Engine(device=device)
    if not ON_SPACE:  # on ZeroGPU the GPU only exists inside a job
        try:
            engine.preload()  # loads the default model and logs the compute device
        except Exception:
            logger.warning("Could not preload the default model; it will load on first use.")
    app = build_app(engine)
    app.queue(default_concurrency_limit=1, max_size=20)
    app.launch(
        server_name=host,
        server_port=port,
        share=share,
        show_error=True,
        pwa=True,
        theme="soft",
        css=CSS,
    )
