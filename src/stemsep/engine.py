"""Separation engine: model registry plus a thin wrapper around audio-separator."""

from __future__ import annotations

import logging
import os
import threading
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other", "instrumental")


@dataclass(frozen=True)
class Model:
    filename: str
    label: str
    stems: tuple[str, ...]


MODELS: dict[str, Model] = {
    "htdemucs_6s": Model(
        "htdemucs_6s.yaml",
        "Demucs v4 6-stem (fast, original stemsep model)",
        ("vocals", "drums", "bass", "guitar", "piano", "other"),
    ),
    "bs_roformer_sw": Model(
        "BS-Roformer-SW.ckpt",
        "BS-RoFormer SW 6-stem (best quality, slower)",
        ("vocals", "drums", "bass", "guitar", "piano", "other"),
    ),
    "htdemucs_ft": Model(
        "htdemucs_ft.yaml",
        "Demucs v4 fine-tuned 4-stem",
        ("vocals", "drums", "bass", "other"),
    ),
    "bs_roformer_vocals": Model(
        "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "BS-RoFormer vocals / instrumental (karaoke)",
        ("vocals", "instrumental"),
    ),
}
DEFAULT_MODEL = "htdemucs_6s"


def default_model_dir() -> Path:
    env = os.environ.get("STEMSEP_MODEL_DIR")
    if env:
        return Path(env).expanduser()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "stemsep" / "models"


def apply_device(device: str | None) -> str:
    """Honour --device / $STEMSEP_DEVICE. Must run before torch is imported to take effect."""
    device = (device or os.environ.get("STEMSEP_DEVICE") or "auto").lower()
    if device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(f"unknown device {device!r}; use auto, cpu, cuda or mps")
    if device == "cpu":
        # audio-separator auto-picks CUDA/MPS, so hide accelerators instead.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["PYTORCH_MPS_DISABLE"] = "1"
        try:
            import torch

            torch.backends.mps.is_available = lambda: False  # type: ignore[method-assign]
        except ImportError:
            pass
    return device


@dataclass
class Result:
    stems: dict[str, Path]
    zip: Path | None = None
    model: str = DEFAULT_MODEL


@dataclass
class Engine:
    """Keeps one loaded model in memory and separates files into a chosen directory."""

    device: str | None = None
    model_dir: Path = field(default_factory=default_model_dir)
    _separator: object | None = field(default=None, init=False, repr=False)
    _loaded: str | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.device = apply_device(self.device)

    def _get_separator(self, model_key: str):
        from audio_separator.separator import Separator

        if self._separator is None:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            self._separator = Separator(
                model_file_dir=str(self.model_dir),
                output_dir=str(self.model_dir),  # replaced per job in separate()
                output_format="WAV",
                log_level=logging.WARNING,
            )
            self._log_device(str(getattr(self._separator, "torch_device", "unknown")))
        if self._loaded != model_key:
            logger.info("Loading model %s (%s)", model_key, MODELS[model_key].filename)
            self._separator.load_model(MODELS[model_key].filename)
            self._loaded = model_key
        return self._separator

    def _log_device(self, used: str) -> None:
        logger.info("Compute device: %s", used)
        if self.device == "cuda" and not used.startswith("cuda"):
            logger.warning(
                "CUDA was requested but is not usable, so stemsep runs on the CPU. "
                "Check that the NVIDIA driver supports CUDA 12 (525 or newer) and, in Docker, "
                "that the container was started with --gpus all."
            )

    def preload(self, model_key: str = DEFAULT_MODEL) -> None:
        with self._lock:
            self._get_separator(model_key)

    def separate(
        self, audio: Path, model_key: str, out_dir: Path, *, make_zip: bool = True
    ) -> Result:
        if model_key not in MODELS:
            raise ValueError(f"unknown model {model_key!r}; choose from {', '.join(MODELS)}")
        out_dir = Path(out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        names = {stem: stem for stem in MODELS[model_key].stems}
        with self._lock:
            sep = self._get_separator(model_key)
            # audio-separator reads output_dir from both objects; it swaps them the same way itself.
            sep.output_dir = str(out_dir)
            sep.model_instance.output_dir = str(out_dir)
            logger.info("Separating %s with %s -> %s", audio, model_key, out_dir)
            written = sep.separate(str(audio), custom_output_names=names)
        stems = collect_stems(out_dir, [Path(p).name for p in written])
        zip_path = write_zip(stems, out_dir / "stems.zip") if make_zip else None
        return Result(stems=stems, zip=zip_path, model=model_key)


def collect_stems(out_dir: Path, filenames: list[str]) -> dict[str, Path]:
    """Map output files to stem names, ordered vocals, drums, bass, guitar, piano, other."""
    found = {Path(f).stem.lower(): out_dir / f for f in filenames}
    ordered = {s: found.pop(s) for s in STEM_ORDER if s in found}
    ordered.update(sorted(found.items()))
    return ordered


def write_zip(stems: dict[str, Path], path: Path) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in stems.values():
            zf.write(p, arcname=p.name)
    return path
