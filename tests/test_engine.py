import zipfile

import pytest

from stemsep.engine import DEFAULT_MODEL, MODELS, Engine, collect_stems, write_zip


def test_default_model_keeps_piano():
    assert DEFAULT_MODEL in MODELS
    assert "piano" in MODELS[DEFAULT_MODEL].stems
    assert len(MODELS[DEFAULT_MODEL].stems) == 6


def test_collect_stems_orders_and_lowercases(tmp_path):
    files = ["other.wav", "Piano.wav", "vocals.wav", "bass.wav", "zzz.wav"]
    stems = collect_stems(tmp_path, files)
    assert list(stems) == ["vocals", "bass", "piano", "other", "zzz"]
    assert stems["piano"] == tmp_path / "Piano.wav"


def test_write_zip(tmp_path):
    a = tmp_path / "vocals.wav"
    a.write_bytes(b"x")
    z = write_zip({"vocals": a}, tmp_path / "stems.zip")
    assert zipfile.ZipFile(z).namelist() == ["vocals.wav"]


def test_unknown_model_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown model"):
        Engine(device="cpu").separate(tmp_path / "x.wav", "nope", tmp_path)


def test_bad_device_rejected():
    with pytest.raises(ValueError, match="unknown device"):
        Engine(device="tpu")


@pytest.mark.slow
def test_htdemucs_6s_end_to_end(tone_wav, tmp_path):
    result = Engine(device="cpu").separate(tone_wav, "htdemucs_6s", tmp_path / "out")
    assert list(result.stems) == ["vocals", "drums", "bass", "guitar", "piano", "other"]
    assert all(p.stat().st_size > 1000 for p in result.stems.values())
    assert result.zip and len(zipfile.ZipFile(result.zip).namelist()) == 6


def test_warns_when_cuda_requested_but_missing(caplog):
    engine = Engine.__new__(Engine)  # skip __post_init__ device handling
    engine.device = "cuda"
    with caplog.at_level("INFO", logger="stemsep.engine"):
        engine._log_device("cpu")
    assert "Compute device: cpu" in caplog.text
    assert "--gpus all" in caplog.text
