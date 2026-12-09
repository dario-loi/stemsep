import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def tone_wav(tmp_path):
    """3 s stereo test signal: a 220 Hz tone plus clicks every half second."""
    sr = 44100
    t = np.linspace(0, 3, 3 * sr, endpoint=False)
    clicks = np.exp(-30 * (t % 0.5))
    x = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * clicks
    path = tmp_path / "tone.wav"
    sf.write(path, np.stack([x, x], axis=1).astype("float32"), sr)
    return path
