import os
import time

from stemsep import ui
from stemsep.engine import Engine


def test_build_app_creates_blocks():
    app = ui.build_app(Engine(device="cpu"))
    assert app.title == "stemsep"


def test_cleanup_old_jobs(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    past = time.time() - 2 * ui.JOB_TTL_SECONDS
    os.utime(old, (past, past))
    ui.cleanup_old_jobs(tmp_path)
    assert not old.exists() and new.exists()
