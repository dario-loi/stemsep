from pathlib import Path

import pytest

from stemsep import cli


def test_bare_inputs_default_to_separate():
    args = cli.parse_args(["song.mp3", "https://youtu.be/x", "-m", "htdemucs_ft"])
    assert args.command == "separate"
    assert args.inputs == ["song.mp3", "https://youtu.be/x"]
    assert args.model == "htdemucs_ft"
    assert args.output == Path("stems")


def test_verbose_before_input():
    args = cli.parse_args(["-v", "song.mp3"])
    assert args.verbose and args.command == "separate"


def test_serve_args():
    args = cli.parse_args(["serve", "--port", "9000", "--device", "cpu"])
    assert (args.command, args.port, args.device) == ("serve", 9000, "cpu")


def test_unknown_model_exits():
    with pytest.raises(SystemExit):
        cli.parse_args(["song.mp3", "-m", "nope"])


def test_models_command(capsys):
    assert cli.main(["models"]) == 0
    assert "htdemucs_6s (default)" in capsys.readouterr().out


def test_missing_file_returns_error(capsys, tmp_path):
    assert cli.main(["/nope/missing.wav", "-o", str(tmp_path), "--device", "cpu"]) == 1
    assert "not found" in capsys.readouterr().err
