"""Command line entry point: `stemsep FILE|URL ...` and `stemsep serve`."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from stemsep import __version__
from stemsep.engine import DEFAULT_MODEL, MODELS


def _add_device(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default=None,
        help="compute device (default: $STEMSEP_DEVICE or auto)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stemsep",
        description="Split songs into stems (vocals, drums, bass, ...).",
        epilog="Run `stemsep serve` for the web UI. Run `stemsep models` to list models.",
    )
    parser.add_argument("--version", action="version", version=f"stemsep {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command")

    sep = sub.add_parser("separate", help="separate files or links (default command)")
    sep.add_argument(
        "inputs", nargs="+", metavar="FILE|URL", help="audio file, media URL or Spotify track link"
    )
    sep.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        choices=sorted(MODELS),
        help=f"model (default: {DEFAULT_MODEL})",
    )
    sep.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("stems"),
        help="output directory (default: ./stems)",
    )
    sep.add_argument("--no-zip", action="store_true", help="do not write stems.zip")
    _add_device(sep)

    serve = sub.add_parser("serve", help="launch the web UI")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=7860)
    serve.add_argument("--share", action="store_true", help="create a public gradio.live link")
    _add_device(serve)

    sub.add_parser("models", help="list available models")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"separate", "serve", "models", "-h", "--help", "--version"}
    first = next((a for a in argv if a not in ("-v", "--verbose")), None)
    if first is not None and first not in commands:
        argv.insert(argv.index(first), "separate")
    return build_parser().parse_args(argv)


def _cmd_models() -> int:
    for key, m in MODELS.items():
        flag = " (default)" if key == DEFAULT_MODEL else ""
        print(f"{key}{flag}\n    {m.label}\n    stems: {', '.join(m.stems)}")
    return 0


def _cmd_separate(args: argparse.Namespace) -> int:
    from stemsep.engine import Engine
    from stemsep.sources import Kind, SourceError, classify, resolve

    engine = Engine(device=args.device)
    failures = 0
    for i, item in enumerate(args.inputs):
        try:
            with tempfile.TemporaryDirectory(prefix="stemsep-dl-") as dl:
                audio = resolve(item, Path(dl))
                name = Path(item).stem if classify(item) is Kind.FILE else f"track{i + 1}"
                out_dir = args.output / name if len(args.inputs) > 1 else args.output
                result = engine.separate(audio, args.model, out_dir, make_zip=not args.no_zip)
        except SourceError as e:
            print(f"error: {item}: {e}", file=sys.stderr)
            failures += 1
            continue
        print(f"{item}:")
        for stem, path in result.stems.items():
            print(f"  {stem:<12} {path}")
        if result.zip:
            print(f"  {'zip':<12} {result.zip}")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "models":
        return _cmd_models()
    if args.command == "serve":
        from stemsep.ui import launch

        launch(host=args.host, port=args.port, share=args.share, device=args.device)
        return 0
    if args.command == "separate":
        return _cmd_separate(args)
    build_parser().print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
