"""Write requirements.txt for the Hugging Face Space.

Only the direct dependencies are pinned (to their uv.lock versions), plus the
torch/torchvision pins from space/overrides.txt. The Space adds its own packages
(gradio[oauth,mcp], spaces, ...), so the remaining packages are left for pip to
resolve against those.

Usage: python scripts/space_requirements.py LOCKED_REQUIREMENTS OUTPUT
"""

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main(locked_path: str, out_path: str) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    direct = {}  # normalized name -> extras, e.g. "audio-separator" -> "[cpu]"
    for dep in project["dependencies"]:
        m = re.match(r"^([A-Za-z0-9_.\-]+)(\[[^\]]*\])?", dep)
        direct[norm(m.group(1))] = m.group(2) or ""

    overrides = {}
    for line in (ROOT / "space" / "overrides.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            overrides[norm(line.split("==")[0])] = line

    pins = {}
    for line in Path(locked_path).read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if m and norm(m.group(1)) in direct:
            name = norm(m.group(1))
            pins[name] = f"{m.group(1)}{direct[name]}=={m.group(2)}"
    missing = direct.keys() - pins.keys()
    if missing:
        sys.exit(f"not found in locked requirements: {', '.join(sorted(missing))}")

    pins.update(overrides)
    Path(out_path).write_text("\n".join(pins[k] for k in sorted(pins)) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
