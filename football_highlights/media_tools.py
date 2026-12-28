"""Resolve FFmpeg tools, preferring the project-local build when available."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def find_ffmpeg() -> str | None:
    project_root = Path(__file__).resolve().parent.parent
    bundled = sorted((project_root / "tools" / "ffmpeg-full").glob("*/bin/ffmpeg.exe"))
    if bundled:
        return str(bundled[-1])
    return shutil.which("ffmpeg")


def find_ffprobe(ffmpeg_path: str | None = None) -> str | None:
    if ffmpeg_path:
        sibling = Path(ffmpeg_path).with_name(
            "ffprobe.exe" if ffmpeg_path.lower().endswith(".exe") else "ffprobe"
        )
        if sibling.is_file():
            return str(sibling)
    return shutil.which("ffprobe")


def hidden_subprocess_kwargs() -> dict[str, int]:
    """Prevent console windows from appearing for media tools on Windows."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}
