"""Cut and concatenate highlight clips with ffmpeg."""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from .media_tools import find_ffmpeg, hidden_subprocess_kwargs
from .models import Clip, Event


class FFmpegNotFoundError(RuntimeError):
    """Raised when ffmpeg is not on PATH."""


def _ensure_ffmpeg() -> str:
    path = find_ffmpeg()
    if not path:
        raise FFmpegNotFoundError(
            "ffmpeg binary not found. Install it (e.g. `winget install Gyan.FFmpeg` "
            "on Windows, `brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Linux) "
            "and ensure it is on your PATH."
        )
    return path


def _ffmpeg() -> str:
    return _ensure_ffmpeg()


def _run_with_progress(
    command: list[str],
    duration_seconds: float,
    progress_callback: Callable[[float], None],
) -> None:
    """Run FFmpeg while forwarding its encoded-media progress as a fraction."""
    loglevel_index = command.index("-loglevel")
    progress_command = [
        *command[:loglevel_index],
        "-progress", "pipe:1",
        "-nostats",
        *command[loglevel_index:],
    ]
    process = subprocess.Popen(
        progress_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **hidden_subprocess_kwargs(),
    )
    reported_complete = False
    try:
        assert process.stdout is not None
        for line in process.stdout:
            key, separator, value = line.strip().partition("=")
            if separator and key == "out_time_us" and duration_seconds > 0:
                try:
                    fraction = int(value) / 1_000_000 / duration_seconds
                except ValueError:
                    continue
                fraction = max(0.0, min(1.0, fraction))
                progress_callback(fraction)
                reported_complete = fraction >= 1.0
        stderr = process.stderr.read() if process.stderr is not None else ""
        return_code = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    if return_code:
        raise subprocess.CalledProcessError(return_code, progress_command, stderr=stderr)
    if not reported_complete:
        progress_callback(1.0)


def cut_clip(
    source: str | Path,
    start: float,
    end: float,
    dest: str | Path,
    progress_callback: Callable[[float], None] | None = None,
) -> None:
    """Cut a single clip from `source` between `start` and `end` (seconds)."""
    if end <= start:
        raise ValueError(f"Clip end must be after start; got start={start}, end={end}")

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    duration = end - start
    cmd = [
        _ffmpeg(),
        "-y",
        "-ss", f"{start:.3f}",
        "-i", str(source),
        "-t", f"{duration:.3f}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-an",
        "-movflags", "+faststart",
        "-loglevel", "error",
        str(dest),
    ]
    if progress_callback is None:
        subprocess.run(cmd, check=True, **hidden_subprocess_kwargs())
    else:
        _run_with_progress(cmd, duration, progress_callback)


def _write_concat_list(clips: list[Path], list_file: Path) -> None:
    """Write an ffmpeg concat demuxer list."""
    with list_file.open("w", encoding="utf-8") as f:
        for c in clips:
            # ffmpeg's concat demuxer handles forward-slash absolute paths best on Windows.
            safe = c.resolve().as_posix().replace("'", "'\\''")
            f.write(f"file '{safe}'\n")


def concatenate(
    clips: list[Path],
    output: str | Path,
    list_file_path: str | Path | None = None,
    progress_callback: Callable[[float], None] | None = None,
    duration_seconds: float | None = None,
) -> None:
    """Concatenate the given clips into a single MP4 (re-encoded for safety)."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    list_file = (
        Path(list_file_path)
        if list_file_path is not None
        else output.with_suffix(output.suffix + ".list.txt")
    )
    _write_concat_list(clips, list_file)
    cmd = [
        _ffmpeg(),
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_file),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "22",
        "-an",
        "-movflags", "+faststart",
        "-loglevel", "error",
        str(output),
    ]
    if progress_callback is None:
        subprocess.run(cmd, check=True, **hidden_subprocess_kwargs())
    else:
        if duration_seconds is None:
            raise ValueError("duration_seconds is required when reporting concat progress.")
        _run_with_progress(cmd, duration_seconds, progress_callback)


def render_highlights(
    source_video: str | Path,
    clips: list[Clip],
    output_dir: str | Path,
    output_path: str | Path | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> Path:
    """
    Cut each clip from `source_video`, then concat them into one MP4.
    Returns the path to the final highlight file.
    """
    if not clips:
        raise ValueError("No clips to render - empty highlight list.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_path = (
        Path(output_path)
        if output_path is not None
        else output_dir / f"highlights_{timestamp}.mp4"
    )
    final_path.parent.mkdir(parents=True, exist_ok=True)
    total_clip_duration = sum(clip.duration for clip in clips)

    with tempfile.TemporaryDirectory(prefix="football_clips_") as work:
        work_dir = Path(work)
        clip_paths: list[Path] = []
        completed_duration = 0.0
        for i, clip in enumerate(clips, start=1):
            dest = work_dir / f"clip_{i:03d}.mp4"
            if progress_callback is None:
                cut_clip(source_video, clip.start, clip.end, dest)
            else:
                def report_cut_progress(fraction: float, *, done: float = completed_duration, clip_duration: float = clip.duration) -> None:
                    progress_callback(
                        (done + clip_duration * fraction) / (2.0 * total_clip_duration)
                    )

                cut_clip(
                    source_video,
                    clip.start,
                    clip.end,
                    dest,
                    progress_callback=report_cut_progress,
                )
            clip_paths.append(dest)
            completed_duration += clip.duration

        if progress_callback is None:
            concatenate(clip_paths, final_path, work_dir / "concat.list.txt")
        else:
            concatenate(
                clip_paths,
                final_path,
                work_dir / "concat.list.txt",
                progress_callback=lambda fraction: progress_callback(0.5 + 0.5 * fraction),
                duration_seconds=total_clip_duration,
            )

    return final_path


def write_events_report(
    clips: list[Clip],
    raw_events: list[Event] | None,
    output_path: str | Path,
) -> Path:
    """Write a JSON report alongside the highlight video."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "clips": [c.model_dump(mode="json") for c in clips],
        "raw_event_count": len(raw_events) if raw_events is not None else None,
        "raw_events": (
            [event.model_dump(mode="json") for event in raw_events]
            if raw_events is not None
            else None
        ),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
