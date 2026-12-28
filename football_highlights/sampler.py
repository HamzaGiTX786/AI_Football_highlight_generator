"""Frame extraction from a video using ffmpeg."""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from .media_tools import find_ffmpeg, find_ffprobe, hidden_subprocess_kwargs
from .models import FrameBatch, FrameSample


class FFmpegNotFoundError(RuntimeError):
    """Raised when the ffmpeg binary is not on PATH."""


class FrameExtractionError(RuntimeError):
    """Raised when FFmpeg cannot decode the input while sampling frames."""


class AnalysisCancelledError(RuntimeError):
    """Raised when the user requests cancellation during sampling or detection."""


def _ensure_ffmpeg() -> str:
    # Prefer the project-local full build when present; it includes dav1d for AV1.
    path = find_ffmpeg()
    if not path:
        raise FFmpegNotFoundError(
            "ffmpeg binary not found. Install it (e.g. `winget install Gyan.FFmpeg` "
            "on Windows, `brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Linux) "
            "and ensure it is on your PATH."
        )
    return path


def _ensure_ffprobe(ffmpeg_path: str) -> str:
    path = find_ffprobe(ffmpeg_path)
    if path:
        return path
    raise FFmpegNotFoundError("ffprobe not found. Install FFmpeg with ffprobe on PATH.")


def get_duration_seconds(video_path: str | Path) -> float:
    """Return the duration of the video in seconds via ffprobe."""
    ffprobe = _ensure_ffprobe(_ensure_ffmpeg())
    cmd = [
        ffprobe,
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    out = subprocess.run(
        cmd, capture_output=True, text=True, check=True, **hidden_subprocess_kwargs()
    )
    return float(out.stdout.strip())


@lru_cache(maxsize=8)
def _supports_decoder(ffmpeg_path: str, decoder: str) -> bool:
    result = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-decoders"],
        capture_output=True,
        text=True,
        check=False,
        **hidden_subprocess_kwargs(),
    )
    return decoder in result.stdout


def _video_codec(video_path: Path, ffmpeg_path: str) -> str | None:
    try:
        result = subprocess.run(
            [
                _ensure_ffprobe(ffmpeg_path),
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=codec_name",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
            **hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip().lower() or None


def sample_frames(
    video_path: str | Path,
    fps: float = 0.5,
    output_dir: str | Path | None = None,
    frame_width: int = 640,
    jpeg_quality: int = 4,
    progress_callback: Callable[[float], None] | None = None,
    duration_seconds: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> list[FrameSample]:
    """
    Sample frames from a video at a given rate.

    Returns a list of FrameSample with timestamp + path to a JPEG on disk.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    if frame_width <= 0:
        raise ValueError("frame_width must be positive")
    if not 2 <= jpeg_quality <= 31:
        raise ValueError("jpeg_quality must be between 2 and 31")

    ffmpeg_path = _ensure_ffmpeg()
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if output_dir is None:
        output_dir = Path(tempfile.mkdtemp(prefix="football_frames_"))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # JPEG keeps vision requests small enough for cloud API limits.
    pattern = output_dir / "frame_%06d.jpg"

    codec = _video_codec(video_path, ffmpeg_path)
    use_dav1d = codec == "av1" and _supports_decoder(ffmpeg_path, "libdav1d")
    if codec == "av1" and not use_dav1d:
        raise FrameExtractionError(
            "Este vídeo usa AV1 y el FFmpeg seleccionado no incluye el decodificador "
            "libdav1d. Usa el FFmpeg Full incluido en tools/ffmpeg-full o instala "
            "una build de FFmpeg con dav1d. El vídeo original no se ha modificado."
        )

    cmd = [ffmpeg_path]
    if use_dav1d:
        cmd += ["-c:v", "libdav1d"]
    cmd += [
        "-y",
        "-i", str(video_path),
        "-vf", f"fps={fps},scale='min({frame_width},iw)':-2",
        "-q:v", str(jpeg_quality),
        "-loglevel", "error",
        str(pattern),
    ]
    try:
        if progress_callback is None:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                **hidden_subprocess_kwargs(),
            )
        else:
            if cancel_check is not None and cancel_check():
                raise AnalysisCancelledError("Analysis cancelled by user.")
            expected_duration = duration_seconds or get_duration_seconds(video_path)
            progress_cmd = [*cmd[:-3], "-progress", "pipe:1", "-nostats", *cmd[-3:]]
            process = subprocess.Popen(
                progress_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                **hidden_subprocess_kwargs(),
            )
            reported_complete = False
            try:
                assert process.stdout is not None
                for line in process.stdout:
                    if cancel_check is not None and cancel_check():
                        raise AnalysisCancelledError("Analysis cancelled by user.")
                    key, separator, value = line.strip().partition("=")
                    if separator and key == "out_time_us" and expected_duration > 0:
                        try:
                            fraction = int(value) / 1_000_000 / expected_duration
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
                raise subprocess.CalledProcessError(
                    return_code,
                    progress_cmd,
                    stderr=stderr,
                )
            if not reported_complete:
                progress_callback(1.0)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip()
        if "seq_level_idx" in detail and "not yet defined" in detail:
            raise FrameExtractionError(
                "El decodificador AV1 de FFmpeg no admite el nivel de esta grabación. "
                "Usa una build con libdav1d. El vídeo original no se ha modificado."
            ) from exc
        summary = detail[-1800:] if detail else str(exc)
        raise FrameExtractionError(f"FFmpeg no pudo extraer fotogramas: {summary}") from exc

    # List resulting files in sorted order; derive timestamps from index.
    files = sorted(output_dir.glob("frame_*.jpg"))
    interval = 1.0 / fps
    samples = [
        FrameSample(timestamp=round(i * interval, 3), path=str(p))
        for i, p in enumerate(files)
    ]
    return samples


def batch_frames(
    frames: list[FrameSample],
    batch_size: int = 16,
    overlap_frames: int | None = None,
) -> list[FrameBatch]:
    """Group frames into overlapping temporal windows for the LLM.

    A small overlap gives an event near a batch boundary enough preceding or
    following context to be recognized in at least one request. The final
    window is aligned to the end of the video when a short tail would otherwise
    leave too little context for the model.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if overlap_frames is None:
        overlap_frames = min(2, batch_size - 1)
    if overlap_frames < 0:
        raise ValueError("overlap_frames cannot be negative")
    if overlap_frames >= batch_size:
        raise ValueError("overlap_frames must be smaller than batch_size")
    if not frames:
        return []

    if len(frames) <= batch_size or overlap_frames == 0:
        starts = list(range(0, len(frames), batch_size))
    else:
        step = batch_size - overlap_frames
        last_full_start = len(frames) - batch_size
        starts = list(range(0, last_full_start + 1, step))
        next_start = starts[-1] + step
        tail_size = len(frames) - next_start
        minimum_tail = max(overlap_frames + 1, (batch_size + 1) // 2)
        if starts[-1] < last_full_start:
            if tail_size < minimum_tail:
                starts.append(last_full_start)
            else:
                starts.append(next_start)

    batches: list[FrameBatch] = []
    for i in starts:
        window = frames[i : i + batch_size]
        start = window[0].timestamp
        end = window[-1].timestamp
        batches.append(FrameBatch(start=start, end=end, frames=window))
    return batches
