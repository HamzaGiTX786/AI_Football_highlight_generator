from __future__ import annotations

import io
from pathlib import Path

import pytest

from football_highlights import sampler
from football_highlights.models import FrameSample


def test_sample_frames_uses_dav1d_for_av1_when_available(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video placeholder")
    output = tmp_path / "frames"
    captured: list[str] = []

    monkeypatch.setattr(sampler, "_ensure_ffmpeg", lambda: "ffmpeg-test")
    monkeypatch.setattr(sampler, "_video_codec", lambda *_: "av1")
    monkeypatch.setattr(sampler, "_supports_decoder", lambda *_: True)

    def fake_run(command: list[str], **_kwargs) -> None:
        captured.extend(command)
        (output / "frame_000001.jpg").write_bytes(b"jpeg placeholder")

    monkeypatch.setattr(sampler.subprocess, "run", fake_run)

    frames = sampler.sample_frames(source, fps=1, output_dir=output)

    assert len(frames) == 1
    assert captured[:3] == ["ffmpeg-test", "-c:v", "libdav1d"]


def test_sample_frames_reports_ffmpeg_progress(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video placeholder")
    output = tmp_path / "frames"
    captured: list[str] = []

    monkeypatch.setattr(sampler, "_ensure_ffmpeg", lambda: "ffmpeg-test")
    monkeypatch.setattr(sampler, "_video_codec", lambda *_: "h264")

    class FakeProcess:
        stdout = io.StringIO(
            "out_time_us=5000000\nprogress=continue\n"
            "out_time_us=10000000\nprogress=end\n"
        )
        stderr = io.StringIO("")

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def fake_popen(command: list[str], **_kwargs) -> FakeProcess:
        captured.extend(command)
        (output / "frame_000001.jpg").write_bytes(b"jpeg placeholder")
        return FakeProcess()

    monkeypatch.setattr(sampler.subprocess, "Popen", fake_popen)
    progress: list[float] = []

    frames = sampler.sample_frames(
        source,
        fps=1,
        output_dir=output,
        progress_callback=progress.append,
        duration_seconds=10,
    )

    assert len(frames) == 1
    assert "-progress" in captured
    assert progress == [0.5, 1.0]


def test_sample_frames_stops_ffmpeg_when_cancelled(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"video placeholder")
    output = tmp_path / "frames"
    cancelled = False
    process_state = {"terminated": False}

    monkeypatch.setattr(sampler, "_ensure_ffmpeg", lambda: "ffmpeg-test")
    monkeypatch.setattr(sampler, "_video_codec", lambda *_: "h264")

    class FakeProcess:
        stdout = io.StringIO("out_time_us=5000000\nprogress=continue\n")
        stderr = io.StringIO("")

        def poll(self) -> int | None:
            return 0 if process_state["terminated"] else None

        def terminate(self) -> None:
            process_state["terminated"] = True

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(sampler.subprocess, "Popen", lambda *_args, **_kwargs: FakeProcess())

    def report_progress(_fraction: float) -> None:
        nonlocal cancelled
        cancelled = True

    with pytest.raises(sampler.AnalysisCancelledError):
        sampler.sample_frames(
            source,
            fps=1,
            output_dir=output,
            progress_callback=report_progress,
            duration_seconds=10,
            cancel_check=lambda: cancelled,
        )

    assert process_state["terminated"] is True


def test_batch_frames_adds_overlap_and_covers_a_goal_near_old_boundary() -> None:
    frames = [FrameSample(timestamp=float(i), path=f"frame_{i:03}.jpg") for i in range(48)]

    batches = sampler.batch_frames(frames, batch_size=12, overlap_frames=2)

    windows = [(batch.start, batch.end) for batch in batches]
    assert windows[:5] == [(0, 11), (10, 21), (20, 31), (30, 41), (40, 47)]
    assert any(batch.start <= 30 and batch.end >= 41 for batch in batches)
    assert {frame.timestamp for batch in batches for frame in batch.frames} == set(
        range(48)
    )


def test_batch_frames_aligns_short_tail_to_keep_context() -> None:
    frames = [FrameSample(timestamp=float(i), path=f"frame_{i:03}.jpg") for i in range(25)]

    batches = sampler.batch_frames(frames, batch_size=12, overlap_frames=2)

    assert [(batch.start, batch.end) for batch in batches] == [
        (0, 11),
        (10, 21),
        (13, 24),
    ]


def test_batch_frames_can_disable_overlap() -> None:
    frames = [FrameSample(timestamp=float(i), path=f"frame_{i:03}.jpg") for i in range(25)]

    batches = sampler.batch_frames(frames, batch_size=12, overlap_frames=0)

    assert [(batch.start, batch.end) for batch in batches] == [
        (0, 11),
        (12, 23),
        (24, 24),
    ]


def test_batch_frames_rejects_overlap_larger_than_batch() -> None:
    frames = [FrameSample(timestamp=0, path="frame.jpg")]

    with pytest.raises(ValueError, match="smaller than batch_size"):
        sampler.batch_frames(frames, batch_size=12, overlap_frames=12)


@pytest.mark.parametrize("size,count", [(1, 3), (2, 4), (12, 32)])
def test_default_overlap_never_repeats_a_complete_last_batch(size, count):
    frames = [FrameSample(timestamp=i) for i in range(count)]
    batches = sampler.batch_frames(frames, batch_size=size)
    assert len(batches) == 3
    assert batches[-1].end == count - 1
    assert len({batch.start for batch in batches}) == len(batches)
