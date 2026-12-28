"""Tests for renderer helpers that do not require ffmpeg."""

from __future__ import annotations

import json
import io
from pathlib import Path

from football_highlights import renderer
from football_highlights.models import Clip, Event, EventType
from football_highlights.renderer import _write_concat_list, write_events_report


def test_write_concat_list_uses_ffmpeg_friendly_paths(tmp_path: Path) -> None:
    clip = tmp_path / "clip one.mp4"
    clip.write_bytes(b"")
    list_file = tmp_path / "concat.txt"

    _write_concat_list([clip], list_file)

    text = list_file.read_text(encoding="utf-8")
    assert text.startswith("file '")
    assert clip.resolve().as_posix() in text


def test_write_events_report_includes_raw_events(tmp_path: Path) -> None:
    clips = [
        Clip(
            start=6,
            end=13,
            event_type=EventType.GOAL,
            importance=5,
            description="Shot into the top corner.",
        )
    ]
    events = [
        Event(
            timestamp=10,
            event_type=EventType.GOAL,
            importance=5,
            description="Shot into the top corner.",
        )
    ]

    path = write_events_report(clips, events, tmp_path / "nested" / "events.json")
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["raw_event_count"] == 1
    assert data["raw_events"][0]["event_type"] == "goal"
    assert data["clips"][0]["event_type"] == "goal"


def test_renderer_forces_silent_output() -> None:
    source = Path(__file__).parents[1] / "football_highlights" / "renderer.py"
    code = source.read_text(encoding="utf-8")
    assert code.count('"-an"') == 2


def test_render_highlights_uses_requested_path_without_sidecar_list(
    tmp_path: Path, monkeypatch
) -> None:
    clip = Clip(
        start=6,
        end=13,
        event_type=EventType.GOAL,
        importance=5,
        description="Shot into the top corner.",
    )
    output = tmp_path / "chosen folder" / "match.mp4"
    captured_command: list[str] = []

    monkeypatch.setattr(renderer, "_ffmpeg", lambda: "ffmpeg-test")

    def fake_cut(_source: Path, _start: float, _end: float, destination: Path) -> None:
        destination.write_bytes(b"clip")

    def fake_run(command: list[str], **_kwargs) -> None:
        captured_command.extend(command)

    monkeypatch.setattr(renderer, "cut_clip", fake_cut)
    monkeypatch.setattr(renderer.subprocess, "run", fake_run)

    final_path = renderer.render_highlights(
        tmp_path / "source.mp4", [clip], output.parent, output_path=output
    )

    assert final_path == output
    assert not output.with_suffix(output.suffix + ".list.txt").exists()
    assert "-i" in captured_command
    assert "concat.list.txt" in captured_command[captured_command.index("-i") + 1]


def test_ffmpeg_progress_is_forwarded_as_fraction(monkeypatch) -> None:
    class FakeProcess:
        stdout = io.StringIO(
            "out_time_us=5000000\nprogress=continue\n"
            "out_time_us=10000000\nprogress=end\n"
        )
        stderr = io.StringIO("")

        def wait(self, timeout: float | None = None) -> int:
            return 0

    monkeypatch.setattr(renderer.subprocess, "Popen", lambda *_args, **_kwargs: FakeProcess())
    progress: list[float] = []

    renderer._run_with_progress(
        ["ffmpeg-test", "-loglevel", "error", "out.mp4"], 10.0, progress.append
    )

    assert progress == [0.5, 1.0]


def test_render_progress_combines_cut_and_concat_passes(
    tmp_path: Path, monkeypatch
) -> None:
    clip = Clip(
        start=10,
        end=20,
        event_type=EventType.GOAL,
        importance=5,
        description="goal",
    )

    def fake_cut(
        _source: Path,
        _start: float,
        _end: float,
        destination: Path,
        progress_callback=None,
    ) -> None:
        destination.write_bytes(b"clip")
        progress_callback(0.5)
        progress_callback(1.0)

    def fake_concatenate(
        _clips: list[Path],
        _output: Path,
        _list_file: Path,
        progress_callback=None,
        duration_seconds: float | None = None,
    ) -> None:
        assert duration_seconds == 10
        progress_callback(0.5)
        progress_callback(1.0)

    monkeypatch.setattr(renderer, "cut_clip", fake_cut)
    monkeypatch.setattr(renderer, "concatenate", fake_concatenate)
    progress: list[float] = []

    renderer.render_highlights(
        tmp_path / "source.mp4",
        [clip],
        tmp_path,
        progress_callback=progress.append,
    )

    assert progress == [0.25, 0.5, 0.75, 1.0]
