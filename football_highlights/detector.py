"""Vision LLM backends for event detection."""

from __future__ import annotations

import base64
import json
import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import Backend, Settings
from .media_tools import find_ffmpeg, hidden_subprocess_kwargs
from .models import Event, EventType, FrameBatch
from .prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


class DetectorError(RuntimeError):
    """Raised when the LLM backend fails to produce a usable response."""


@dataclass(frozen=True)
class LocalModelInfo:
    name: str
    supports_vision: bool | None


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class VisionBackend(ABC):
    """Abstract vision LLM backend."""

    name: str = "base"

    @abstractmethod
    def detect(
        self,
        batch: FrameBatch,
        source_video: Path | str | None = None,
    ) -> list[Event]:
        """Run detection on one frame batch. Returns a list of Event."""

    def validate(self) -> None:
        """Check backend readiness before starting expensive video decoding."""


# ---------------------------------------------------------------------------
# Claude (Anthropic)
# ---------------------------------------------------------------------------


class ClaudeBackend(VisionBackend):
    name = "claude"

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise DetectorError(
                "ANTHROPIC_API_KEY is not set. Either set it in .env, "
                "or use --backend ollama for a free local model."
            )
        # Import locally so the dependency is optional at import time
        from anthropic import APIError, Anthropic

        self._client = Anthropic(api_key=api_key)
        self._model = model
        self._api_error = APIError

    def detect(
        self,
        batch: FrameBatch,
        source_video: Path | str | None = None,
    ) -> list[Event]:
        content: list[dict[str, Any]] = []
        for frame in batch.frames:
            image_data, media_type = _image_to_b64_and_media_type(frame.path)
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data,
                    },
                }
            )
        content.append(
            {
                "type": "text",
                "text": USER_PROMPT_TEMPLATE.format(
                    n=len(batch.frames),
                    start=batch.start,
                    end=batch.end,
                    duration=batch.duration,
                )
                + _frame_timestamp_block(batch),
            }
        )

        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=2048,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
            )
        except self._api_error as exc:
            if exc.__class__.__name__ == "RequestTooLargeError":
                raise DetectorError(
                    "Claude rejected this batch because the images are too large. "
                    "Try --frames-per-batch 8, --frame-width 480, or --fps 0.25."
                ) from exc
            raise DetectorError(f"Claude request failed: {exc}") from exc

        text = _extract_text(response)
        return _parse_events_json(text, batch)


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------


class OllamaBackend(VisionBackend):
    name = "ollama"

    def __init__(self, base_url: str, model: str, num_ctx: int = 16384) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._num_ctx = num_ctx
        self._client = httpx.Client(timeout=300.0)

    def validate(self) -> None:
        """Fail early if Ollama is unavailable or the selected model is missing."""
        models = self.list_models()
        selected = next((model for model in models if model.name == self._model), None)
        if selected is None:
            raise DetectorError(
                f"Ollama is running, but model '{self._model}' is not installed. "
                f"In PowerShell run: ollama pull {self._model}"
            )
        if selected.supports_vision is not True:
            raise DetectorError(
                f"Model '{self._model}' is installed, but Ollama does not confirm image/vision support. "
                "Choose a model marked 'visión OK' or update Ollama and refresh the model list."
            )
        if self._model.startswith("qwen3-vl:"):
            try:
                version_response = self._client.get(
                    f"{self._base_url}/api/version", timeout=8.0
                )
                version_response.raise_for_status()
                version_text = str(version_response.json().get("version", ""))
                parts = [int(part) for part in re.findall(r"\d+", version_text)[:3]]
                version = tuple((parts + [0, 0, 0])[:3]) if parts else ()
            except (httpx.HTTPError, ValueError):
                version = ()
            if version and version < (0, 12, 7):
                raise DetectorError(
                    f"{self._model} requires Ollama 0.12.7 or newer; detected {version_text}. "
                    "Update Ollama, then refresh the model list."
                )

    def list_models(self) -> list[LocalModelInfo]:
        """List installed Ollama models and detect image support via /api/show."""
        try:
            response = self._client.get(f"{self._base_url}/api/tags", timeout=8.0)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise DetectorError(
                    f"The service at {self._base_url} returned 404 for Ollama's /api/tags. "
                    "Check that OLLAMA_BASE_URL points to a running Ollama server."
                ) from exc
            raise DetectorError(
                f"Ollama readiness check failed with HTTP {exc.response.status_code}: "
                f"{exc.response.text[:500]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise DetectorError(
                f"Cannot connect to Ollama at {self._base_url}: {exc}. "
                "Start Ollama and retry."
            ) from exc

        result: list[LocalModelInfo] = []
        for item in response.json().get("models", []):
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("model")
            if not name:
                continue
            try:
                detail = self._client.post(
                    f"{self._base_url}/api/show",
                    json={"model": name},
                    timeout=8.0,
                )
                detail.raise_for_status()
                capabilities = detail.json().get("capabilities", [])
                supports_vision = "vision" in capabilities
            except (httpx.HTTPError, ValueError):
                supports_vision = None
            result.append(LocalModelInfo(name=name, supports_vision=supports_vision))
        return result

    def detect(
        self,
        batch: FrameBatch,
        source_video: Path | str | None = None,
    ) -> list[Event]:
        images_b64 = [_image_to_b64_and_media_type(f.path)[0] for f in batch.frames]
        prompt = (
            SYSTEM_PROMPT
            + "\n\n"
            + USER_PROMPT_TEMPLATE.format(
                n=len(batch.frames),
                start=batch.start,
                end=batch.end,
                duration=batch.duration,
            )
            + _frame_timestamp_block(batch)
        )

        payload = {
            "model": self._model,
            "prompt": prompt,
            "images": images_b64,
            "stream": False,
            "format": "json",
            "options": {"num_ctx": self._num_ctx, "temperature": 0},
        }
        try:
            r = self._client.post(f"{self._base_url}/api/generate", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as exc:
            response_detail = ""
            response = getattr(exc, "response", None)
            if response is not None and response.text:
                response_detail = f" Server response: {response.text[:500]}"
                if "context size" in response.text.lower():
                    raise DetectorError(
                        f"Ollama rechazó el lote porque su contexto es insuficiente. "
                        f"El proyecto solicita {self._num_ctx} tokens; reduce FRAMES_PER_BATCH "
                        "o aumenta OLLAMA_NUM_CTX si el equipo tiene memoria suficiente."
                        f"{response_detail}"
                    ) from exc
            raise DetectorError(
                f"Ollama request failed: {exc}.{response_detail} "
                f"Make sure `ollama serve` is running and the model "
                f"'{self._model}' is pulled (`ollama pull {self._model}`)."
            ) from exc

        data = r.json()
        text = data.get("response", "")
        events = _parse_events_json(text, batch)
        if source_video:
            recovered = self._check_score_change(batch, Path(source_video))
            edge_goals = [
                event for event in events
                if event.event_type == EventType.GOAL
                and (event.timestamp - batch.start <= 2 or batch.end - event.timestamp <= 2)
            ]
            if recovered is None and edge_goals:
                extended = batch.model_copy(update={
                    "start": max(0.0, batch.start - 5),
                    "end": batch.end + 5,
                })
                recovered = self._check_score_change(extended, Path(source_video))
                if recovered:
                    events = [event for event in events if event not in edge_goals]
            if recovered:
                events = [e for e in events if e.event_type != EventType.GOAL
                          or abs(e.timestamp - recovered.timestamp) > 5]
                events.append(recovered)
        return events

    def _read_scores(self, video: Path, first: float, last: float) -> tuple[dict, dict] | None:
        images = _scoreboard_crops(video, first, last)
        if len(images) != 2:
            return None
        payload = {
            "model": self._model, "images": images,
            "prompt": (
                "Read the two football scoreboards in order. For each image return a JSON "
                "object mapping both three-letter team codes to their integer goals. Ignore "
                "the match clock. Return a JSON object with keys before and after. Use null "
                "if unreadable."
            ),
            "options": {"temperature": 0, "num_ctx": self._num_ctx, "num_predict": 150},
            "format": "json", "stream": False,
        }
        try:
            response = self._client.post(f"{self._base_url}/api/generate", json=payload)
            response.raise_for_status()
            pair = json.loads(response.json()["response"])
            before, after = pair["before"], pair["after"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None
        for score in (before, after):
            if not isinstance(score, dict) or len(score) != 2 or "PAL" not in score:
                return None
            if any(not re.fullmatch("[A-Z]{3}", team) or type(n) is not int
                   or not 0 <= n <= 99 for team, n in score.items()):
                return None
        if before.keys() != after.keys():
            return None
        return before, after

    def _check_score_change(self, batch: FrameBatch, video: Path) -> Event | None:
        if not 3 <= batch.duration <= 30:
            return None
        start, end = batch.start, batch.end
        pair = self._read_scores(video, start, end)
        if not pair:
            return None
        before, after = pair
        scoring_team = next(
            (team for team in before if after == {**before, team: before[team] + 1}),
            None,
        )
        if scoring_team is None:
            return None
        # Require two separate samples on either side of the change.
        lo, hi = start + 1, end - 1
        confirmation = self._read_scores(video, lo, hi)
        if confirmation is None and hi - lo >= 3:
            lo, hi = lo + 1, hi - 1
            confirmation = self._read_scores(video, lo, hi)
        if confirmation != pair:
            return None
        while hi - lo > 1:
            mid = lo + (hi - lo) // 2
            scores = self._read_scores(video, mid, mid + 1)
            if scores == pair:
                hi = mid + 1
                break
            if scores == (before, before):
                lo = mid + 1
            elif scores == (after, after):
                hi = mid
            elif scores is None:
                # The updated score can briefly appear before the celebration
                # hides it. Look for that frame before extending into the restart.
                finish = (lo + hi) / 2
                action_end = hi
                for offset in (2, 3, 4):
                    candidate = lo + offset
                    if candidate >= mid:
                        break
                    if self._read_scores(video, lo, candidate) == pair:
                        action_end = candidate + 0.25
                        finish = max(lo, action_end - 1.5)
                        break
                rival = next(team for team in before if team != "PAL")
                return Event(
                    timestamp=finish, action_start=max(0.0, lo - 5),
                    action_end=action_end, event_type=EventType.GOAL, importance=5,
                    teams=[scoring_team], description=(
                        f"Gol de {scoring_team} según el marcador "
                        f"(PAL {after['PAL']}-{after[rival]} {rival})."
                    ),
                )
            else:
                return None
        # The observed HUD updates about three seconds after the finish.
        finish = max(0.0, hi - 3)
        rival = next(team for team in before if team != "PAL")
        return Event(
            timestamp=finish, action_start=max(0.0, finish - 5),
            action_end=finish + 1.5, event_type=EventType.GOAL, importance=5,
            teams=[scoring_team], description=(
                f"Gol de {scoring_team} según el marcador (PAL {after['PAL']}-{after[rival]} {rival})."
            ),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _image_to_b64_and_media_type(path: str | None) -> tuple[str, str]:
    if not path:
        raise DetectorError("Frame has no on-disk path; cannot encode.")
    image_path = Path(path)
    suffix = image_path.suffix.lower()
    media_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix)
    if media_type is None:
        raise DetectorError(f"Unsupported frame image type: {suffix or '(none)'}")
    data = base64.standard_b64encode(image_path.read_bytes()).decode("ascii")
    return data, media_type


def _scoreboard_crops(video: Path, first: float, last: float) -> list[str]:
    """Crop before resizing. Only two PNGs are kept in memory per request."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg or not video.is_file():
        return []
    images = []
    for timestamp in (first, last):
        try:
            result = subprocess.run(
                [ffmpeg, "-nostdin", "-loglevel", "error", "-ss", f"{timestamp:.3f}",
                 "-i", str(video), "-vf",
                 "crop=iw*0.15:ih*0.14:iw*0.025:ih*0.025,scale=256:144:flags=neighbor",
                 "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"],
                check=True, capture_output=True, timeout=15, **hidden_subprocess_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if not result.stdout:
            return []
        images.append(base64.b64encode(result.stdout).decode("ascii"))
    return images


def _frame_timestamp_block(batch: FrameBatch) -> str:
    """Per-frame timestamp legend so the LLM can map images to seconds."""
    lines = ["", "Frame timestamps (in seconds):"]
    for i, f in enumerate(batch.frames):
        lines.append(f"  Frame {i + 1}: t={f.timestamp:.1f}s")
    return "\n".join(lines)


def _extract_text(response: Any) -> str:
    """Pull the text content out of an Anthropic Message response."""
    parts: list[str] = []
    for block in getattr(response, "content", []):
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    text = "\n".join(parts).strip()
    if not text:
        raise DetectorError("LLM returned an empty response.")
    return text


def _parse_events_json(text: str, batch: FrameBatch) -> list[Event]:
    """Robustly extract the events array from a possibly chatty LLM response."""
    for candidate in _json_candidates(text):
        try:
            data = json.loads(candidate)
            break
        except json.JSONDecodeError:
            continue
    else:
        raise DetectorError(f"Could not parse JSON from LLM response:\n{text[:500]}")

    if isinstance(data, list):
        raw_events = data
    else:
        raw_events = data.get("events", [])
    if not isinstance(raw_events, list):
        raise DetectorError("LLM JSON did not contain an 'events' list.")

    events: list[Event] = []
    for raw in raw_events:
        try:
            ev = _coerce_event(raw, batch)
            if ev is not None:
                events.append(ev)
        except Exception as exc:  # noqa: BLE001 - skip bad rows
            # Skip rows the LLM got wrong; don't fail the whole batch.
            print(f"  [warn] skipped malformed event: {exc}")
            continue
    return events


def _json_candidates(text: str) -> list[str]:
    """Return likely complete JSON snippets from a model response."""
    candidates = [text.strip()]

    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    candidates.extend(snippet.strip() for snippet in fenced)

    candidates.extend(_balanced_json_snippets(text, "{", "}"))
    candidates.extend(_balanced_json_snippets(text, "[", "]"))

    seen: set[str] = set()
    unique: list[str] = []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def _balanced_json_snippets(text: str, opener: str, closer: str) -> list[str]:
    """Extract complete top-level JSON-looking snippets without greedy regex."""
    snippets: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escape = False

    for i, char in enumerate(text):
        if escape:
            escape = False
            continue
        if char == "\\" and in_string:
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue

        if char == opener:
            if depth == 0:
                start = i
            depth += 1
        elif char == closer and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                snippets.append(text[start : i + 1])
                start = None

    return snippets


def _coerce_event(raw: dict[str, Any], batch: FrameBatch) -> Event | None:
    if "timestamp" not in raw or "event_type" not in raw:
        return None
    try:
        ts = float(raw["timestamp"])
    except (TypeError, ValueError):
        return None

    # Clamp timestamp to the batch window
    ts = max(batch.start, min(ts, batch.end))

    et_raw = str(raw["event_type"]).strip().lower()
    try:
        event_type = EventType(et_raw)
    except ValueError:
        # Map common misspellings
        aliases = {
            "shot": EventType.SHOT_ON_TARGET,
            "shot_saved": EventType.SAVE,
            "corner": EventType.OTHER,
            "foul": EventType.CONTROVERSIAL,
            "offside": EventType.OTHER,
        }
        event_type = aliases.get(et_raw, EventType.OTHER)

    try:
        importance = int(raw.get("importance", 3))
    except (TypeError, ValueError):
        importance = 3
    importance = max(1, min(5, importance))

    description = str(raw.get("description", "")).strip() or "Jugada destacada."
    if len(description) > 500:
        description = description[:497] + "..."

    players = raw.get("players") or []
    teams = raw.get("teams") or []
    if not isinstance(players, list):
        players = [str(players)]
    if not isinstance(teams, list):
        teams = [str(teams)]
    players = [str(p) for p in players][:10]
    teams = [str(t) for t in teams][:4]

    def _optional_time(key: str) -> float | None:
        value = raw.get(key)
        if value is None:
            return None
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return max(batch.start, min(parsed, batch.end))

    action_start = _optional_time("action_start")
    action_end = _optional_time("action_end")
    if action_start is not None and action_end is not None and action_end < action_start:
        action_start, action_end = action_end, action_start

    return Event(
        timestamp=ts,
        action_start=action_start,
        action_end=action_end,
        event_type=event_type,
        importance=importance,
        description=description,
        players=players,
        teams=teams,
    )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_backend(settings: Settings) -> VisionBackend:
    if settings.backend is Backend.CLAUDE:
        return ClaudeBackend(
            api_key=settings.anthropic_api_key or "",
            model=settings.claude_model,
        )
    if settings.backend is Backend.OLLAMA:
        return OllamaBackend(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            num_ctx=settings.ollama_num_ctx,
        )
    raise DetectorError(f"Unknown backend: {settings.backend}")
