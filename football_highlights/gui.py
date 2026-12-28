"""Small Windows desktop interface for reviewing and exporting highlights."""

from __future__ import annotations

import queue
import json
import tempfile
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .config import Backend, Settings
from .curation import curate
from .detector import OllamaBackend, get_backend
from .models import Clip, Event, EventType
from .renderer import render_highlights
from .sampler import (
    AnalysisCancelledError,
    batch_frames,
    get_duration_seconds,
    sample_frames,
)


def _format_time(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


_PREFERENCES = Path(__file__).resolve().parent.parent / ".gui_preferences.json"


def _read_dark_mode() -> bool:
    try:
        return json.loads(_PREFERENCES.read_text(encoding="utf-8")).get("dark_mode") is True
    except (OSError, ValueError, AttributeError):
        return False


def _save_dark_mode(enabled: bool) -> None:
    _PREFERENCES.write_text(json.dumps({"dark_mode": enabled}), encoding="utf-8")


def _format_eta(seconds: float) -> str:
    seconds = max(0, int(seconds))
    minutes, remaining_seconds = divmod(seconds, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {remaining_seconds:02d} s"
    return f"{remaining_seconds} s"


class HighlightsApp:
    """Tkinter UI that keeps the existing analysis pipeline intact."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("EA FC 27 – Automatic Highlights")
        self.root.geometry("940x610")
        self.root.minsize(760, 480)

        self.settings = Settings.from_env()
        self.style = ttk.Style(self.root)
        self._base_theme = "clam"
        self.style.theme_use(self._base_theme)
        self._dark_mode = _read_dark_mode()
        self.video_path = tk.StringVar()
        self.backend = tk.StringVar(value=self.settings.backend.value)
        self.model = tk.StringVar(value=self.settings.ollama_model)
        self.model_status = tk.StringVar(value="Consultando modelos locales…")
        self.status = tk.StringVar(value="Elige una grabación MP4 para empezar.")
        self._messages: queue.Queue[tuple[str, object]] = queue.Queue()
        self._busy = False
        self._cancel_requested = threading.Event()
        self._clips: list[Clip] = []
        self._events: list[Event] = []
        self._model_by_label: dict[str, str] = {}

        self._build_ui()
        self._apply_theme()
        self.root.after(100, self._drain_messages)
        self.root.after(250, self._refresh_models)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=16)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(
            header,
            text="EA FC 27 – Automatic Highlights",
            font=("Segoe UI", 17, "bold"),
        ).pack(side="left", anchor="w")
        self.theme_button = ttk.Button(
            header,
            text="☀ Oscuro",
            width=12,
            command=self._toggle_theme,
            style="Theme.TButton",
        )
        self.theme_button.pack(side="right", padx=(12, 0))
        ttk.Label(
            outer,
            text="Analiza una grabación, revisa los momentos y exporta un vídeo sin audio.",
        ).pack(anchor="w", pady=(2, 14))

        file_row = ttk.Frame(outer)
        file_row.pack(fill="x", pady=(0, 8))
        ttk.Label(file_row, text="Vídeo:").pack(side="left")
        ttk.Entry(file_row, textvariable=self.video_path).pack(
            side="left", fill="x", expand=True, padx=8
        )
        self.browse_button = ttk.Button(file_row, text="Elegir MP4…", command=self._browse)
        self.browse_button.pack(side="left")

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(0, 10))
        ttk.Label(controls, text="Proveedor:").pack(side="left")
        self.backend_box = ttk.Combobox(
            controls,
            textvariable=self.backend,
            values=[Backend.OLLAMA.value, Backend.CLAUDE.value],
            state="readonly",
            width=12,
        )
        self.backend_box.pack(side="left", padx=8)
        self.analyze_button = ttk.Button(
            controls, text="Analizar partido", command=self._start_analysis
        )
        self.analyze_button.pack(side="left")
        self.cancel_button = ttk.Button(
            controls,
            text="Cancelar análisis",
            command=self._request_cancel,
            state="disabled",
        )
        self.cancel_button.pack(side="left", padx=8)
        self.export_button = ttk.Button(
            controls,
            text="Exportar recopilatorio…",
            command=self._start_export,
            state="disabled",
        )
        self.export_button.pack(side="left", padx=8)

        model_row = ttk.Frame(outer)
        model_row.pack(fill="x", pady=(0, 10))
        ttk.Label(model_row, text="Modelo local:").pack(side="left")
        self.model_box = ttk.Combobox(
            model_row,
            textvariable=self.model,
            values=(),
            state="normal",
            width=38,
        )
        self.model_box.pack(side="left", padx=8)
        self.model_refresh_button = ttk.Button(
            model_row, text="Detectar modelos", command=self._refresh_models
        )
        self.model_refresh_button.pack(side="left")
        ttk.Label(model_row, textvariable=self.model_status).pack(side="left", padx=8)

        ttk.Label(
            outer,
            text="Momentos del recopilatorio (se exportan todos juntos en un único MP4):",
        ).pack(
            anchor="w", pady=(4, 5)
        )

        # Reserve the footer before the expanding table so short windows cannot
        # push the analysis/export status and ETA below the visible area.
        self.status_label = ttk.Label(outer, textvariable=self.status, wraplength=890)
        self.status_label.pack(side="bottom", anchor="w")
        self.progress = ttk.Progressbar(outer, mode="determinate", maximum=100)
        self.progress.pack(side="bottom", fill="x", pady=(12, 4))

        table_frame = ttk.Frame(outer)
        table_frame.pack(fill="both", expand=True)
        columns = ("start", "end", "type", "importance", "description")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", height=12)
        headings = {
            "start": ("Inicio", 70),
            "end": ("Fin", 70),
            "type": ("Tipo", 125),
            "importance": ("Importancia", 85),
            "description": ("Descripción", 420),
        }
        for key, (label, width) in headings.items():
            self.table.heading(key, text=label)
            self.table.column(key, width=width, minwidth=55, stretch=(key == "description"))
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _toggle_theme(self) -> None:
        self._dark_mode = not self._dark_mode
        self._apply_theme()
        try:
            _save_dark_mode(self._dark_mode)
        except OSError:
            messagebox.showwarning("Preferencia", "No se pudo guardar el modo de pantalla.")

    def _apply_theme(self) -> None:
        self.style.theme_use(self._base_theme)
        if self._dark_mode:
            background = "#1e1e1e"
            surface = "#292a2d"
            field = "#333438"
            foreground = "#f1f1f1"
            muted = "#b7b9bd"
            border = "#484a4f"
            hover = "#3b3d42"
            selected = "#245b85"
            accent = "#4da3e6"
        else:
            background = "#f0f0f0"
            surface = "#f4f4f4"
            field = "#ffffff"
            foreground = "#111111"
            muted = "#686868"
            border = "#b8b8b8"
            hover = "#e5e5e5"
            selected = "#0078d7"
            accent = "#0078d7"

        self.root.configure(background=background)
        self.style.configure("TFrame", background=background)
        self.style.configure("TLabel", background=background, foreground=foreground)
        self.style.configure(
            "TButton",
            background=surface,
            foreground=foreground,
            bordercolor=border,
            lightcolor=surface,
            darkcolor=border,
            padding=(6, 3),
            font=("Segoe UI", 9),
        )
        self.style.map(
            "TButton",
            background=[("disabled", surface), ("pressed", hover), ("active", hover)],
            foreground=[("disabled", muted), ("!disabled", foreground)],
        )
        self.style.configure(
            "Theme.TButton",
            background=surface,
            foreground=foreground,
            bordercolor=accent,
            padding=(6, 3),
            font=("Segoe UI", 9),
        )
        self.style.map(
            "Theme.TButton",
            background=[("pressed", hover), ("active", hover)],
            foreground=[("!disabled", foreground)],
        )
        self.style.configure(
            "TEntry",
            fieldbackground=field,
            foreground=foreground,
            bordercolor=border,
        )
        self.style.configure(
            "TCombobox",
            fieldbackground=field,
            background=surface,
            foreground=foreground,
            arrowcolor=foreground,
            bordercolor=border,
        )
        self.style.map(
            "TCombobox",
            fieldbackground=[("readonly", field), ("disabled", surface)],
            foreground=[("disabled", muted), ("!disabled", foreground)],
            selectbackground=[("readonly", field)],
            selectforeground=[("readonly", foreground)],
        )
        self.style.configure(
            "Treeview",
            background=field,
            fieldbackground=field,
            foreground=foreground,
            bordercolor=border,
            rowheight=22,
        )
        self.style.map(
            "Treeview",
            background=[("selected", selected)],
            foreground=[("selected", "#ffffff")],
        )
        self.style.configure(
            "Treeview.Heading",
            background=surface,
            foreground=foreground,
            bordercolor=border,
            padding=(4, 3),
        )
        self.style.map(
            "Treeview.Heading",
            background=[("active", hover)],
            foreground=[("active", foreground)],
        )
        self.style.configure(
            "Vertical.TScrollbar",
            background=surface,
            troughcolor=background,
            arrowcolor=foreground,
            bordercolor=border,
        )
        self.style.configure(
            "Horizontal.TProgressbar",
            background=accent,
            troughcolor=surface,
            bordercolor=surface,
            lightcolor=accent,
            darkcolor=accent,
        )
        self.root.option_add("*TCombobox*Listbox.background", field)
        self.root.option_add("*TCombobox*Listbox.foreground", foreground)
        self.root.option_add("*TCombobox*Listbox.selectBackground", selected)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
        self.theme_button.configure(
            text="☾ Claro" if self._dark_mode else "☀ Oscuro"
        )

    def _browse(self) -> None:
        selected = filedialog.askopenfilename(
            title="Selecciona una grabación de EA FC",
            filetypes=[("Vídeos MP4", "*.mp4"), ("Todos los archivos", "*.*")],
        )
        if selected:
            self.video_path.set(selected)

    def _set_busy(self, busy: bool, cancellable: bool = False) -> None:
        self._busy = busy
        state = "disabled" if busy else "normal"
        self.browse_button.configure(state=state)
        self.analyze_button.configure(state=state)
        self.backend_box.configure(state="disabled" if busy else "readonly")
        self.model_box.configure(state="disabled" if busy else "normal")
        self.model_refresh_button.configure(state="disabled" if busy else "normal")
        self.export_button.configure(
            state="normal" if not busy and self._clips else "disabled"
        )
        self.cancel_button.configure(
            state="normal" if busy and cancellable else "disabled"
        )

    def _request_cancel(self) -> None:
        if not self._busy or self._cancel_requested.is_set():
            return
        if messagebox.askyesno(
            "Cancelar análisis",
            "¿Seguro que quieres cancelar el análisis actual?",
        ):
            self._cancel_requested.set()
            self.cancel_button.configure(state="disabled")
            self.status.set(
                "Cancelación solicitada; se detendrá la extracción o terminará el lote actual…"
            )

    def _start_analysis(self) -> None:
        video = Path(self.video_path.get()).expanduser()
        if not video.is_file():
            messagebox.showerror("No se encuentra el vídeo", "Selecciona un archivo MP4 válido.")
            return
        self._clear_table()
        self.progress.configure(value=0, maximum=100)
        self.status.set("Preparando análisis…")
        self._cancel_requested.clear()
        self._set_busy(True, cancellable=True)
        self.settings.backend = Backend(self.backend.get())
        model_value = self.model.get().strip()
        if self.settings.backend is Backend.OLLAMA:
            self.settings.ollama_model = self._model_by_label.get(model_value, model_value)
        threading.Thread(target=self._analyze, args=(video,), daemon=True).start()

    def _refresh_models(self) -> None:
        if self._busy:
            return
        self.model_status.set("Consultando Ollama…")
        self.model_refresh_button.configure(state="disabled")
        threading.Thread(target=self._load_models, daemon=True).start()

    def _load_models(self) -> None:
        try:
            backend = OllamaBackend(
                self.settings.ollama_base_url,
                self.settings.ollama_model,
            )
            models = backend.list_models()
            self._messages.put(("models_done", models))
        except Exception as exc:  # noqa: BLE001 - model discovery is best-effort
            self._messages.put(("models_error", str(exc)))

    def _analyze(self, video: Path) -> None:
        try:
            duration = get_duration_seconds(video)
            backend = get_backend(self.settings)
            self._messages.put(("status", "Comprobando Ollama/modelo antes de extraer fotogramas…"))
            backend.validate()
            progress_points: deque[tuple[float, float]] = deque(maxlen=6)

            def report_sampling_progress(fraction: float) -> None:
                if self._cancel_requested.is_set():
                    raise AnalysisCancelledError("Analysis cancelled by user.")
                now = time.monotonic()
                progress_points.append((now, fraction))
                eta = None
                if (
                    len(progress_points) >= 2
                    and fraction >= 0.03
                    and now - progress_points[0][0] >= 1.0
                ):
                    elapsed = now - progress_points[0][0]
                    advanced = fraction - progress_points[0][1]
                    speed = advanced / elapsed
                    if speed > 0:
                        eta = (1.0 - fraction) / speed
                self._messages.put(("sampling_progress", (fraction, eta)))

            self._messages.put(("sampling_start", f"Duración: {duration / 60:.1f} min. Midiendo velocidad de extracción…"))
            with tempfile.TemporaryDirectory(prefix="football_frames_") as tmp:
                frames = sample_frames(
                    video,
                    fps=self.settings.sample_fps,
                    output_dir=tmp,
                    frame_width=self.settings.frame_width,
                    jpeg_quality=self.settings.jpeg_quality,
                    progress_callback=report_sampling_progress,
                    duration_seconds=duration,
                    cancel_check=self._cancel_requested.is_set,
                )
                self._messages.put(("sampling_done", len(frames)))
                if not frames:
                    raise RuntimeError("FFmpeg no extrajo fotogramas; comprueba el vídeo.")
                batches = batch_frames(frames, batch_size=self.settings.frames_per_batch)
                events: list[Event] = []
                total = len(batches)
                batch_durations: deque[float] = deque(maxlen=5)
                for index, batch in enumerate(batches, start=1):
                    if self._cancel_requested.is_set():
                        raise AnalysisCancelledError("Analysis cancelled by user.")
                    batch_started = time.monotonic()
                    events.extend(backend.detect(batch, source_video=video))
                    batch_durations.append(time.monotonic() - batch_started)
                    eta = sum(batch_durations) / len(batch_durations) * (total - index)
                    self._messages.put(("progress", (index * 100 / total, index, total, eta)))

                if self._cancel_requested.is_set():
                    raise AnalysisCancelledError("Analysis cancelled by user.")

            events = [event for event in events if event.event_type == EventType.GOAL]
            clips = curate(
                events,
                min_importance=self.settings.min_importance,
                padding_before=self.settings.padding_before,
                padding_after=self.settings.padding_after,
                video_duration=duration,
            )
            self._messages.put(("analysis_done", (video, events, clips)))
        except AnalysisCancelledError:
            self._messages.put(("analysis_cancelled", None))
        except Exception as exc:  # noqa: BLE001 - display pipeline failures in the UI
            self._messages.put(("error", str(exc)))

    def _start_export(self) -> None:
        clips = list(self._clips)
        if not clips:
            messagebox.showinfo("Sin momentos", "Analiza un vídeo para detectar momentos antes de exportar.")
            return
        video = Path(self.video_path.get()).expanduser()
        output_path = filedialog.asksaveasfilename(
            title="Elige dónde guardar el recopilatorio",
            initialdir=str(video.parent),
            initialfile=f"highlights_{datetime.now():%Y%m%d_%H%M%S}.mp4",
            defaultextension=".mp4",
            filetypes=[("Vídeo MP4", "*.mp4")],
        )
        if not output_path:
            return
        self._set_busy(True)
        self.progress.configure(mode="determinate", maximum=100, value=0)
        self.status.set("Exportando vídeo sin audio; calculando estimación…")
        threading.Thread(
            target=self._export,
            args=(video, clips, Path(output_path)),
            daemon=True,
        ).start()

    def _export(self, video: Path, clips: list[Clip], output_path: Path) -> None:
        try:
            progress_points: deque[tuple[float, float]] = deque(maxlen=6)

            def report_export_progress(fraction: float) -> None:
                now = time.monotonic()
                progress_points.append((now, fraction))
                eta = None
                if len(progress_points) >= 2:
                    elapsed = now - progress_points[0][0]
                    advanced = fraction - progress_points[0][1]
                    if elapsed >= 0.5 and advanced > 0:
                        speed = advanced / elapsed
                        if speed > 0:
                            eta = (1.0 - fraction) / speed
                self._messages.put(("export_progress", (fraction, eta)))

            final_path = render_highlights(
                video,
                clips,
                output_path.parent,
                output_path=output_path,
                progress_callback=report_export_progress,
            )
            self._messages.put(("export_done", final_path))
        except Exception as exc:  # noqa: BLE001 - display pipeline failures in the UI
            self._messages.put(("error", str(exc)))

    def _clear_table(self) -> None:
        for row in self.table.get_children():
            self.table.delete(row)
        self._clips = []
        self._events = []
        self.export_button.configure(state="disabled")

    def _show_clips(self, events: list[Event], clips: list[Clip]) -> None:
        self._events = events
        self._clips = clips
        for index, clip in enumerate(clips):
            row = f"clip-{index}"
            self.table.insert(
                "",
                "end",
                iid=row,
                values=(
                    _format_time(clip.start),
                    _format_time(clip.end),
                    clip.event_type.value,
                    str(clip.importance),
                    clip.description,
                ),
            )
        self.export_button.configure(state="normal" if clips else "disabled")

    def _drain_messages(self) -> None:
        try:
            while True:
                kind, payload = self._messages.get_nowait()
                if kind == "status":
                    self.status.set(str(payload))
                elif kind == "sampling_start":
                    self.progress.stop()
                    self.progress.configure(mode="determinate", maximum=100, value=0)
                    self.status.set(str(payload))
                elif kind == "sampling_progress":
                    fraction, eta = payload
                    self.progress.configure(value=fraction * 100)
                    if eta is None:
                        detail = "calculando estimación…"
                    else:
                        detail = f"aprox. {_format_eta(eta)} restantes; ajustando según velocidad"
                    self.status.set(f"Extrayendo fotogramas ({fraction:.0%}) — {detail}")
                elif kind == "sampling_done":
                    self.progress.stop()
                    self.progress.configure(mode="determinate", maximum=100, value=0)
                    self.status.set(f"Fotogramas extraídos: {payload}. Analizando…")
                elif kind == "models_done":
                    models = payload
                    labels = []
                    self._model_by_label = {}
                    current_name = self.settings.ollama_model
                    selected_label = None
                    compatible_count = 0
                    for model in models:
                        if model.supports_vision is True:
                            suffix = "visión OK"
                            compatible_count += 1
                        elif model.supports_vision is False:
                            suffix = "sin visión"
                        else:
                            suffix = "compatibilidad desconocida"
                        label = f"{model.name} — {suffix}"
                        labels.append(label)
                        self._model_by_label[label] = model.name
                        if model.name == current_name:
                            selected_label = label
                    self.model_box.configure(values=labels)
                    if selected_label:
                        self.model.set(selected_label)
                    if models:
                        self.model_status.set(f"{compatible_count} modelo(s) compatible(s) con imágenes")
                    else:
                        self.model_status.set("No hay modelos locales; escribe uno o descárgalo con Ollama")
                    self.model_refresh_button.configure(state="normal")
                elif kind == "models_error":
                    self.model_status.set("Ollama no responde; puedes escribir un modelo manualmente")
                    self.model_refresh_button.configure(state="normal")
                elif kind == "progress":
                    value, index, total, eta = payload
                    self.progress.configure(value=value)
                    self.status.set(
                        f"Analizando lote {index} de {total} — aprox. "
                        f"{_format_eta(eta)} restantes; ajustando según velocidad reciente."
                    )
                elif kind == "analysis_done":
                    _video, events, clips = payload
                    self._show_clips(events, clips)
                    self.progress.configure(value=100)
                    self.status.set(f"Análisis terminado: {len(events)} evento(s), {len(clips)} clip(s) para revisar.")
                    self._cancel_requested.clear()
                    self._set_busy(False)
                    if not clips:
                        messagebox.showinfo("Sin momentos destacados", "No se detectaron clips que superen el umbral actual.")
                elif kind == "analysis_cancelled":
                    self.progress.stop()
                    self.progress.configure(mode="determinate", maximum=100, value=0)
                    self.status.set("Análisis cancelado. Puedes iniciar otro cuando quieras.")
                    self._cancel_requested.clear()
                    self._set_busy(False)
                elif kind == "export_progress":
                    fraction, eta = payload
                    self.progress.configure(value=fraction * 100)
                    detail = (
                        "calculando estimación…"
                        if eta is None
                        else f"aprox. {_format_eta(eta)} restantes; ajustando según velocidad"
                    )
                    self.status.set(f"Exportando vídeo ({fraction:.0%}) — {detail}")
                elif kind == "export_done":
                    final_path = payload
                    self.progress.configure(value=100)
                    self.status.set(f"Exportación terminada: {final_path}")
                    self._set_busy(False)
                    messagebox.showinfo("Exportación completada", f"Vídeo:\n{final_path}")
                elif kind == "error":
                    self.status.set("La operación no pudo completarse.")
                    self.progress.stop()
                    self.progress.configure(mode="determinate", value=0)
                    self._cancel_requested.clear()
                    self._set_busy(False)
                    messagebox.showerror("Error", str(payload))
        except queue.Empty:
            pass
        self.root.after(100, self._drain_messages)


def main() -> None:
    root = tk.Tk()
    HighlightsApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
