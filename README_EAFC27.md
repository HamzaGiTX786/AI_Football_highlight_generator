# EA FC 27 Highlights — local prototype

This is an experimental adaptation of AI Football Highlight Generator for EA SPORTS FC gameplay recordings. It reads local MP4 files directly with FFmpeg; the full source video is not uploaded by the application.

## Current changes in this branch

- Prompts are rewritten for EA SPORTS FC gameplay, not television football broadcasts.
- Detection is visual-only. Audio is neither analyzed nor included in exported clips.
- The renderer uses FFmpeg `-an`, so output MP4 files contain no audio stream.
- The detector can return estimated `action_start` and `action_end` timestamps. The clip editor uses those estimates when available; otherwise it falls back to configurable padding.
- Closely spaced distinct event types are retained, then nearby clips can be merged instead of dropping all events within a 10-second window.
- Default sampling is 1 frame/second and 12 frames/request. These are starting values, not guaranteed-optimal settings.
- Ollama is the default backend so the first test can be run locally without API billing. Claude remains available if a user configures its API key.

## Windows setup

1. Install Python 3.11 or newer.
2. Install FFmpeg and FFprobe, e.g. `winget install Gyan.FFmpeg`. Open a new PowerShell window and verify `ffmpeg -version` and `ffprobe -version`.
3. Install Ollama from https://ollama.com/download/windows.
4. In PowerShell, download the vision model: `ollama pull qwen3-vl:8b-instruct-q4_K_M`. Qwen3-VL requires Ollama 0.12.7 or newer.
5. In this folder, create and activate a venv:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   Copy-Item .env.example .env
   ```

6. Run a short test recording first:

   ```powershell
   .\.venv\Scripts\python.exe -m football_highlights "D:\EAFC\test-match.mp4" --backend ollama --fps 1 --frames-per-batch 12
   ```

## Desktop interface

Double-click `Abrir_EA_FC_Highlights.bat` to open the Windows interface using the project's `.venv`. Choose an MP4 and a backend, analyze the recording, and review the list of detected goals. The app combines the listed goals in one silent MP4 at the location you choose. FFmpeg and FFprobe run without opening console windows.

You can also start it from PowerShell with:

```powershell
.\.venv\Scripts\python.exe -m football_highlights.gui
```

FFmpeg/FFprobe must be available on `PATH` unless the project-local full build is present. Ollama must be installed and running when selected. The app checks Ollama and the selected model before decoding the video. The GUI lists locally installed models and marks whether Ollama reports image support. Refresh the list with “Detectar modelos”. If needed, install the configured model with `ollama pull qwen3-vl:8b-instruct-q4_K_M`. The Ollama context defaults to 16,384 tokens. The Claude backend needs its Anthropic API key. You can cancel an analysis. Resuming an interrupted analysis is still planned.

For AV1 recordings, the app prefers the project-local FFmpeg Full build in `tools/ffmpeg-full` and selects its `libdav1d` decoder when available. The Essentials build may not support every AV1 sequence level. The local FFmpeg binaries are ignored by Git and are not source-code dependencies.

The MP4 remains on your disk. There is no 2 GB upload limit: FFmpeg reads it from its local path. Processing time depends on video duration, resolution, disk speed, GPU/VRAM, and model size.

## Hardware and performance

Ollama runs the selected vision model on the local PC using GPU VRAM where supported, with system RAM/CPU also involved. A 7B vision model can require several GB of VRAM/RAM, and actual speed depends on quantization and context size. Do not assume a specific speed until tested on the user's actual PC.

## ChatGPT plan usage integration

Not enabled in this prototype yet. OpenAI documents an official Sign in with ChatGPT flow for local open-source applications, including an optional permission for eligible ChatGPT plans to be used for Responses API requests. This requires implementing the official local OAuth/PKCE flow, securely storing refreshable credentials, checking the `chatgpt.tokens.use.direct` scope, discovering available models, and sending image inputs via the Responses API. It is not the same as an OpenAI API key. See:

- https://developers.openai.com/siwc/token-sharing-open-source/sign-in
- https://developers.openai.com/cookbook/articles/sign-in-with-chatgpt

The ChatGPT integration should be implemented as a separate provider only after this local Ollama-based pipeline is validated.

## Important limitations

This is a prototype, not a finished EA FC detector. The underlying vision model may miss goals/chances or misclassify gameplay frames. Action start/end estimates are model estimates, not ground-truth boundaries. Test with a short recording and review `output/events.json` before processing whole matches. The pipeline is not yet a robust resumable job runner; interrupted processing may need to be rerun.

## Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
