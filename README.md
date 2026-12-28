# EA FC 27 Automatic Highlights

An experimental Windows app that detects goals from both teams in EA SPORTS FC 27 recordings and exports a silent MP4 highlight reel. With Ollama, the analysis runs locally on your computer.

Follow the [setup guide](README_EAFC27.md). Once the environment is ready, open `Abrir_EA_FC_Highlights.bat` or run `.venv\Scripts\python.exe -m football_highlights.gui` from PowerShell.

## Credits and license

This project builds on [AI Football Highlight Generator](https://github.com/HamzaGiTX786/AI_Football_highlight_generator) by [Hamza (HamzaGiTX786)](https://github.com/HamzaGiTX786), which provides the foundation for frame sampling, visual event detection, clip selection, and MP4 assembly.

This independent adaptation adds a Windows interface, scoreboard-assisted goal detection, and silent export for EA SPORTS FC recordings. It retains the original project's [GNU GPL v3 license](LICENSE).
