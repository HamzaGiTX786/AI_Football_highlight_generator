# EA FC 27 Automatic Highlights

Aplicación experimental para Windows que detecta goles en grabaciones MP4 de EA SPORTS FC 27 y genera un recopilatorio sin audio. La interfaz incluye goles de ambos equipos. Con Ollama, el análisis se ejecuta en el ordenador.

Consulta [la guía de instalación](README_EAFC27.md). Una vez configurado el entorno, abre `Abrir_EA_FC_Highlights.bat` o ejecuta `.venv\Scripts\python.exe -m football_highlights.gui` desde PowerShell.

## Créditos y licencia

Esta adaptación parte de [AI Football Highlight Generator](https://github.com/HamzaGiTX786/AI_Football_highlight_generator), publicado por [Hamza (HamzaGiTX786)](https://github.com/HamzaGiTX786). Su proyecto aporta la base de muestreo de fotogramas, detección visual, selección de jugadas y montaje en MP4.

Esta adaptación añade una interfaz de Windows, detección de goles de videojuegos apoyada en el marcador y exportación silenciosa. Conserva la licencia [GNU GPL v3](LICENSE) del proyecto original. Es un proyecto independiente para grabaciones de EA SPORTS FC.
