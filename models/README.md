# Modelos y Adaptadores (`models/`)

En esta carpeta se guardan los pesos de los modelos base (si los descargas en local) y los adaptadores LoRA usados por el Maestro y el Estudiante:

- `models/teacher_adapters/`: adaptadores LoRA ya entrenados para los Maestros (`qwen`, `llama` y `gemma`). Se descargan automáticamente ejecutando `python scripts/download_assets.py`.
- `models/student_lora/`: adaptadores temporales que se crean cuando el Estudiante aprende de los ejemplos del Maestro en cada corrida.
- `models/profesor/` y `models/student/`: carpetas opcionales por si guardas copias locales de los modelos base.

> [!NOTE]
> Los archivos pesados de pesos (`.safetensors`, `.bin`, `.pt`) están ignorados en `.gitignore` para no sobrecargar el repositorio de GitHub. Se descargan cuando hacen falta usando los scripts del proyecto.
