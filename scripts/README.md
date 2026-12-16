# Scripts de Apoyo (`scripts/`)

En esta carpeta están los scripts de terminal para descargar los recursos del proyecto, construir la base RAG, verificar modelos y entrenar adaptadores LoRA de los modelos Maestros.

---

## Scripts disponibles

| Script | Qué hace | Ejemplo de uso |
| :--- | :--- | :--- |
| `download_assets.py` | Lee `.env` y descarga desde Kaggle la base RAG (`rag/maestro`) y el adaptador LoRA del Maestro configurado (`qwen`, `llama` o `gemma`). | `python scripts/download_assets.py` |
| `build_rag_from_jsonl.py` | Crea la base vectorial ChromaDB a partir del archivo JSONL de TSQA (`data/time_series_generation.jsonl`). Funciona en GPU, Apple Silicon (MPS) o CPU. | `python scripts/build_rag_from_jsonl.py` |
| `extraer_rag.py` | Permite hacer una consulta rápida a la base RAG para inspeccionar qué series originales recupera. | `python scripts/extraer_rag.py` |
| `setup_models.py` | Descarga y comprueba que los modelos base de Hugging Face estén disponibles. | `python scripts/setup_models.py` |
| `finetune_maestro.py` | Entrena el adaptador LoRA (4 bits) de un modelo Maestro desde la terminal. | Ver ejemplos abajo |

---

## Cómo usar `finetune_maestro.py`

Permite ajustar los modelos Maestros (`Qwen2.5-7B`, `LLaMA-3.1-8B`, `Gemma-2-9B` u otro modelo de Hugging Face) con QLoRA en 4 bits directamente desde consola:

```bash
# Entrenamiento estándar del Maestro Qwen (1 época)
python scripts/finetune_maestro.py --model qwen --epochs 1 --batch_size 2

# Entrenamiento de LLaMA indicando archivo de datos y carpeta de salida
python scripts/finetune_maestro.py --model llama --dataset data/TS_Dataset.jsonl --output_dir models/teacher_adapters/adapter_maestro_llama

# Prueba rápida con 500 muestras en Apple Silicon (MPS) o CPU sin 4 bits
python scripts/finetune_maestro.py --model qwen --max_samples 500 --no_4bit
```

### Parámetros principales
- `--model`: nombre corto (`qwen`, `llama`, `gemma`) o identificador completo de Hugging Face.
- `--dataset`: ruta al archivo `.jsonl` de entrenamiento (por ejemplo `data/TS_Dataset.jsonl`).
- `--output_dir`: carpeta donde se guardará el adaptador entrenado.
- `--epochs`: número de épocas (por defecto `1`).
- `--batch_size` y `--grad_accum`: tamaño de lote por paso (por defecto `2`) y acumulación de gradiente (por defecto `4`).
- `--lr`: tasa de aprendizaje (por defecto `2e-4`).
- `--max_seq_length`: longitud máxima de secuencia en tokens (por defecto `768`).
- `--lora_r` y `--lora_alpha`: rango y escala de LoRA (por defecto `16` y `32`).
- `--max_samples`: limita la cantidad de ejemplos (útil para hacer pruebas rápidas).
- `--no_4bit`: desactiva la cuantización en 4 bits si corres en Mac (MPS) o CPU.
- `--push_to_hub`: sube automáticamente el adaptador entrenado a tu cuenta de Hugging Face.
