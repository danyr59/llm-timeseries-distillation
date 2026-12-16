# Datos del Proyecto (`data/`)

Esta carpeta guarda los conjuntos de datos de entrada (cuando se descargan en local) y los archivos que genera el sistema al ejecutarse.

---

## Conjuntos de datos utilizados

El proyecto trabaja con dos datasets abiertos:

### 1. Datos para el RAG (`time_series_generation.jsonl`)
- **Archivo local esperado:** `data/time_series_generation.jsonl` (~309,8 MB, cerca de 200.000 ejemplos).
- **Origen en Hugging Face:** [`Time-MQA/TSQA`](https://huggingface.co/datasets/Time-MQA/TSQA).
- **Para qué sirve:** se indexa en ChromaDB (`rag/maestro`) para que el Maestro busque las 50 series temporales originales más parecidas a lo que pide el usuario.
- **Versión ya indexada en Kaggle:** [`danielrangelsanch/rag-maestro`](https://www.kaggle.com/datasets/danielrangelsanch/rag-maestro).

### 2. Datos para entrenar a los Maestros (`TS_Dataset.jsonl`)
- **Archivo local esperado:** `data/TS_Dataset.jsonl` (~74,9 MB, 8.787 ejemplos).
- **Origen en Hugging Face:** [`mikeam/time-series-reasoning`](https://huggingface.co/datasets/mikeam/time-series-reasoning) (Merrill et al., 2024).
- **Para qué sirve:** entrenamiento supervisado (QLoRA en 4 bits) de los modelos Maestros (`Qwen2.5-7B`, `LLaMA-3.1-8B` y `Gemma-2-9B`).
- **Qué trae cada registro:** descripción en texto (`description`), características de la serie (`characteristics`), metadatos (`units`, `frequency`, `start`, `end`), código en Python y la serie numérica (`series`).
- **Copia en Kaggle:** [`danielrangelsanch/ts-dataset-jsonl`](https://www.kaggle.com/datasets/danielrangelsanch/ts-dataset-jsonl).

---

## Subcarpetas de salida del sistema

- **`synthetic/`**: aquí se guardan las series sintéticas generadas (`synthetic_series.csv`), la configuración JSON de cada corrida y las gráficas.
- **`checkpoints/`**: aquí se guardan los pesos de la red LSTM entrenada durante la validación.

> [!NOTE]
> Los archivos `.jsonl` son grandes (más de 70 MB), por eso están excluidos de Git en `.gitignore`. Puedes descargarlos directamente desde Hugging Face o desde los enlaces de Kaggle de arriba.
