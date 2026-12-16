# Cuadernos de Kaggle (`notebooks_kaggle/`)

Aquí están los cuadernos Jupyter preparados para correr en **Kaggle** usando sus GPUs gratuitas (**NVIDIA Tesla T4 x2** o **Tesla P100 de 16 GB**).

---

## Listado de cuadernos

| Cuaderno | Qué hace | Datos que usa | Hardware recomendado | Tiempo aproximado |
| :--- | :--- | :--- | :--- | :--- |
| `00_crear_rag_kaggle.ipynb` | Construye e indexa la base vectorial ChromaDB (`rag/maestro`) a partir del corpus TSQA. | [`Time-MQA/TSQA`](https://huggingface.co/datasets/Time-MQA/TSQA) (`time_series_generation.jsonl`) | GPU T4 / P100 o CPU | ~10 – 15 min |
| `01_finetuning_maestro_qwen_kaggle.ipynb` | Entrena el adaptador LoRA (4 bits) del Maestro `Qwen/Qwen2.5-7B-Instruct`. | [`mikeam/time-series-reasoning`](https://huggingface.co/datasets/mikeam/time-series-reasoning) (`TS_Dataset.jsonl`) | GPU T4 / P100 (16 GB) | ~3 – 4 horas (1 época) |
| `02_finetuning_maestro_llama_kaggle.ipynb` | Entrena el adaptador LoRA (4 bits) del Maestro `meta-llama/Llama-3.1-8B-Instruct`. | [`mikeam/time-series-reasoning`](https://huggingface.co/datasets/mikeam/time-series-reasoning) (`TS_Dataset.jsonl`) | GPU T4 / P100 (16 GB) | ~3 – 4 horas (1 época) |
| `03_finetuning_maestro_gemma_kaggle.ipynb` | Entrena el adaptador LoRA (4 bits) del Maestro `google/gemma-2-9b-it`. | [`mikeam/time-series-reasoning`](https://huggingface.co/datasets/mikeam/time-series-reasoning) (`TS_Dataset.jsonl`) | GPU T4 / P100 (16 GB) | ~3,5 – 4,5 horas (1 época) |
| `orquestador_experimentos_kaggle.ipynb` | Corre en secuencia la matriz de pruebas de la tesis (9 escenarios × 6 perfiles = 54 corridas), liberando la memoria GPU entre etapas. | Base RAG + adaptadores en Kaggle | GPU T4 x2 / P100 (16 GB) | ~4,5 – 6 horas por bloque |

---

## Cómo configurarlos en Kaggle

1. **Subir el cuaderno:** en Kaggle entra a **Code** → **New Notebook** → **File** → **Import Notebook** y selecciona el archivo `.ipynb`.
2. **Activar GPU e Internet:** en el panel derecho (*Notebook options*), elige **GPU T4 x2** o **GPU P100** y activa **Internet on**.
3. **Añadir tus credenciales:** en el menú superior entra a **Add-ons** → **Secrets** y agrega:
   - `HF_TOKEN`: tu token de Hugging Face (necesario para descargar modelos con permiso previo como LLaMA 3.1 y Gemma 2).
   - `GITHUB_TOKEN` *(opcional)*: solo si clonas un repositorio privado.
4. **Guardar resultados:** todos los archivos, gráficas y adaptadores generados quedan en `/kaggle/working/`, listos para descargar o publicar como dataset en Kaggle.
