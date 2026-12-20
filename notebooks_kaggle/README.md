# Cuadernos de Kaggle (`notebooks_kaggle/`)

Aquí están los cuadernos Jupyter preparados para correr en **Kaggle** usando sus GPUs gratuitas (**NVIDIA Tesla T4 x2** o **Tesla P100 de 16 GB**).

> **¿Por qué conviene probar el sistema en Kaggle?**  
> Porque Kaggle ofrece GPUs NVIDIA con soporte completo de cuantización en 4 bits (`bitsandbytes`), donde todo el sistema corre de forma estable usando menos de 7,20 GB de VRAM y sin descargar modelos pesados a tu computadora. En local, si tu PC **no tiene GPU NVIDIA**, PyTorch cae automáticamente a **CPU** (donde la inferencia es muy lenta), y en Mac Apple Silicon corre sin cuantización 4-bit (exigiendo mucha RAM para 7B–9B).

---

## ¿Qué cuaderno usar?

- **Si quieres probar el sistema con tu propia consulta (recomendado):** usa **`demo_consulta_libre_kaggle.ipynb`**. En la Celda 1 modificas la variable `PROMPT_USUARIO`, eliges los nombres completos de `TEACHER_MODEL_ID` y `STUDENT_MODEL_ID` (y, si entrenaste un Maestro aparte, su ruta en `CUSTOM_TEACHER_ADAPTER_PATH`) y haces clic en **Run All**.
- **Si quieres reproducir en lote los 54 experimentos fijos de la tesis** (los 9 escenarios $E_1\text{–}E_9$ sobre los 6 perfiles $P_1\text{–}P_6$): usa **`orquestador_experimentos_kaggle.ipynb`**.

---

## Listado de cuadernos

| Cuaderno | Qué hace | Datos que usa | Hardware recomendado | Tiempo aproximado |
| :--- | :--- | :--- | :--- | :--- |
| **`demo_consulta_libre_kaggle.ipynb`** *(recomendado para pruebas)* | Ejecuta una consulta libre editando la variable `PROMPT_USUARIO`, genera las series sintéticas, muestra gráficas y empaqueta los resultados en ZIP. | Descarga automática del RAG y del adaptador desde Kaggle | GPU T4 x2 / P100 (16 GB) | ~10 – 20 min |
| `orquestador_experimentos_kaggle.ipynb` | Corre en lote la matriz fija de la tesis (9 escenarios × 6 perfiles = 54 corridas), liberando memoria GPU entre etapas. | Base RAG + adaptadores en Kaggle | GPU T4 x2 / P100 (16 GB) | ~4,5 – 6 horas por bloque |
| `00_crear_rag_kaggle.ipynb` | Construye e indexa la base vectorial ChromaDB (`rag/maestro`) a partir del corpus TSQA. | [`Time-MQA/TSQA`](https://huggingface.co/datasets/Time-MQA/TSQA) (`time_series_generation.jsonl`) | GPU T4 / P100 o CPU | ~10 – 15 min |
| `01_finetuning_maestro_qwen_kaggle.ipynb` | Entrena el adaptador LoRA (4 bits) del Maestro `Qwen/Qwen2.5-7B-Instruct`. | [`mikeam/time-series-reasoning`](https://huggingface.co/datasets/mikeam/time-series-reasoning) (`TS_Dataset.jsonl`) | GPU T4 / P100 (16 GB) | ~3 – 4 horas (1 época) |
| `02_finetuning_maestro_llama_kaggle.ipynb` | Entrena el adaptador LoRA (4 bits) del Maestro `meta-llama/Llama-3.1-8B-Instruct`. | [`mikeam/time-series-reasoning`](https://huggingface.co/datasets/mikeam/time-series-reasoning) (`TS_Dataset.jsonl`) | GPU T4 / P100 (16 GB) | ~3 – 4 horas (1 época) |
| `03_finetuning_maestro_gemma_kaggle.ipynb` | Entrena el adaptador LoRA (4 bits) del Maestro `google/gemma-2-9b-it`. | [`mikeam/time-series-reasoning`](https://huggingface.co/datasets/mikeam/time-series-reasoning) (`TS_Dataset.jsonl`) | GPU T4 / P100 (16 GB) | ~3,5 – 4,5 horas (1 época) |

---

## Cómo configurarlos en Kaggle

1. **Subir el cuaderno:** en Kaggle entra a **Code** → **New Notebook** → **File** → **Import Notebook** y selecciona el archivo `.ipynb` (para probar el proyecto con tu propia consulta, elige `demo_consulta_libre_kaggle.ipynb`).
2. **Activar GPU e Internet:** en el panel derecho (*Notebook options*), elige **GPU T4 x2** o **GPU P100** y activa **Internet on**.
3. **Añadir tus credenciales:** en el menú superior entra a **Add-ons** → **Secrets** y agrega:
   - `HF_TOKEN`: tu token de Hugging Face (necesario para modelos con permiso previo como LLaMA 3.1 y Gemma 2; Qwen funciona incluso sin token).
   - `GITHUB_TOKEN` *(opcional)*: solo si el repositorio fuera privado.
4. **Editar tu consulta y modelos (en `demo_consulta_libre_kaggle.ipynb`):** en la Celda 1 ajusta `PROMPT_USUARIO`, `TEACHER_MODEL_ID` (ej. `"Qwen/Qwen2.5-7B-Instruct"`, `"meta-llama/Llama-3.1-8B-Instruct"` o `"google/gemma-2-9b-it"`), `STUDENT_MODEL_ID` (ej. `"Qwen/Qwen2.5-1.5B-Instruct"`, `"meta-llama/Llama-3.2-1B-Instruct"` o `"google/gemma-2-2b-it"`), y si entrenaste otro Maestro aparte añade tu dataset en **+ Add Input** y pon su ruta en `CUSTOM_TEACHER_ADAPTER_PATH`. Luego haz clic en **Run All**.
5. **Descargar resultados:** todos los archivos, gráficas y modelos generados quedan en `/kaggle/working/`, listos para descargar desde la interfaz de Kaggle.
