# Sistema de Destilación de Conocimiento en LLMs para Series Temporales Sintéticas

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-orange.svg)](https://huggingface.co/)
[![Kaggle](https://img.shields.io/badge/Kaggle-GPU%20T4%20%2F%20P100-20BEFF.svg)](https://www.kaggle.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Repositorio del proyecto de grado:
**«Sistema de Destilación de Conocimiento en Modelos de Lenguaje Grandes para la Producción de Datos Sintéticos para el Entrenamiento de Modelos de Predicción de Series Temporales»** (Ingeniería de Sistemas, Universidad de Los Andes).

La idea central del proyecto es sencilla: usar un modelo de lenguaje grande (**Maestro**, de 7B a 9B) apoyado en una base de datos de ejemplos reales (RAG) para entrenar rápidamente a un modelo pequeño (**Estudiante**, de 1B a 2B) con LoRA, de modo que pueda generar series temporales sintéticas largas, con valores físicamente válidos y útiles para entrenar modelos predictivos como una red LSTM. Todo corre en una sola GPU con un consumo máximo de **7,20 GB de VRAM**, **0 % de valores `NaN`** y **100 % de respeto a los límites físicos** definidos para cada dominio.

---

## Cómo funciona el sistema

Para evitar que el modelo pequeño invente escalas imposibles o sature la memoria de la tarjeta gráfica, el proceso se divide en cuatro etapas consecutivas (liberando la memoria de la GPU al pasar de una a otra):

```text
[Consulta del usuario en lenguaje natural]
              │
              ▼
    ┌──────────────────────────────────────────────┐
    │  1. MÓDULO I — Interpretación y RAG          │
    │  • El Maestro (7B–9B) lee la consulta y      │
    │    genera un plan JSON con reglas y límites  │
    │  • Busca 50 series originales parecidas en   │
    │    ChromaDB (corpus TSQA)                    │
    └──────────────────────────────────────────────┘
              │  (Plan JSON + series temporales)
              ▼  (Se libera la memoria del Maestro)
    ┌──────────────────────────────────────────────┐
    │  2. MÓDULO II — Destilación ligera (LoRA)    │
    │  • Entrena adaptadores ligeros para el       │
    │    Estudiante (1B–2B) con los ejemplos del   │
    │    Maestro (funciona intra e inter-familia)  │
    └──────────────────────────────────────────────┘
              │  (Modelo Estudiante con LoRA)
              ▼
    ┌──────────────────────────────────────────────┐
    │  3. MÓDULO III — Generación sintética        │
    │  • Separa forma y escala: el modelo genera   │
    │    la silueta entre 0 y 1 y luego se escala  │
    │    exactamente al rango [ymin, ymax]         │
    │  • Genera el lote completo (20 × 400 puntos) │
    └──────────────────────────────────────────────┘
              │  (synthetic_series.csv)
              ▼
    ┌──────────────────────────────────────────────┐
    │  4. MÓDULO IV — Validación y control         │
    │  • Entrena una LSTM y calcula R², RMSE,      │
    │    MAE y MAPE                                │
    │  • Revisa límites, anomalías y emite un      │
    │    dictamen final (Módulo Juez)              │
    └──────────────────────────────────────────────┘
```

---

## Conjuntos de datos utilizados

El proyecto usa dos conjuntos de datos abiertos con funciones distintas:

1. **Datos para entrenar a los modelos Maestros (`TS_Dataset.jsonl`):**
   - **Origen:** [`mikeam/time-series-reasoning`](https://huggingface.co/datasets/mikeam/time-series-reasoning) en Hugging Face (Merrill et al., 2024).
   - **Contenido:** 8.787 ejemplos (~74,9 MB) con descripciones en lenguaje natural, características de cada serie, código generador y datos numéricos.
   - **Uso:** ajuste supervisado (QLoRA en 4 bits) para que los modelos base de 7B a 9B (Qwen 2.5, LLaMA 3.1 y Gemma 2) entiendan mejor cómo trabajar con series temporales.
   - **Copia lista en Kaggle:** [`danielrangelsanch/ts-dataset-jsonl`](https://www.kaggle.com/datasets/danielrangelsanch/ts-dataset-jsonl).

2. **Datos para la búsqueda de ejemplos reales en el RAG (`time_series_generation.jsonl`):**
   - **Origen:** [`Time-MQA/TSQA`](https://huggingface.co/datasets/Time-MQA/TSQA) en Hugging Face.
   - **Contenido:** cerca de 200.000 ejemplos y series reales (~309,8 MB) de distintos temas (salud, energía, finanzas, transporte, sensores, etc.).
   - **Uso:** se indexa en ChromaDB (`rag/maestro`) para que el Maestro recupere las 50 series originales más parecidas a lo que pide el usuario.
   - **Copia ya indexada en Kaggle:** [`danielrangelsanch/rag-maestro`](https://www.kaggle.com/datasets/danielrangelsanch/rag-maestro).

---

## Comparación resumida con trabajos previos

Los datos de la siguiente tabla corresponden a lo reportado por cada trabajo en sus propias pruebas (Tabla 4.18 de la tesis):

| Trabajo | Hardware reportado | Datos previos | Longitud ($T$) | Fallas estructurales / NaN | Desempeño reportado |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **TimeGAN** (Yoon et al., 2019) | GPU dedicada (>12 GB) | >10.000 series reales | $T \le 100$ | Sin límite físico; puede repetir patrones | Error predictivo competitivo en sus propios datos (MAE en escala [0, 1]) |
| **SDForger** (Rousseau et al., 2025) | NVIDIA V100 / A100 (clúster) | 30 instancias reales (2–5 mil pts) | $T$ de 250 a 1120 | 3,87 % a 58,82 % de `NaN` según dimensión | RMSE de 0,49 a 0,75 en pronóstico TTM |
| **Montes Trujillo** (2026) | Local con Ollama (VRAM no reportada) | 0 reales (11 métodos + banco sintético) | $T \le 60$ | >93 % de falla estricta en modelos de 1B (>51 % curación) | Sin evaluación predictiva posterior |
| **ChatTS** (Xie et al., 2025) | Clúster 8 × A800 | 134.320 pares sintéticos | $T$ de 64 a 1024 | Sin control de límites físicos ni `NaN` | Precisión relativa de 0,79 en atributos numéricos |
| **Esta tesis** | **1 GPU (≤ 7,20 GB VRAM)** | **50 series originales del RAG** (TSQA) | **$T = 400$ (20 series = 8.000 pts)** | **0 % `NaN`, 0 % violaciones de límite, 100 % JSON válido** | **$W_1 = 0,164$; BERTScore 0,758; $R^2$ LSTM de 0,66 ($P_2, P_3$) y 0,983 ($P_5$)** |

---

## Estructura del repositorio

```text
llm-timeseries-distillation/
├── pipeline/                 # Código principal del sistema
│   ├── config/               # Configuración general y perfiles temporales P1–P6
│   ├── teacher_agent/        # Agente Maestro (interpretación + consulta RAG)
│   ├── student_agent/        # Agente Estudiante (ajuste LoRA y generación)
│   ├── numeric_pipeline.py   # Escalado físico, extensión de series y validación
│   ├── training/             # Entrenamiento de la red LSTM
│   ├── prediction/           # Predicción y cálculo de R², MAPE, RMSE y MAE
│   ├── evaluation/           # Detector de alucinaciones y Módulo Juez
│   ├── utils/                # Carga de modelos en 4 bits, logs y utilidades
│   └── main.py               # Entrada principal por línea de comandos
│
├── notebooks_kaggle/         # Cuadernos listos para correr en Kaggle con GPU
│   ├── demo_consulta_libre_kaggle.ipynb       # Recomendado: prueba libre editando PROMPT_USUARIO
│   ├── orquestador_experimentos_kaggle.ipynb  # Matriz fija de los 54 experimentos de la tesis
│   ├── 00_crear_rag_kaggle.ipynb
│   ├── 01_finetuning_maestro_qwen_kaggle.ipynb
│   ├── 02_finetuning_maestro_llama_kaggle.ipynb
│   ├── 03_finetuning_maestro_gemma_kaggle.ipynb
│   └── README.md
│
├── scripts/                  # Scripts de apoyo desde la terminal
│   ├── download_assets.py    # Descarga el RAG y los adaptadores LoRA desde Kaggle
│   ├── finetune_maestro.py   # Entrena un modelo Maestro con QLoRA en 4 bits
│   ├── build_rag_from_jsonl.py # Construye la base ChromaDB desde el JSONL de TSQA
│   ├── extraer_rag.py        # Permite probar consultas sobre la base RAG
│   ├── setup_models.py       # Descarga y verifica los modelos base de Hugging Face
│   └── README.md
│
├── resultados/               # Resultados completos de las pruebas de la tesis
│   ├── E1/ ... E9/           # Las 54 ejecuciones principales (9 escenarios × 6 perfiles)
│   │   ├── P1_ESTABLE ... P6_MULTIVARIADO
│   ├── reproducibilidad/     # 3 ejecuciones independientes de reproducibilidad (E1, E3, E5)
│   ├── logit_kd/             # 3 ejecuciones de contraste por logits (E1: P2, P3, P4)
│   ├── resumen_3grupos_todos_escenarios.csv
│   ├── resumen_3grupos_por_perfil.csv
│   ├── resumen_3grupos_por_escenario.csv
│   ├── resumen_3grupos_auxiliares.csv
│   ├── resumen_destilacion_kd.csv
│   └── README.md
│
├── figures_english/          # Figuras de la tesis en inglés (300 DPI, listas para artículo)
│   ├── system_architecture.png
│   ├── synthetic_series/     # Las 54 gráficas (E1–E9 × P1–P6) en inglés
│   └── README.md
│
├── rag/                      # Carpeta donde se aloja la base vectorial ChromaDB
├── models/                   # Carpeta donde se guardan pesos y adaptadores LoRA
├── data/                     # Carpeta para datasets de entrada y series generadas
├── requirements.txt          # Dependencias de Python
├── .env.example              # Plantilla de variables de entorno
└── README.md
```

---

## Modelos evaluados y adaptadores disponibles

El sistema se probó con tres familias de modelos abiertos, combinando los 3 Maestros con los 3 Estudiantes (9 escenarios en total). Para no tener que reentrenar los Maestros desde cero, sus adaptadores LoRA ya están publicados en Kaggle:

| Familia | Modelo Maestro | Parámetros | Contexto | Adaptador en Kaggle | Modelo Estudiante |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **Qwen 2.5** | `Qwen/Qwen2.5-7B-Instruct` | 7,61B | 128k | [`danielrangelsanch/maestro-qwen-adapter`](https://www.kaggle.com/datasets/danielrangelsanch/maestro-qwen-adapter) | `Qwen/Qwen2.5-1.5B-Instruct` |
| **LLaMA 3.1 / 3.2** | `meta-llama/Llama-3.1-8B-Instruct` | 8,03B | 128k | [`danielrangelsanch/maestro-llama-adapter`](https://www.kaggle.com/datasets/danielrangelsanch/maestro-llama-adapter) | `meta-llama/Llama-3.2-1B-Instruct` |
| **Gemma 2** | `google/gemma-2-9b-it` | 9,24B | 8k | [`danielrangelsanch/maestro-gemma-adapter`](https://www.kaggle.com/datasets/danielrangelsanch/maestro-gemma-adapter) | `google/gemma-2-2b-it` |

### Qué hardware puede correr el proyecto (y por qué conviene usar Kaggle)

El proyecto usa cuantización en 4 bits mediante `bitsandbytes` (QLoRA) sobre **CUDA** (exclusivo de tarjetas gráficas NVIDIA). Por eso el comportamiento cambia bastante según el equipo:

| Equipo disponible | Cómo corre | Resultado esperado |
| :--- | :--- | :--- |
| **Kaggle (GPU NVIDIA T4 / P100 gratis)** o **Colab T4** | CUDA + 4-bit | **Recomendado.** Corre completo por debajo de 7,20 GB de VRAM en ~15–20 min sin descargar modelos a tu PC. |
| **Windows / Linux con GPU NVIDIA ≥ 8 GB VRAM** (ej. RTX 3060, 4060, 3070) | CUDA + 4-bit | **Muy bien.** Mismo rendimiento que en Kaggle (5,8 – 7,2 GB de VRAM). |
| **Windows / Linux con GPU NVIDIA ≥ 24 GB VRAM** | CUDA (FP16 / BF16 o 4-bit) | **Excelente.** Permite incluso modelos más grandes sin cuantizar. |
| **Mac Apple Silicon con ≥ 24–32 GB de RAM unificada** | MPS (`float16`, sin 4-bit) | **Funciona**, pero consume ~14–18 GB al cargar un Maestro de 7B–9B porque `bitsandbytes` 4-bit no tiene soporte para Apple MPS. |
| **Mac Apple Silicon de 16 GB de RAM** | MPS (`float16`, sin 4-bit) | **Muy justo para Maestros de 7B–9B** (puede quedarse sin memoria o ir lento); corre bien si pruebas con modelos pequeños (1B–3B). |
| **Laptops sin GPU NVIDIA** (gráfica integrada Intel/AMD/Snapdragon o NPU) **o PC en solo CPU** | Solo CPU (`float32`, sin CUDA) | **Muy lento o sin memoria suficiente** para Maestros de 7B–9B (requiere ≥ 32 GB de RAM y puede tardar horas). En estos equipos conviene usar Kaggle. |

> [!WARNING]
> **No usar modelos con cadenas de pensamiento implícitas** (como DeepSeek-R1 o QwQ), ya que insertan bloques `<think>...</think>` antes de la respuesta y rompen la lectura directa del JSON. Usa siempre modelos de tipo **`Instruct`** (Qwen, LLaMA, Mistral) o **`-it`** (Gemma).

---

## Guía paso a paso en Kaggle (opción recomendada)

**Se recomienda ejecutar este proyecto en Kaggle** porque ofrece GPUs NVIDIA gratuitas (**Tesla T4 x2** o **P100 de 16 GB**) con soporte de cuantización en 4 bits (`bitsandbytes`), donde todo el sistema corre por debajo de 7,20 GB de VRAM sin descargar modelos pesados a tu computadora.

> [!IMPORTANT]
> **¿Por qué conviene Kaggle frente a local?**  
> Si tu equipo **no tiene una GPU NVIDIA dedicada** (por ejemplo, una laptop con gráfica integrada Intel/AMD/Snapdragon o solo CPU), PyTorch **cae automáticamente a modo CPU**, donde la inferencia y el ajuste LoRA se vuelven muy lentos o se quedan sin RAM con modelos de 7B a 9B. En Mac Apple Silicon el código usa la gráfica de Apple (`mps`), pero sin cuantización 4-bit, por lo que un Maestro de 7B–9B consume 14–18 GB de RAM. En Kaggle evitas todo eso gratis.

### ¿Qué camino elegir?
- **Probar tu propia consulta sin instalar nada (recomendado):** usa [`demo_consulta_libre_kaggle.ipynb`](notebooks_kaggle/demo_consulta_libre_kaggle.ipynb) en Kaggle con cualquiera de los 3 Maestros ya entrenados.
- **Reproducir los 54 experimentos fijos de la tesis ($E_1\text{–}E_9 \times P_1\text{–}P_6$):** usa [`orquestador_experimentos_kaggle.ipynb`](notebooks_kaggle/orquestador_experimentos_kaggle.ipynb) en Kaggle.
- **Probar otro Maestro distinto a los 3 oficiales:** primero entrena su adaptador LoRA (sección *Cómo entrenar otro Maestro* abajo) y luego cárgalo en `CUSTOM_TEACHER_ADAPTER_PATH` (Kaggle) o `TEACHER_MODEL_PATH_ADAPTERS` (local).
- **Correr todo en tu propia PC (solo si tienes GPU NVIDIA ≥ 8 GB):** ve directo a la sección *Instalación y uso local*.

### Modelos ya entrenados y listos para usar
No necesitas entrenar nada para empezar. Los **3 Maestros oficiales** ya tienen su adaptador LoRA entrenado y publicado en Kaggle (el cuaderno lo descarga solo según el nombre que elijas):
- **Maestros disponibles (7B a 9B):**
  - `Qwen/Qwen2.5-7B-Instruct` *(7,61 B — funciona incluso sin token de Hugging Face)*
  - `meta-llama/Llama-3.1-8B-Instruct` *(8,03 B — requiere `HF_TOKEN`)*
  - `google/gemma-2-9b-it` *(9,24 B — requiere `HF_TOKEN`)*
- **Estudiantes disponibles (1B a 2B, combinables en cualquier par intra o inter-familia):**
  - `Qwen/Qwen2.5-1.5B-Instruct` *(1,5 B)*
  - `meta-llama/Llama-3.2-1B-Instruct` *(1 B — requiere `HF_TOKEN`)*
  - `google/gemma-2-2b-it` *(2 B — requiere `HF_TOKEN`)*
  - *(Nota: el Estudiante **no** necesita fine-tuning previo porque el sistema lo entrena con LoRA automáticamente en cada corrida; puedes probar también cualquier otro modelo `Instruct` o `-it` de 1B a 3B de Hugging Face.)*

### Paso a paso para correr tu prueba en Kaggle
1. Entra a [kaggle.com](https://www.kaggle.com/), ve a **Code** → **+ New Notebook**.
2. En el menú superior haz clic en **File** → **Import Notebook** y sube [`notebooks_kaggle/demo_consulta_libre_kaggle.ipynb`](notebooks_kaggle/demo_consulta_libre_kaggle.ipynb).
3. En el panel derecho (**Notebook options**):
   - **Accelerator:** elige **`GPU T4 x2`** (o **`GPU P100`**).
   - **Internet:** actívalo (**`On`**).
4. En el menú superior **Add-ons → Secrets**, agrega y activa tu `HF_TOKEN` de Hugging Face (obligatorio si usas LLaMA o Gemma; opcional con Qwen).
5. En la **Celda 1 (Celda de configuración)** están todas las variables editables juntas (no hace falta tocar el resto del cuaderno):
   - `PROMPT_USUARIO`: escribe en lenguaje natural la serie que quieres generar (tema, variable, rango aproximado y comportamiento).
   - `TEACHER_MODEL_ID` y `STUDENT_MODEL_ID`: elige el nombre completo del Maestro y del Estudiante.
   - `RAG_TOP_K`, `NUM_SERIES`, `PUNTOS_POR_SERIE`, `USE_4BIT` y `LORA_*`: vienen con los valores oficiales de la tesis (`50` series del RAG, `20` series × `400` puntos = `8.000` observaciones), listos para usar o ajustar si deseas.
6. Haz clic en **Run All** (tarda ~10 a 20 minutos). Al terminar, verás las series y gráficas en pantalla y podrás descargar `resultado_consulta_libre.zip` desde la pestaña **Output**.

---

### Cómo entrenar (hacer fine-tuning) a otro modelo Maestro y usarlo en Kaggle

Si quieres usar un modelo Maestro distinto a los 3 oficiales (por ejemplo `mistralai/Mistral-7B-Instruct-v0.3` o cualquier otro modelo `Instruct` / `-it`), sigue estos pasos:

1. **Entrena el adaptador LoRA del nuevo Maestro sobre `TS_Dataset.jsonl` (8.787 ejemplos):**
   - **En Kaggle (recomendado, 3 a 5 horas en GPU T4/P100):** importa cualquiera de los cuadernos de entrenamiento (`01_finetuning_maestro_qwen_kaggle.ipynb`, `02_..._llama_...` o `03_..._gemma_...`), cambia la variable del modelo base por el ID de Hugging Face de tu nuevo modelo y ejecútalo. Al finalizar obtendrás una carpeta con `adapter_config.json` y `adapter_model.safetensors`.
   - **En local (solo si tienes GPU NVIDIA ≥ 8 GB VRAM):**
     ```bash
     python scripts/finetune_maestro.py \
         --model mistralai/Mistral-7B-Instruct-v0.3 \
         --dataset data/TS_Dataset.jsonl \
         --epochs 3 \
         --batch_size 2 \
         --grad_accum 4 \
         --lr 2e-4 \
         --max_seq_length 1024 \
         --lora_r 16 \
         --lora_alpha 32 \
         --output_dir models/teacher_adapters/nuevo_maestro
     ```
2. **Sube el adaptador entrenado como dataset en Kaggle:**
   - En Kaggle ve a **Datasets** → **+ New Dataset**, sube los archivos generados (`adapter_config.json`, `adapter_model.safetensors`, etc.) y guárdalo (puede ser privado o público).
3. **Cárgalo donde vayas a correr el sistema:**
   - **En Kaggle (`demo_consulta_libre_kaggle.ipynb`):** añade tu dataset en **+ Add Input**, coloca el ID de tu modelo en `TEACHER_MODEL_ID` y su ruta en `CUSTOM_TEACHER_ADAPTER_PATH` (ej. `"/kaggle/input/mi-adaptador-maestro"`), y ejecuta **Run All**.
   - **En local (`.env`):** apunta `TEACHER_MODEL_ID` a tu modelo y `TEACHER_MODEL_PATH_ADAPTERS=./models/teacher_adapters/nuevo_maestro`, y corre `python pipeline/main.py`.

Más detalles sobre todos los cuadernos en [`notebooks_kaggle/README.md`](notebooks_kaggle/README.md).

---

## Instalación y uso local (alternativa si tienes GPU NVIDIA)

> [!NOTE]
> **Sobre correr en local:** funciona bien en PCs Windows o Linux con **GPU NVIDIA ≥ 8 GB VRAM** (CUDA + 4-bit). Si tu equipo **no tiene GPU NVIDIA**, el código cae automáticamente a **CPU** (inferencia muy lenta) o a **MPS** en Mac (sin 4-bit, exigiendo ≥ 24 GB de RAM para 7B–9B). En esos casos usa la guía de Kaggle de arriba.

### 1. Requisitos previos
- Python 3.10 o superior.
- GPU NVIDIA con CUDA 11.8 o 12.1+ (al menos 8 GB de VRAM recomendados).

### 2. Clonar el repositorio e instalar dependencias
```bash
git clone https://github.com/danyr59/llm-timeseries-distillation.git
cd llm-timeseries-distillation

python3 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configurar las variables de entorno
```bash
cp .env.example .env
```
Abre `.env`, coloca tu `HF_TOKEN` y elige el Maestro y el Estudiante con sus nombres completos (`TEACHER_MODEL_ID`, `STUDENT_MODEL_ID` y, si entrenaste un adaptador propio, `TEACHER_MODEL_PATH_ADAPTERS`).

### 4. Descargar la base RAG y los adaptadores LoRA
El siguiente comando lee tu `.env` y descarga desde Kaggle la base vectorial (`rag/maestro`) y el adaptador del Maestro configurado:
```bash
# Descarga el RAG y el adaptador indicado en .env
python scripts/download_assets.py

# Opcional: descarga los 3 adaptadores oficiales a la vez
python scripts/download_assets.py --all-adapters
```

Si prefieres construir la base RAG localmente desde el archivo JSONL de TSQA:
```bash
python scripts/build_rag_from_jsonl.py
```

### 5. Ejecutar la generación y la validación
```bash
# Ejemplo directo pasando una consulta (Perfil P1)
python pipeline/main.py --query "Necesito generar lecturas de frecuencia cardíaca de un paciente en reposo monitoreado en una clínica, con bajo nivel de ruido y valores estables alrededor de 70 lpm."

# Modo interactivo (el sistema te irá pidiendo los datos que falten)
python pipeline/main.py
```

`pipeline/main.py` ya corre automáticamente la validación al terminar. Si quieres volver a correr solo la validación predictiva y estadística sobre un CSV ya generado (`data/synthetic/synthetic_series.csv` por defecto):
```bash
python pipeline/numeric_pipeline.py
```

---

## Perfiles temporales evaluados

En [`pipeline/config/profiles.py`](pipeline/config/profiles.py) se definieron 6 perfiles distintos para poner a prueba el sistema en escenarios variados:

- **$P_1$ (`P1_ESTABLE`):** frecuencia cardíaca en reposo (alrededor de 70 lpm, estable y con poco ruido, rango 35–220 lpm).
- **$P_2$ (`P2_ESTACIONAL`):** pasajeros diarios en transporte público (alrededor de 15.000 pasajeros con ciclo semanal de 7 días).
- **$P_3$ (`P3_TEND_ESTAC`):** ventas diarias en tienda (tendencia creciente de 2.500 a 4.000 USD con ciclo semanal).
- **$P_4$ (`P4_TEND_RUIDO`):** precio de una acción bursátil (tendencia decreciente desde 120 USD con alta volatilidad y ruido).
- **$P_5$ (`P5_COMPLEJO`):** ancho de banda de tráfico en servidor (alrededor de 45 Gbps con cambios de régimen entre valles y picos).
- **$P_6$ (`P6_MULTIVARIADO`):** presión arterial bivariada (presión sistólica y diastólica acopladas, alrededor de 120/80 mmHg, respetando siempre que la sistólica sea mayor que la diastólica).

---

## Licencia y cita

Este código se distribuye bajo licencia MIT. Si utilizas este repositorio o sus resultados en algún trabajo, puedes citarlo así:

```bibtex
@thesis{rangel2026destilacion,
  author  = {Daniel Alejandro Rangel S{\'a}nchez},
  title   = {Sistema de Destilaci{\'o}n de Conocimiento en Modelos de Lenguaje Grandes para la Producci{\'o}n de Datos Sint{\'e}ticos para el Entrenamiento de Modelos de Predicci{\'o}n de Series Temporales},
  type    = {Proyecto de Grado},
  school  = {Facultad de Ingenier{\'i}a, Universidad de Los Andes},
  address = {M{\'e}rida, Venezuela},
  year    = {2026}
}
```
