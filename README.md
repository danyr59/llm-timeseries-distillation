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

## Forma recomendada de probar el sistema (Kaggle con GPU)

**La opción más práctica y confiable para probar el proyecto es correrlo en Kaggle** usando su acelerador gratuito (**NVIDIA Tesla T4 x2** o **P100 de 16 GB**), ya que soporta cuantización en 4 bits (`bitsandbytes`) y ejecuta todo el flujo por debajo de 7,20 GB de VRAM sin descargar modelos pesados a tu equipo.

En [`notebooks_kaggle/`](notebooks_kaggle/) tienes dos cuadernos principales para ejecutar el sistema:
- **[`demo_consulta_libre_kaggle.ipynb`](notebooks_kaggle/demo_consulta_libre_kaggle.ipynb) *(recomendado para probar)*:** sirve para ejecutar **cualquier consulta personalizada**. Solo modificas el texto en la variable `PROMPT_USUARIO` de la primera celda (y eliges el par Maestro/Estudiante: `qwen`, `llama` o `gemma`) y haces clic en **Run All**. El cuaderno descarga automáticamente la base RAG y el adaptador del Maestro, genera las series sintéticas, muestra las gráficas y guarda todo en un ZIP listo para descargar.
- **[`orquestador_experimentos_kaggle.ipynb`](notebooks_kaggle/orquestador_experimentos_kaggle.ipynb):** está preparado únicamente para reproducir en lote los **54 experimentos fijos** de los 6 perfiles de la tesis ($E_1\text{–}E_9 \times P_1\text{–}P_6$).

Consulta el paso a paso completo (activar GPU, Internet y `HF_TOKEN`) en [`notebooks_kaggle/README.md`](notebooks_kaggle/README.md).

---

## Instalación y uso local

> [!NOTE]
> **Ten en cuenta tu hardware antes de correrlo en local:** en equipos con **GPU NVIDIA de al menos 8 GB de VRAM** (Windows o Linux) el sistema corre bien usando cuantización en 4 bits. En equipos **sin GPU NVIDIA** (solo CPU o **Mac con memoria compartida**, donde `bitsandbytes` en 4 bits no está disponible), cargar un Maestro de 7B a 9B en `float16` exige entre 14 y 18 GB de memoria y puede ir lento o quedarse justo de RAM; en esos casos es mucho más recomendable usar Kaggle.

### 1. Requisitos previos
- Python 3.10 o superior.
- GPU NVIDIA con CUDA 11.8 o 12.1+ (recomendado, al menos 8 GB de VRAM), aunque también corre en Apple Silicon (MPS) o CPU.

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
Abre `.env` y coloca tu token de Hugging Face (`HF_TOKEN`) para poder descargar los modelos base.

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

Una vez generadas las series en `data/synthetic/synthetic_series.csv`, puedes correr la validación predictiva y estadística con:
```bash
python pipeline/numeric_pipeline.py
```

---

## Cómo entrenar un nuevo Maestro (opcional)

Si quieres probar otro modelo base (por ejemplo Mistral o Phi), puedes ajustarlo en local con QLoRA en 4 bits (~6 GB de VRAM):

```bash
python scripts/finetune_maestro.py \
    --model Qwen/Qwen2.5-7B-Instruct \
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

Luego apunta a ese adaptador en tu `.env`:
```env
TEACHER_MODEL_ID=Qwen/Qwen2.5-7B-Instruct
TEACHER_MODEL_PATH_ADAPTERS=./models/teacher_adapters/nuevo_maestro
STUDENT_MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct
```

En Kaggle con GPU T4 o P100 el entrenamiento completo tarda entre 3 y 5 horas por Maestro, por lo que lo más práctico es descargar los adaptadores ya entrenados con `scripts/download_assets.py`. Los cuadernos de Kaggle están documentados en [`notebooks_kaggle/README.md`](notebooks_kaggle/README.md).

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
