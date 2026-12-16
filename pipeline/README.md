# Código Principal del Sistema (`pipeline/`)

Esta carpeta contiene el código que ejecuta las cuatro etapas del sistema: interpretación de la consulta con RAG, destilación ligera del Estudiante, generación de las series sintéticas y validación con LSTM y Módulo Juez.

---

## Organización de archivos

```text
pipeline/
├── config/                  # Parámetros generales y catálogo de perfiles
│   ├── pipeline_config.py   # Hiperparámetros de la LSTM y reglas de validación
│   ├── profiles.py          # Definición de los 6 perfiles temporales (P1 a P6)
│   └── settings.py          # Lectura de variables de entorno (.env)
│
├── teacher_agent/           # Agente Maestro (interpretación + consulta RAG)
│   └── agent.py             # Analiza la consulta, define límites y busca 50 series originales
│
├── student_agent/           # Agente Estudiante (destilación y generación)
│   ├── agent.py             # Genera la forma normalizada en [0, 1] en formato JSON
│   └── fine_tuner.py        # Ajuste LoRA rápido con los ejemplos del Maestro
│
├── numeric_pipeline.py      # Escalado físico, extensión a 400 puntos y validación final
│
├── training/                # Entrenamiento de la red predictiva (LSTM)
│   ├── dataset.py           # Creación de ventanas de entrada para la red
│   ├── model.py             # Definición de la red LSTM/GRU en PyTorch
│   └── trainer.py           # Ciclo de entrenamiento y guardado del modelo
│
├── prediction/              # Evaluación predictiva
│   └── predictor.py         # Predicción, cálculo de R², MAPE, RMSE, MAE y gráficas
│
├── evaluation/              # Control de calidad y detección de anomalías
│   ├── hallucination.py     # Calcula la tasa de alucinaciones y revisa límites físicos
│   └── judge.py             # Módulo Juez: revisa consistencia y emite dictamen final
│
├── utils/                   # Herramientas de apoyo
│   ├── llm_client.py        # Carga de modelos en 4 bits (BitsAndBytes) y LoRA
│   ├── logger.py            # Registro ordenado de mensajes en consola
│   └── series_utils.py      # Escalado forma-escala y estadísticas básicas
│
└── main.py                  # Punto de entrada desde la terminal
```

---

## Cómo fluye una ejecución paso a paso

1. **Interpretación y búsqueda en RAG (Maestro):** `TeacherAgent` lee la consulta del usuario, arma un plan en JSON (dominio, perfil $P_1\text{–}P_6$ y límites físicos $[y_{\min}, y_{\max}]$) y recupera 50 series temporales originales parecidas desde ChromaDB.
2. **Liberación de memoria GPU:** antes de pasar al Estudiante, el sistema descarga el Maestro de la tarjeta gráfica (`gc.collect()` y `torch.cuda.empty_cache()`) para mantenerse por debajo de los 7,20 GB de VRAM.
3. **Ajuste LoRA y generación (Estudiante):** `StudentAgent` ajusta adaptadores LoRA con los ejemplos del Maestro y genera la silueta de las series normalizada entre 0 y 1 en formato JSON.
4. **Escalado a la unidad física y extensión:** las siluetas se llevan a su escala real con $y_t = y_{\min} + \tilde{y}_t \cdot (y_{\max} - y_{\min})$ y se extienden hasta completar 20 series de 400 puntos (8.000 observaciones), evitando valores `NaN` o salidas de rango.
5. **Validación predictiva y revisión final:** se entrena una red LSTM sobre las series generadas para medir $R^2$, MAPE, RMSE y MAE, y el Módulo Juez verifica los límites físicos y anomalías estadísticas antes de aprobar el lote.
