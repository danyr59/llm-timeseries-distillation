# Resultados Experimentales (`resultados/`)

En esta carpeta están guardados todos los resultados de las pruebas realizadas en la tesis:

- **54 ejecuciones principales:** los 9 pares de Maestro y Estudiante ($E_1$ a $E_9$) probados en los 6 perfiles temporales ($P_1$ a $P_6$).
- **3 ejecuciones de reproducibilidad:** repeticiones completas desde cero sobre $E_1/P_2$, $E_3/P_5$ y $E_5/P_3$ para comprobar que el sistema mantiene resultados consistentes entre corridas.
- **3 ejecuciones de contraste por logits (`logit_kd/`):** pruebas en $E_1$ ($P_2$, $P_3$ y $P_4$) comparando el ajuste LoRA por instrucciones contra la destilación clásica por logits.

Cada carpeta guarda los archivos necesarios para revisar qué pidió el usuario, qué series originales recuperó el RAG, qué datos sintéticos generó el Estudiante y qué valores obtuvo en cada métrica de la tesis.

---

## Estructura de la carpeta

```text
resultados/
├── E1/ ... E9/                               # Los 9 escenarios principales
│   ├── resumen_E*.csv                        # Resumen rápido del escenario
│   ├── P1_ESTABLE/                           # Frecuencia cardíaca (estable)
│   │   ├── config_generacion.json            # Consulta, plan JSON del Maestro y 50 series originales RAG
│   │   ├── metricas.json                     # Resumen básico de ejecución (LSTM, Juez, VRAM y tiempo)
│   │   ├── metricas_3grupos.json             # Todas las métricas de los 3 grupos en formato JSON
│   │   ├── tabla_metricas_3grupos.csv        # Las mismas métricas en una tabla fácil de leer
│   │   ├── synthetic_series.csv              # Las 20 series sintéticas generadas (400 puntos c/u = 8.000 filas)
│   │   ├── series_originales.csv             # Series originales recuperadas del corpus TSQA
│   │   ├── series_originales.json            # Las mismas series originales en formato JSON
│   │   ├── grafica_prediccion.png            # Gráfica de predicción de la red LSTM
│   │   ├── grafica_serie_completa_400p.png   # Gráfica de las series sintéticas (400 pasos)
│   │   ├── grafica_series_originales.png     # Gráfica de las series originales de referencia
│   │   └── rnn_checkpoint.pt                 # Pesos guardados de la red LSTM entrenada
│   ├── P2_ESTACIONAL/                        # Pasajeros diarios (ciclo semanal)
│   ├── P3_TEND_ESTAC/                        # Ventas diarias (tendencia creciente + ciclo semanal)
│   ├── P4_TEND_RUIDO/                        # Precio de acción (tendencia decreciente + ruido)
│   ├── P5_COMPLEJO/                          # Tráfico de red en Gbps (cambios de régimen y picos)
│   └── P6_MULTIVARIADO/                      # Presión arterial bivariada (sistólica y diastólica)
│
├── reproducibilidad/                         # Pruebas repetidas desde cero para medir estabilidad
│   ├── E1/P2_ESTACIONAL/                     # Qwen 7B -> Qwen 1.5B
│   ├── E3/P5_COMPLEJO/                       # Qwen 7B -> Gemma 2B
│   └── E5/P3_TEND_ESTAC/                     # LLaMA 8B -> Qwen 1.5B
│
├── logit_kd/                                 # Contraste de destilación por logits (Hinton)
│   └── E1/                                   # Escenario intra-familia (Qwen 7B -> Qwen 1.5B)
│       ├── P2_ESTACIONAL/
│       ├── P3_TEND_ESTAC/
│       ├── P4_TEND_RUIDO/
│       └── resumen_E1.csv
│
├── resumen_3grupos_todos_escenarios.csv      # Tabla maestra de las 54 ejecuciones (Grupos 1, 2 y 3)
├── resumen_3grupos_por_perfil.csv            # Promedios agrupados por perfil temporal (P1–P6)
├── resumen_3grupos_por_escenario.csv         # Promedios agrupados por escenario (E1–E9)
├── resumen_3grupos_auxiliares.csv            # Métricas completas de logit_kd (3) y reproducibilidad (3)
├── resumen_destilacion_kd.csv                # Comparativas entre corridas (PRR, Δ_KD y |ΔM|)
└── README.md
```

---

## Qué contiene cada ejecución

Todas las **60 ejecuciones** (54 en `E1..E9`, 3 en `logit_kd` y 3 en `reproducibilidad`) tienen el mismo conjunto de archivos:

1. **`config_generacion.json`**: guarda la consulta original del usuario, el plan en formato JSON que armó el Maestro (dominio, perfil y límites físicos) y las 50 series temporales originales que recuperó del RAG (`seed_dataset`).
2. **`metricas.json`, `metricas_3grupos.json` y `tabla_metricas_3grupos.csv`**:
   - `metricas.json` contiene los indicadores básicos guardados al terminar la corrida.
   - `metricas_3grupos.json` y `tabla_metricas_3grupos.csv` reúnen todas las métricas usadas en el Capítulo 4 de la tesis, divididas en tres grupos:
     - **Grupo 1 (Calidad de la serie temporal):** qué tan parecidas son las series sintéticas a las originales en distribución ($W_1$, $D_{\text{KS}}$, Mann-Whitney $|r|$), forma (asimetría y curtosis), cambios paso a paso ($W_{1,\Delta}$), frecuencias (similitud FFT y entropía espectral $H_s$), descriptores de Jiménez, Aguilar et al. (2021) (estabilidad, irregularidad, entropía de motivos y linealidad) y respeto a los límites físicos.
     - **Grupo 2 (Calidad del LLM y destilación):** cumplimiento del formato JSON y de las variables pedidas, porcentaje de datos válidos sin `NaN`, BERTScore ($F_1$, precisión y exhaustividad), tasa de alucinaciones, confianza del Módulo Juez ($C_{\text{juez}}$), reducción de tamaño del modelo, memoria VRAM pico y tiempo total.
     - **Grupo 3 (Utilidad práctica con LSTM):** desempeño de una red LSTM entrenada con las series sintéticas ($R^2$, MAPE, RMSE y MAE en su escala original) y comparación directa en escala estandarizada ($z$-score) entre entrenar y probar con series sintéticas frente a series originales.
3. **`synthetic_series.csv`, `series_originales.csv` y `series_originales.json`**: los datos numéricos listos para abrir en Python, R o Excel (20 series sintéticas de 400 puntos = 8.000 observaciones, más las series originales de referencia).
4. **Gráficas (`*.png`)**:
   - `grafica_serie_completa_400p.png`: evolución de los 400 pasos sintéticos (banda entre mínimo y máximo de las 20 series, con una trayectoria resaltada).
   - `grafica_prediccion.png`: comparación entre la serie sintética y la predicción de la red LSTM.
   - `grafica_series_originales.png`: vista de las series originales recuperadas del corpus TSQA.
5. **`rnn_checkpoint.pt`**: archivo de pesos de PyTorch de la red LSTM entrenada en esa corrida.

---

## Tablas consolidadas en la raíz de `resultados/`

| Archivo CSV | Qué contiene | Dónde aparece en la tesis |
| :--- | :--- | :--- |
| `resumen_3grupos_todos_escenarios.csv` | Las 54 ejecuciones ($E_1\text{–}E_9 \times P_1\text{–}P_6$) con todas las métricas de los 3 grupos. | Tablas 4.9, 4.12 y 4.15 |
| `resumen_3grupos_por_perfil.csv` | Promedios consolidados por perfil ($P_1$ a $P_6$). | Tablas 4.10, 4.13 y 4.16 |
| `resumen_3grupos_por_escenario.csv` | Promedios consolidados por escenario ($E_1$ a $E_9$). | Tablas 4.11 y 4.14 |
| `resumen_3grupos_auxiliares.csv` | Resultados completos de las 3 pruebas de destilación por logits y las 3 de reproducibilidad. | Sección 4.2.2 |
| `resumen_destilacion_kd.csv` | Indicadores que comparan corridas entre sí: retención inter/intra-familia (PRR), diferencia frente a Logit-KD ($\Delta_{\text{KD}}$) y estabilidad entre ejecuciones ($|\Delta M|$). | Tabla 4.14 y Sección 4.2.2 |

---

## Resumen de los 9 escenarios ($E_1$ a $E_9$)

| Escenario | Maestro $\rightarrow$ Estudiante | Modalidad | Qué evalúa |
| :---: | :--- | :---: | :--- |
| **$E_1$** | Qwen2.5-7B $\rightarrow$ Qwen2.5-1.5B | Intra-Familia | Destilación dentro de la familia Qwen. |
| **$E_2$** | Qwen2.5-7B $\rightarrow$ LLaMA-3.2-1B | Inter-Familia | Transferencia desde Qwen hacia el estudiante más compacto (1B). |
| **$E_3$** | Qwen2.5-7B $\rightarrow$ Gemma-2-2B | Inter-Familia | Transferencia desde Qwen hacia la arquitectura Gemma. |
| **$E_4$** | LLaMA-3.1-8B $\rightarrow$ LLaMA-3.2-1B | Intra-Familia | Destilación dentro de la familia LLaMA. |
| **$E_5$** | LLaMA-3.1-8B $\rightarrow$ Qwen2.5-1.5B | Inter-Familia | Transferencia entre LLaMA y Qwen (vocabularios distintos). |
| **$E_6$** | LLaMA-3.1-8B $\rightarrow$ Gemma-2-2B | Inter-Familia | Transferencia desde LLaMA hacia Gemma. |
| **$E_7$** | Gemma-2-9B $\rightarrow$ Gemma-2-2B | Intra-Familia | Destilación dentro de la familia Gemma. |
| **$E_8$** | Gemma-2-9B $\rightarrow$ Qwen2.5-1.5B | Inter-Familia | Transferencia desde el Maestro más grande (9B) hacia Qwen 1.5B. |
| **$E_9$** | Gemma-2-9B $\rightarrow$ LLaMA-3.2-1B | Inter-Familia | Transferencia con la mayor compresión de tamaño (9B a 1B). |
