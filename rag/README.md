# Base de Datos Vectorial RAG (`rag/`)

En esta carpeta se guarda la base vectorial **ChromaDB** que consulta el Maestro para buscar series temporales originales parecidas a lo que pide el usuario.

---

## Cómo está configurada

- **Colección:** `time_series_generation` (guardada en `rag/maestro`).
- **Motor:** [ChromaDB](https://www.trychroma.com/) en modo persistente local (SQLite + índices HNSW).
- **Modelo de embeddings:** `all-mpnet-base-v2` (768 dimensiones; también compatible con `sentence-transformers/all-MiniLM-L6-v2`).
- **Datos indexados:** corpus **Time-MQA / TSQA** (`data/time_series_generation.jsonl`, cerca de 200.000 ejemplos), descargable desde [`Time-MQA/TSQA`](https://huggingface.co/datasets/Time-MQA/TSQA).
- **Cantidad recuperada ($k$):** por defecto se recuperan 50 series originales candidatas (`RAG_TOP_K=50`) en cada consulta.

---

## Cómo obtener o construir la base RAG

### Opción 1: Descargarla ya construida desde Kaggle (más rápido)
Configura `.env` y ejecuta:
```bash
python scripts/download_assets.py
```
Eso descarga el índice preconstruido desde [`danielrangelsanch/rag-maestro`](https://www.kaggle.com/datasets/danielrangelsanch/rag-maestro) directamente en `rag/maestro`.

### Opción 2: Construirla en local desde el archivo JSONL
```bash
python scripts/build_rag_from_jsonl.py --jsonl data/time_series_generation.jsonl --db_path rag/maestro
```

### Opción 3: Construirla en Kaggle con GPU
Puedes correr el cuaderno [`notebooks_kaggle/00_crear_rag_kaggle.ipynb`](../notebooks_kaggle/00_crear_rag_kaggle.ipynb), que indexa todo el corpus en una GPU T4 y genera el archivo comprimido `rag_maestro.zip`.

---

> [!NOTE]
> La base ChromaDB completa ocupa alrededor de **3,3 GB** en disco (`chroma.sqlite3` ~2,9 GB más los índices HNSW). Como GitHub limita el tamaño por archivo a 100 MB, esta base no se sube al repositorio y se gestiona mediante descarga desde Kaggle o reconstrucción local.
