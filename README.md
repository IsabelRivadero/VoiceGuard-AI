# VoiceGuard-AI

Sistema forense de audio para detección de **vishing** (suplantación de identidad por teléfono) y **anti-spoofing**, construido 100 % en Python con arquitectura por capas, estado gestionado con LangGraph y memoria vectorial en ChromaDB.

---

## Arquitectura (4 capas)

```
┌─────────────────────────────────────────────────────────┐
│ Capa 1: API REST (FastAPI)                              │
│  GET /health          → estado de la API                │
│  POST /analyze        → audio → ForensicVerdict         │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ Capa 2: Grafo Forense (LangGraph + OpenRouter)          │
│  Nodo 1: Evaluación acústica (anti-spoofing + speaker)  │
│  Nodo 2: Análisis semántico vishing (OpenRouter LLM)    │
│  Nodo 3: Decisión y veredicto forense                   │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ Capa 3: Audio y Acústico                                │
│  Preprocesamiento (16 kHz mono, soundfile/numpy)        │
│  Transcripción (faster-whisper local)                   │
│  Anti-spoofing (onnxruntime, modo mock disponible)      │
│  Verificación de locutor (embeddings, similitud coseno) │
└─────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────┐
│ Capa 4: Memoria y Evaluación                            │
│  ChromaDB (embeddings de locutor, firmas de spoof)      │
│  Métricas EER (Equal Error Rate)                        │
└─────────────────────────────────────────────────────────┘
```

---

## Stack utilizado

| Componente | Tecnología |
|------------|------------|
| Lenguaje | Python 3.11+ |
| API | FastAPI + uvicorn |
| Grafo con estado | LangGraph |
| LLM (vishing) | OpenRouter (SDK de OpenAI, `base_url=https://openrouter.ai/api/v1`) |
| Transcripción | faster-whisper (local, open-source) |
| Inferencia acústica | onnxruntime (modelos `.onnx`) |
| Memoria vectorial | ChromaDB (`PersistentClient`) |
| Audio | numpy + soundfile |
| Configuración | pydantic-settings (`.env`) |
| Esquemas | Pydantic v2 |
| Pruebas | pytest |
| Métricas | numpy (EER, FPR/FNR) |

---

## Flujo de la API

### `GET /health`
Retorna el estado de la API, versión y modelos configurados.

```bash
curl http://localhost:8000/health
```

### `POST /v1/forensics/analyze`
Recibe un archivo de audio y opcionalmente un `speaker_id` o `reference_embedding`. Ejecuta el grafo forense completo y devuelve un `ForensicVerdict`.

```bash
curl -X POST http://localhost:8000/v1/forensics/analyze \
  -F "file=@audio.wav" \
  -F "speaker_id=spk_001" \
  -F "reference_embedding=[0.1,0.2,...]"
```

Respuesta (`ForensicVerdict`):
- `audio_id`: identificador del audio
- `timestamp`: momento del análisis (ISO 8601)
- `risk_level`: `bajo` / `medio` / `alto` / `critico`
- `is_vishing`: booleano
- `confidence_score`: 0.0 a 1.0
- `acoustic_metrics`: `spoof_probability`, `is_spoofed`, `speaker_similarity`, `acoustic_model_used`
- `transcription`: `text`, `language`, `duration_seconds`, `model_size`
- `openrouter_model`: modelo usado para el análisis semántico

---

## Variables de entorno (`.env`)

Copiar `.env.example` a `.env` y rellenar los valores:

| Variable | Descripción | Ejemplo |
|----------|-------------|---------|
| `OPENROUTER_API_KEY` | API Key de OpenRouter (obligatoria) | `sk-or-...` |
| `OPENROUTER_CHAT_MODEL` | Modelo de chat de OpenRouter | `openrouter/free/llama-3.2-3b-instruct:free` |
| `WHISPER_MODEL_SIZE` | Tamaño de faster-whisper | `base` |
| `WHISPER_DEVICE` | `auto` \| `cpu` \| `cuda` | `auto` |
| `CHROMA_PERSIST_DIR` | Directorio de persistencia ChromaDB | `.chroma` |
| `ALLOW_MOCK_ACOUSTIC` | Modo simulado sin `.onnx` | `true` |
| `SPOOF_THRESHOLD` | Umbral anti-spoofing (0-1) | `0.5` |
| `SPEAKER_SIM_THRESHOLD` | Umbral similitud locutor (0-1) | `0.75` |
| `ONNX_SPOOF_MODEL_PATH` | Ruta modelo ONNX anti-spoofing (vacío = mock) | `` |
| `ONNX_SPEAKER_MODEL_PATH` | Ruta modelo ONNX speaker (vacío = mock) | `` |

**Nunca se hardcodean API keys.** Se leen exclusivamente desde el entorno / `.env`.

---

## Modo mock vs. modelos reales

- **Acústico (anti-spoofing / speaker):** Si `ALLOW_MOCK_ACOUSTIC=true` o no hay ruta de modelo `.onnx`, se usa un modo determinístico simulado (sin fallos de importación). Para producción, colocar los `.onnx` en las rutas configuradas y poner `ALLOW_MOCK_ACOUSTIC=false`.
- **Transcripción:** `faster-whisper` descarga el modelo desde Hugging Face la primera vez (requiere conexión).
- **Análisis semántico:** OpenRouter requiere `OPENROUTER_API_KEY` válida. En pruebas se mockea sin llamadas a internet.

---

## Métricas EER

El módulo `voiceguard.evals.metrics` calcula el **Equal Error Rate (EER)** a partir de scores genuinos vs. impostores/spoof:

```python
from voiceguard.evals.metrics import compute_eer, eer_report

eer, threshold = compute_eer(genuine_scores, impostor_scores)
report = eer_report(genuine_scores, impostor_scores)
# report: {"eer": 0.12, "threshold": 0.55, "fpr_at_threshold": 0.12, ...}
```

El EER es la tasa donde FPR (falsos positivos) = FNR (falsos negativos), útil para calibrar umbrales de `SPOOF_THRESHOLD` y `SPEAKER_SIM_THRESHOLD`.

---

## Comandos

### Instalación (editable, incluye dependencias de desarrollo)

```bash
pip install -e ".[dev]"
```

### Ejecutar pruebas

```bash
pytest
```

### Levantar la API localmente (uvicorn)

```bash
uvicorn voiceguard.api.main:app --reload --host 0.0.0.0 --port 8000
```

### Documentación automática (Swagger UI)

Una vez levantada la API:
- http://localhost:8000/docs (Swagger UI)
- http://localhost:8000/redoc (ReDoc)

### Docker

Construir y levantar con Docker Compose:

```bash
docker compose up --build
```

La API estará disponible en http://localhost:8000. El directorio `.chroma` se persiste en un volumen Docker.

Solo construir la imagen:

```bash
docker build -t voiceguard-ai .
```

---

## Estructura del proyecto

```
VoiceGuard-AI/
├── .env.example              # plantilla de variables de entorno
├── .gitignore                # ignora .venv, .env, __pycache__, *.onnx, .chroma, etc.
├── pyproject.toml            # dependencias y configuración del paquete
├── Dockerfile                # imagen para la API
├── docker-compose.yml        # orquestación con persistencia de ChromaDB
├── README.md                 # este archivo
├── src/
│   └── voiceguard/
│       ├── __init__.py
│       ├── config.py                 # Settings (pydantic-settings)
│       ├── api/
│       │   ├── __init__.py
│       │   ├── schemas.py            # Pydantic v2 (AudioInput, ForensicVerdict, etc.)
│       │   └── main.py               # FastAPI: /health, /v1/forensics/analyze
│       ├── audio/
│       │   ├── __init__.py
│       │   ├── preprocessing.py      # normalize_audio (16 kHz mono)
│       │   ├── transcriber.py        # WhisperTranscriber (faster-whisper)
│       │   ├── antispoof_onnx.py     # AntiSpoofONNX (mock + onnxruntime)
│       │   └── speaker_onnx.py       # SpeakerONNX (embeddings + coseno)
│       ├── llm/
│       │   ├── __init__.py
│       │   └── openrouter_client.py  # OpenRouterVishingClient (VishingAssessment)
│       ├── graph/
│       │   ├── __init__.py
│       │   ├── state.py              # ForensicGraphState (TypedDict)
│       │   └── workflow.py           # ForensicWorkflow (LangGraph StateGraph)
│       ├── memory/
│       │   ├── __init__.py
│       │   └── chroma_store.py       # ChromaStore (PersistentClient)
│       └── evals/
│           ├── __init__.py
│           └── metrics.py            # compute_eer, compute_fpr_fnr, eer_report
└── tests/
    ├── test_config_and_schemas.py
    ├── test_audio_preprocessing_and_transcriber.py
    ├── test_acoustic_and_chroma.py
    ├── test_llm_and_graph.py
    ├── test_api.py
    └── test_evals.py
```

---

## Notas de seguridad

- Las API keys nunca se hardcodean: se leen mediante `pydantic-settings` desde `.env` / entorno.
- Los modelos `.onnx` no se versionan en el repositorio (ignorados por `.gitignore`).
- El modo `ALLOW_MOCK_ACOUSTIC=true` permite desarrollo y pruebas locales sin depender de archivos de modelo reales.
# VoiceGuard-AI
