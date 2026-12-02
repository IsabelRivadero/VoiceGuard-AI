"""API REST de VoiceGuard-AI con FastAPI.

Expone endpoints para salud (/health) y análisis forense de audio
(/v1/forensics/analyze), orquestando preprocesamiento, transcripción,
anti-spoofing, verificación de locutor y el grafo LangGraph para producir
un ForensicVerdict.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from voiceguard.api.schemas import ForensicVerdict
from voiceguard.audio.preprocessing import AudioError, NormalizedAudio, normalize_audio
from voiceguard.audio.transcriber import WhisperTranscriber
from voiceguard.config import settings
from voiceguard.graph.workflow import ForensicWorkflow
from voiceguard.llm.openrouter_client import OpenRouterVishingClient

logger = logging.getLogger(__name__)

app = FastAPI(
    title="VoiceGuard-AI",
    description="Sistema forense de audio para detección de vishing y anti-spoofing",
    version="0.1.0",
)

# Archivos estáticos de la interfaz web (HTML/CSS/JS)
_static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/ui", tags=["ui"], include_in_schema=False)
async def ui() -> FileResponse:
    """Sirve la interfaz web de VoiceGuard-AI."""
    return FileResponse(str(_static_dir / "index.html"))


@app.get("/", tags=["ui"], include_in_schema=False)
async def root() -> FileResponse:
    """Redirige la raíz a la interfaz web."""
    return FileResponse(str(_static_dir / "index.html"))


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@app.get("/health", tags=["health"])
async def health() -> dict:
    """Endpoint de salud. Retorna estado básico de la API."""
    return {
        "status": "ok",
        "service": "voiceguard-ai",
        "version": "0.1.0",
        "allow_mock_acoustic": settings.allow_mock_acoustic,
        "whisper_model": settings.whisper_model_size,
        "openrouter_model": settings.openrouter_chat_model,
    }


@app.post(
    "/v1/forensics/analyze",
    tags=["forensics"],
)
async def analyze_audio(
    file: UploadFile = File(..., description="Archivo de audio (WAV, etc.)"),
    speaker_id: Optional[str] = Form(
        default=None, description="ID de locutor autorizado (metadatos, opcional)"
    ),
    reference_embedding: Optional[str] = Form(
        default=None,
        description="Embedding de referencia como JSON (lista de floats), opcional",
    ),
) -> JSONResponse:
    """Analiza un archivo de audio y devuelve un ForensicVerdict.

    Orquesta:
    1. Lectura y normalización del audio a 16 kHz mono.
    2. Transcripción con faster-whisper.
    3. Anti-spoofing y verificación de locutor (ONNX o mock).
    4. Análisis semántico de vishing con OpenRouter.
    5. Decisión final mediante el grafo LangGraph.

    Args:
        file: archivo de audio subido.
        speaker_id: identificador de locutor (metadatos opcionales).
        reference_embedding: embedding de referencia como JSON, opcional.

    Returns:
        JSONResponse con el ForensicVerdict serializado.

    Raises:
        HTTPException(400): si el audio está vacío o es inválido.
        HTTPException(422): si falla la transcripción o el grafo.
    """
    try:
        raw = await file.read()
    except Exception as exc:
        logger.error("No se pudo leer el archivo subido: %s", exc)
        raise HTTPException(status_code=400, detail="No se pudo leer el archivo de audio")

    if not raw:
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío")

    # 1. Normalización a 16 kHz mono
    try:
        normalized: NormalizedAudio = normalize_audio(raw)
    except AudioError as exc:
        logger.warning("Audio inválido: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))

    # 2. Transcripción con faster-whisper
    try:
        transcriber = WhisperTranscriber()
        transcription = transcriber.transcribe(normalized)
    except Exception as exc:
        logger.exception("Error en transcripción: %s", exc)
        raise HTTPException(
            status_code=422, detail=f"Error en transcripción: {exc}"
        )

    # 3. Parseo opcional de reference_embedding (JSON -> np.ndarray)
    ref_embedding = None
    if reference_embedding:
        try:
            emb_list = json.loads(reference_embedding)
            ref_embedding = np.asarray(emb_list, dtype=np.float32)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning("reference_embedding inválido: %s", exc)
            raise HTTPException(
                status_code=400,
                detail="reference_embedding debe ser una lista JSON de floats",
            )

    if speaker_id:
        logger.info("speaker_id recibido (metadatos): %s", speaker_id)

    # 4. Ejecutar grafo forense (acústica + vishing + decisión)
    try:
        vishing_client = OpenRouterVishingClient()
        workflow = ForensicWorkflow(vishing_client=vishing_client)
        verdict: ForensicVerdict = workflow.run(
            audio_id=file.filename or "audio_upload",
            normalized_audio=normalized,
            transcription=transcription,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error ejecutando el grafo forense: %s", exc)
        raise HTTPException(
            status_code=422, detail=f"Error en el análisis forense: {exc}"
        )

    return JSONResponse(content=verdict.model_dump(mode="json"))
