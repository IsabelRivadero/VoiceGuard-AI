"""API REST de VoiceGuard-AI con FastAPI.

Expone endpoints para salud (/health) y análisis forense de audio
(/v1/forensics/analyze), orquestando preprocesamiento, transcripción,
anti-spoofing, verificación de locutor y el grafo LangGraph para producir
un ForensicVerdict.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Optional

import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from voiceguard.api.schemas import ForensicVerdict
from voiceguard.audio.preprocessing import AudioError, NormalizedAudio, normalize_audio
from voiceguard.audio.transcriber import WhisperTranscriber
from voiceguard.audio.variations import (
    RECORDINGS_DIR,
    VARIATIONS_DIR,
    save_recording,
    generate_variations,
    _decode_audio_bytes,
)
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


# --------------------------------------------------------------------------- #
# Endpoints de grabaciones y variaciones (VoiceGuard-Lab)
# --------------------------------------------------------------------------- #

@app.post(
    "/v1/recordings/save",
    tags=["recordings"],
)
async def save_recording_endpoint(
    file: UploadFile = File(..., description="Archivo de audio grabado (WAV, etc.)"),
) -> JSONResponse:
    """Guarda un audio grabado/subido en data/voice_experiments/recordings/.

    Devuelve la ruta relativa y metadatos del archivo guardado. El audio se
    normaliza a 16 kHz mono para consistencia con el resto del pipeline.
    """
    try:
        raw = await file.read()
    except Exception as exc:
        logger.error("No se pudo leer el archivo subido: %s", exc)
        raise HTTPException(status_code=400, detail="No se pudo leer el archivo de audio")

    if not raw:
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío")

    try:
        info = save_recording(raw, output_dir=RECORDINGS_DIR, filename=file.filename)
    except AudioError as exc:
        logger.warning("Audio inválido para grabación: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Error guardando grabación: %s", exc)
        raise HTTPException(
            status_code=422, detail=f"Error guardando grabación: {exc}"
        )

    return JSONResponse(content=info)


@app.post(
    "/v1/variations/generate",
    tags=["variations"],
)
async def generate_variations_endpoint(
    file: UploadFile = File(..., description="Archivo de audio base (WAV, etc.)"),
    kinds: Optional[str] = Form(
        default=None,
        description="Tipos de variación separados por coma (speed,pitch,telephone,noise). Default: todas",
    ),
) -> JSONResponse:
    """Genera variaciones controladas de un audio y las guarda en disco.

    Las variaciones se escriben en data/voice_experiments/variations/ y se
    devuelve la lista de metadatos (variation_id, kind, file_path, description,
    sample_rate, duration_sec). Cada variación puede analizarse posteriormente
    con POST /v1/forensics/analyze.
    """
    try:
        raw = await file.read()
    except Exception as exc:
        logger.error("No se pudo leer el archivo subido: %s", exc)
        raise HTTPException(status_code=400, detail="No se pudo leer el archivo de audio")

    if not raw:
        raise HTTPException(status_code=400, detail="El archivo de audio está vacío")

    # Decodificar audio (soporta WAV directo y formatos de navegador vía ffmpeg)
    try:
        waveform, sample_rate = _decode_audio_bytes(raw, file.filename)
    except AudioError as exc:
        logger.warning("Audio inválido para variaciones: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))

    base_audio = NormalizedAudio(
        waveform=waveform, sample_rate=sample_rate, duration_sec=0.0
    )

    kind_list = None
    if kinds:
        kind_list = [k.strip() for k in kinds.split(",") if k.strip()]
        valid_kinds = {"speed", "pitch", "telephone", "noise"}
        invalid = [k for k in kind_list if k not in valid_kinds]
        if invalid:
            raise HTTPException(
                status_code=400,
                detail=f"Tipos de variación inválidos: {invalid}. Válidos: {sorted(valid_kinds)}",
            )

    try:
        results = generate_variations(
            audio_input=base_audio,
            output_dir=VARIATIONS_DIR,
            kinds=kind_list,
        )
    except Exception as exc:
        logger.exception("Error generando variaciones: %s", exc)
        raise HTTPException(
            status_code=422, detail=f"Error generando variaciones: {exc}"
        )

    return JSONResponse(
        content={
            "base_audio_id": file.filename or "audio_upload",
            "variations": [
                {
                    "variation_id": r.variation_id,
                    "kind": r.kind,
                    "file_path": r.file_path,
                    "description": r.description,
                    "sample_rate": r.sample_rate,
                    "duration_sec": r.duration_sec,
                }
                for r in results
            ],
            "count": len(results),
        }
    )


@app.get(
    "/v1/variations/{variation_id}/file",
    tags=["variations"],
    include_in_schema=False,
)
async def get_variation_file(variation_id: str):
    """Sirve el archivo WAV de una variación generada (para reproductor de audio)."""
    for candidate in VARIATIONS_DIR.glob(f"{variation_id}.wav"):
        return FileResponse(str(candidate), media_type="audio/wav")
    raise HTTPException(status_code=404, detail="Variación no encontrada")


@app.get(
    "/v1/recordings/{filename}",
    tags=["recordings"],
    include_in_schema=False,
)
async def get_recording_file(filename: str):
    """Sirve el archivo WAV de una grabación guardada (para reproductor/análisis)."""
    file_path = RECORDINGS_DIR / filename
    if file_path.exists():
        return FileResponse(str(file_path), media_type="audio/wav")
    raise HTTPException(status_code=404, detail="Grabación no encontrada")
