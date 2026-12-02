"""Esquemas Pydantic v2 para la API forense de VoiceGuard-AI.

Define los contratos de datos para:
- Entrada de audio (AudioInput)
- Métricas acústicas de anti-spoofing y verificación de locutor (AcousticMetrics)
- Transcripción con faster-whisper (Transcription)
- Veredicto forense final (ForensicVerdict)
"""

from datetime import datetime, UTC
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict


class AudioInput(BaseModel):
    """Entrada de audio para análisis forense."""

    model_config = ConfigDict(from_attributes=True)

    audio_id: str = Field(..., description="Identificador único del segmento de audio")
    sample_rate: int = Field(
        default=16000,
        ge=8000,
        le=48000,
        description="Tasa de muestreo en Hz",
    )
    channels: int = Field(
        default=1,
        ge=1,
        le=2,
        description="Número de canales de audio",
    )
    duration_seconds: float = Field(..., gt=0, description="Duración del audio en segundos")
    waveform_b64: Optional[str] = Field(
        default=None,
        description="Waveform codificado en base64 (opcional)",
    )


class AcousticMetrics(BaseModel):
    """Métricas acústicas de anti-spoofing y verificación de locutor."""

    model_config = ConfigDict(from_attributes=True)

    spoof_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probabilidad de que el audio sea spoofing",
    )
    is_spoofed: bool = Field(..., description="Indicador de spoofing basado en umbral")
    speaker_similarity: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Similitud de locutor (0-1)",
    )
    acoustic_model_used: str = Field(
        default="mock",
        description="Modelo acústico utilizado (mock | onnxruntime)",
    )


class Transcription(BaseModel):
    """Resultado de transcripción con faster-whisper."""

    model_config = ConfigDict(from_attributes=True)

    text: str = Field(..., description="Texto transcrito")
    language: str = Field(default="es", description="Idioma detectado")
    duration_seconds: float = Field(..., ge=0, description="Duración procesada en segundos")
    model_size: str = Field(default="base", description="Tamaño del modelo Whisper usado")


class ForensicVerdict(BaseModel):
    """Veredicto forense final del sistema."""

    model_config = ConfigDict(from_attributes=True)

    audio_id: str = Field(..., description="Identificador del audio analizado")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Momento del análisis",
    )
    risk_level: str = Field(..., description="Nivel de riesgo: bajo/medio/alto/critico")
    is_vishing: bool = Field(..., description="Indicador de intento de vishing")
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Puntuación de confianza (0-1)",
    )
    acoustic_metrics: AcousticMetrics = Field(..., description="Métricas acústicas")
    transcription: Transcription = Field(..., description="Resultado de transcripción")
    openrouter_model: Optional[str] = Field(
        default=None,
        description="Modelo OpenRouter usado para el análisis semántico",
    )
