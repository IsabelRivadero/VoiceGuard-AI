"""Estado tipado del grafo forense de VoiceGuard-AI.

Define el TypedDict que circula por los nodos del grafo LangGraph, acopiando
los resultados de cada etapa: preprocesamiento, acústico, transcripción,
análisis semántico y veredicto final.
"""

from __future__ import annotations

from typing import Optional, TypedDict

from voiceguard.api.schemas import AcousticMetrics, ForensicVerdict, Transcription
from voiceguard.audio.antispoof_onnx import SpoofResult
from voiceguard.audio.preprocessing import NormalizedAudio
from voiceguard.audio.speaker_onnx import SpeakerResult
from voiceguard.llm.openrouter_client import VishingAssessment


class ForensicGraphState(TypedDict, total=False):
    """Estado del grafo forense (todos los campos son opcionales y se van rellenando por nodo)."""

    audio_id: str
    normalized_audio: Optional[NormalizedAudio]
    transcription: Optional[Transcription]
    acoustic_metrics: Optional[AcousticMetrics]
    spoof_result: Optional[SpoofResult]
    speaker_result: Optional[SpeakerResult]
    speaker_similarity: Optional[float]
    vishing_assessment: Optional[VishingAssessment]
    risk_level: Optional[str]
    is_vishing: Optional[bool]
    confidence_score: Optional[float]
    forensic_verdict: Optional[ForensicVerdict]
    error: Optional[str]
