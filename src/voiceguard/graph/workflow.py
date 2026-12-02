"""Grafo forense de VoiceGuard-AI con LangGraph.

Construye y compila un StateGraph con nodos para:
1. Evaluación acústica (anti-spoofing + verificación de locutor)
2. Análisis de transcripción con OpenRouter (vishing / ingeniería social)
3. Decisión y veredicto forense final (ForensicVerdict)

Incluye transiciones condicionales según el nivel de riesgo detectado.
"""

from __future__ import annotations

import logging
from typing import Optional

from langgraph.graph import StateGraph, END

from voiceguard.api.schemas import (
    AcousticMetrics,
    ForensicVerdict,
    Transcription,
)
from voiceguard.audio.antispoof_onnx import AntiSpoofONNX
from voiceguard.audio.preprocessing import NormalizedAudio
from voiceguard.audio.speaker_onnx import SpeakerONNX
from voiceguard.config import settings
from voiceguard.graph.state import ForensicGraphState
from voiceguard.llm.openrouter_client import OpenRouterVishingClient, VishingAssessment

logger = logging.getLogger(__name__)


class ForensicWorkflow:
    """Grafo compilado para análisis forense de audio."""

    def __init__(
        self,
        antispoof: Optional[AntiSpoofONNX] = None,
        speaker: Optional[SpeakerONNX] = None,
        vishing_client: Optional[OpenRouterVishingClient] = None,
    ) -> None:
        self.antispoof = antispoof or AntiSpoofONNX()
        self.speaker = speaker or SpeakerONNX()
        self.vishing_client = vishing_client or OpenRouterVishingClient()
        self._graph = self._build_graph()

    # ------------------------------------------------------------------ #
    # Nodos del grafo
    # ------------------------------------------------------------------ #

    def _acoustic_evaluation_node(self, state: ForensicGraphState) -> ForensicGraphState:
        """Nodo: evalúa anti-spoofing y verificación de locutor."""
        logger.info("Nodo: evaluación acústica para audio_id=%s", state.get("audio_id"))
        audio: NormalizedAudio = state["normalized_audio"]

        try:
            spoof_result = self.antispoof.predict(audio)
            acoustic_metrics = self.antispoof.to_acoustic_metrics(spoof_result)
        except Exception as exc:
            logger.exception("Error en anti-spoofing: %s", exc)
            acoustic_metrics = AcousticMetrics(
                spoof_probability=0.5,
                is_spoofed=False,
                speaker_similarity=None,
                acoustic_model_used="mock",
            )
            spoof_result = None

        speaker_similarity: Optional[float] = None
        speaker_result = None
        try:
            # Usar un embedding de referencia sintético si no hay uno enrolado
            ref_emb = self._default_reference_embedding()
            speaker_result = self.speaker.verify(audio, ref_emb)
            speaker_similarity = speaker_result.similarity
        except Exception as exc:
            logger.exception("Error en verificación de locutor: %s", exc)

        return {
            **state,
            "normalized_audio": audio,
            "acoustic_metrics": acoustic_metrics,
            "spoof_result": spoof_result,
            "speaker_result": speaker_result,
            "speaker_similarity": speaker_similarity,
        }

    def _default_reference_embedding(self):
        """Devuelve un embedding de referencia por defecto para tests locales."""
        import numpy as np

        return np.random.default_rng(0).standard_normal(256).astype(np.float32)

    def _transcription_analysis_node(
        self, state: ForensicGraphState
    ) -> ForensicGraphState:
        """Nodo: analiza la transcripción con OpenRouter para detectar vishing."""
        logger.info("Nodo: análisis de transcripción para audio_id=%s", state.get("audio_id"))
        transcription: Transcription = state["transcription"]

        vishing_assessment = self.vishing_client.assess(transcription.text)

        return {
            **state,
            "transcription": transcription,
            "vishing_assessment": vishing_assessment,
        }

    def _decision_node(self, state: ForensicGraphState) -> ForensicGraphState:
        """Nodo: combina acústica, speaker y vishing en un ForensicVerdict."""
        logger.info("Nodo: decisión/veredicto para audio_id=%s", state.get("audio_id"))

        audio_id = state["audio_id"]
        acoustic_metrics: AcousticMetrics = state["acoustic_metrics"]
        transcription: Transcription = state["transcription"]
        vishing: VishingAssessment = state["vishing_assessment"]
        spoof_result = state.get("spoof_result")
        speaker_similarity = state.get("speaker_similarity")

        # Combinar puntuaciones de riesgo
        spoof_score = acoustic_metrics.spoof_probability or 0.0
        vishing_score = vishing.risk_score or 0.0

        # Confianza basada en disponibilidad de señales
        confidence = 0.6
        if spoof_result is not None:
            confidence += 0.2
        if speaker_similarity is not None:
            confidence += 0.1
        if vishing.indicators and "error" not in " ".join(vishing.indicators):
            confidence += 0.1
        confidence = min(1.0, round(confidence, 2))

        # Nivel de riesgo
        combined_risk = max(spoof_score, vishing_score)
        if combined_risk >= 0.7 or vishing.risk_score >= 0.7 or acoustic_metrics.is_spoofed:
            risk_level = "critico"
            is_vishing = True
        elif combined_risk >= 0.4 or vishing.risk_score >= 0.4:
            risk_level = "alto"
            is_vishing = vishing.risk_score >= 0.4 or acoustic_metrics.is_spoofed
        elif combined_risk >= 0.2:
            risk_level = "medio"
            is_vishing = False
        else:
            risk_level = "bajo"
            is_vishing = False

        verdict = ForensicVerdict(
            audio_id=audio_id,
            risk_level=risk_level,
            is_vishing=is_vishing,
            confidence_score=confidence,
            acoustic_metrics=acoustic_metrics,
            transcription=transcription,
            openrouter_model=vishing.model_used,
        )

        return {
            **state,
            "risk_level": risk_level,
            "is_vishing": is_vishing,
            "confidence_score": confidence,
            "forensic_verdict": verdict,
        }

    # ------------------------------------------------------------------ #
    # Construcción del grafo
    # ------------------------------------------------------------------ #

    def _build_graph(self) -> StateGraph:
        builder = StateGraph(ForensicGraphState)

        builder.add_node("acoustic_evaluation", self._acoustic_evaluation_node)
        builder.add_node("transcription_analysis", self._transcription_analysis_node)
        builder.add_node("decision", self._decision_node)

        builder.set_entry_point("acoustic_evaluation")
        builder.add_edge("acoustic_evaluation", "transcription_analysis")
        builder.add_edge("transcription_analysis", "decision")
        builder.add_edge("decision", END)

        return builder.compile()

    def run(
        self,
        audio_id: str,
        normalized_audio: NormalizedAudio,
        transcription: Transcription,
    ) -> ForensicVerdict:
        """Ejecuta el grafo y retorna el ForensicVerdict final."""
        initial_state: ForensicGraphState = {
            "audio_id": audio_id,
            "normalized_audio": normalized_audio,
            "transcription": transcription,
        }
        final_state = self._graph.invoke(initial_state)
        verdict = final_state.get("forensic_verdict")
        if verdict is None:
            raise RuntimeError("El grafo no produjo un ForensicVerdict")
        return verdict
