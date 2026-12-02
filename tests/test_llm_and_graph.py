"""Pruebas de OpenRouterVishingClient y el grafo forense LangGraph."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceguard.api.schemas import (
    AcousticMetrics,
    ForensicVerdict,
    Transcription,
)
from voiceguard.audio.preprocessing import NormalizedAudio
from voiceguard.graph.state import ForensicGraphState
from voiceguard.graph.workflow import ForensicWorkflow
from voiceguard.llm.openrouter_client import (
    OPENROUTER_BASE_URL,
    OpenRouterVishingClient,
    VishingAssessment,
)


# ==================== OpenRouterVishingClient ====================


def _fake_completion(content: str) -> MagicMock:
    """Crea un mock de completion de OpenAI que devuelve el contenido dado."""
    msg = MagicMock()
    msg.content = content
    choice = MagicMock()
    choice.message = msg
    completion = MagicMock()
    completion.choices = [choice]
    return completion


def test_openrouter_client_init_reads_settings():
    """El cliente debe leer API key y modelo de Settings."""
    client = OpenRouterVishingClient()
    assert client.base_url == OPENROUTER_BASE_URL
    assert client.model == settings_openrouter_model()


def settings_openrouter_model() -> str:
    from voiceguard.config import settings

    return settings.openrouter_chat_model


def test_openrouter_client_assess_valid_json():
    """El cliente debe parsear una respuesta JSON válida del modelo."""
    client = OpenRouterVishingClient(api_key="sk-or-test")
    fake = _fake_completion(
        '{"risk_score": 0.85, "indicators": ["urgencia", "solicitud_credenciales"], "summary": "Intento de vishing detectado"}'
    )
    with patch.object(client, "_client", new_callable=MagicMock) as mock_client:
        mock_client.chat.completions.create.return_value = fake
        result = client.assess("Necesito tu contraseña ahora mismo o bloqueo tu cuenta.")

    assert isinstance(result, VishingAssessment)
    assert result.risk_score == 0.85
    assert "urgencia" in result.indicators
    assert "solicitud_credenciales" in result.indicators
    assert "vishing" in result.summary.lower()
    assert result.model_used == client.model


def test_openrouter_client_assess_empty_text():
    """Texto vacío debe retornar riesgo 0 sin llamar a la API."""
    client = OpenRouterVishingClient(api_key="sk-or-test")
    result = client.assess("")
    assert result.risk_score == 0.0
    assert "texto_vacio" in result.indicators


def test_openrouter_client_assess_malformed_json():
    """Respuesta no parseable debe retornar riesgo medio sin romper el flujo."""
    client = OpenRouterVishingClient(api_key="sk-or-test")
    fake = _fake_completion("esto no es json valido")
    with patch.object(client, "_client", new_callable=MagicMock) as mock_client:
        mock_client.chat.completions.create.return_value = fake
        result = client.assess("Hola, ¿cómo estás?")

    assert result.risk_score == 0.5
    assert "respuesta_no_parseable" in result.indicators


def test_openrouter_client_assess_clamped_risk_score():
    """risk_score fuera de rango debe clampsearse a [0, 1]."""
    client = OpenRouterVishingClient(api_key="sk-or-test")
    fake = _fake_completion('{"risk_score": 1.5, "indicators": [], "summary": "x"}')
    with patch.object(client, "_client", new_callable=MagicMock) as mock_client:
        mock_client.chat.completions.create.return_value = fake
        result = client.assess("texto")

    assert result.risk_score == 1.0


# ==================== ForensicWorkflow / Grafo ====================


def _make_audio(duration_sec: float = 0.5, sample_rate: int = 16000) -> NormalizedAudio:
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    waveform = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return NormalizedAudio(waveform=waveform, sample_rate=sample_rate, duration_sec=duration_sec)


def _make_transcription(text: str) -> Transcription:
    return Transcription(text=text, language="es", duration_seconds=1.0, model_size="base")


def _make_workflow_with_mocks(vishing_assessment: VishingAssessment) -> ForensicWorkflow:
    """Crea un workflow con todos los servicios mockeados."""
    antispoof = MagicMock()
    antispoof.predict.return_value = MagicMock(
        spoof_score=0.1, is_spoof=False, model_used="mock"
    )
    antispoof.to_acoustic_metrics.return_value = AcousticMetrics(
        spoof_probability=0.1,
        is_spoofed=False,
        speaker_similarity=0.9,
        acoustic_model_used="mock",
    )

    speaker = MagicMock()
    speaker.verify.return_value = MagicMock(
        embedding=np.zeros(256, dtype=np.float32),
        similarity=0.9,
        is_match=True,
        model_used="mock",
    )

    vishing_client = MagicMock()
    vishing_client.assess.return_value = vishing_assessment

    return ForensicWorkflow(
        antispoof=antispoof, speaker=speaker, vishing_client=vishing_client
    )


def test_graph_low_risk_path():
    """Caminho de bajo riesgo: veredicto 'bajo' sin vishing."""
    assessment = VishingAssessment(
        risk_score=0.1, indicators=[], summary="Sin señales de vishing.", model_used="mock"
    )
    workflow = _make_workflow_with_mocks(assessment)
    audio = _make_audio()
    tx = _make_transcription("Hola, ¿cómo estás? Todo bien aquí.")

    verdict = workflow.run("aud_low", audio, tx)

    assert isinstance(verdict, ForensicVerdict)
    assert verdict.audio_id == "aud_low"
    assert verdict.risk_level == "bajo"
    assert verdict.is_vishing is False
    assert verdict.confidence_score > 0
    assert verdict.openrouter_model == "mock"


def test_graph_high_risk_spoofing():
    """Caminho de alto riesgo: spoofing detectado -> 'critico', is_vishing=True."""
    assessment = VishingAssessment(
        risk_score=0.2, indicators=[], summary="Texto benigno.", model_used="mock"
    )
    workflow = _make_workflow_with_mocks(assessment)

    # Sobrescribir antispoof para que reporte spoofing alto
    workflow.antispoof.predict.return_value = MagicMock(
        spoof_score=0.9, is_spoof=True, model_used="mock"
    )
    workflow.antispoof.to_acoustic_metrics.return_value = AcousticMetrics(
        spoof_probability=0.9,
        is_spoofed=True,
        speaker_similarity=0.5,
        acoustic_model_used="mock",
    )

    audio = _make_audio()
    tx = _make_transcription("Hola, ¿quién habla?")

    verdict = workflow.run("aud_spoof", audio, tx)

    assert isinstance(verdict, ForensicVerdict)
    assert verdict.risk_level == "critico"
    assert verdict.is_vishing is True
    assert verdict.acoustic_metrics.is_spoofed is True


def test_graph_high_risk_vishing():
    """Caminho de alto riesgo: vishing detectado por OpenRouter."""
    assessment = VishingAssessment(
        risk_score=0.9,
        indicators=["urgencia", "solicitud_credenciales"],
        summary="Intento claro de vishing.",
        model_used="mock",
    )
    workflow = _make_workflow_with_mocks(assessment)
    audio = _make_audio()
    tx = _make_transcription("Necesito tu contraseña ahora mismo.")

    verdict = workflow.run("aud_vishing", audio, tx)

    assert isinstance(verdict, ForensicVerdict)
    assert verdict.risk_level == "critico"
    assert verdict.is_vishing is True
    assert verdict.confidence_score > 0


def test_graph_intermediate_risk():
    """Caminho intermedio: riesgo medio."""
    assessment = VishingAssessment(
        risk_score=0.35,
        indicators=["presion_emocional"],
        summary="Posible intento de ingeniería social leve.",
        model_used="mock",
    )
    workflow = _make_workflow_with_mocks(assessment)
    audio = _make_audio()
    tx = _make_transcription("Por favor, ayúdame con este problema urgente.")

    verdict = workflow.run("aud_medium", audio, tx)

    assert isinstance(verdict, ForensicVerdict)
    assert verdict.risk_level in ("medio", "alto")
    assert verdict.confidence_score > 0


def test_graph_run_returns_forensic_verdict():
    """El grafo siempre debe devolver un ForensicVerdict válido."""
    assessment = VishingAssessment(
        risk_score=0.0, indicators=[], summary="ok", model_used="mock"
    )
    workflow = _make_workflow_with_mocks(assessment)
    audio = _make_audio()
    tx = _make_transcription("Prueba de grafo.")

    verdict = workflow.run("aud_final", audio, tx)

    assert isinstance(verdict, ForensicVerdict)
    assert verdict.audio_id == "aud_final"
    assert verdict.risk_level in ("bajo", "medio", "alto", "critico")
    assert isinstance(verdict.is_vishing, bool)
    assert 0.0 <= verdict.confidence_score <= 1.0
    assert verdict.transcription is not None
    assert verdict.acoustic_metrics is not None
