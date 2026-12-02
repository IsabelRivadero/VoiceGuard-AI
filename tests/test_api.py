"""Pruebas de la API FastAPI de VoiceGuard-AI."""

from __future__ import annotations

import io
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceguard.api.main import app
from voiceguard.api.schemas import ForensicVerdict


def _make_wav_bytes(
    freq: float = 440.0,
    duration_sec: float = 0.5,
    sample_rate: int = 16000,
    channels: int = 1,
) -> bytes:
    """Genera un WAV de tono senoidal en memoria."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    data = np.sin(2 * np.pi * freq * t)
    if channels == 2:
        data = np.column_stack([data, data])
    data = (data * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())
    buf.seek(0)
    return buf.read()


# --------------------------------------------------------------------------- #
# Fixture del TestClient
# --------------------------------------------------------------------------- #


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


# --------------------------------------------------------------------------- #
# GET /health
# --------------------------------------------------------------------------- #


def test_health(client: TestClient):
    """GET /health debe retornar 200 y campos esperados."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "voiceguard-ai"
    assert "version" in body
    assert "allow_mock_acoustic" in body


# --------------------------------------------------------------------------- #
# POST /v1/forensics/analyze
# --------------------------------------------------------------------------- #


def _mock_analyze_deps(
    monkeypatch: pytest.MonkeyPatch,
    transcription_text: str = "Hola, ¿cómo estás?",
    risk_level: str = "bajo",
    is_vishing: bool = False,
    confidence: float = 0.8,
):
    """Mockea las dependencias del endpoint y retorna el veredicto esperado."""
    # normalize_audio -> NormalizedAudio
    from voiceguard.audio.preprocessing import NormalizedAudio

    waveform = np.zeros(16000, dtype=np.float32)
    norm_audio = NormalizedAudio(
        waveform=waveform, sample_rate=16000, duration_sec=1.0
    )

    mock_normalize = MagicMock(return_value=norm_audio)
    monkeypatch.setattr("voiceguard.api.main.normalize_audio", mock_normalize)

    # WhisperTranscriber -> Transcription
    from voiceguard.api.schemas import AcousticMetrics, Transcription

    mock_transcriber = MagicMock()
    mock_transcriber.transcribe.return_value = Transcription(
        text=transcription_text,
        language="es",
        duration_seconds=1.0,
        model_size="base",
    )
    monkeypatch.setattr(
        "voiceguard.api.main.WhisperTranscriber", lambda *a, **k: mock_transcriber
    )

    # ForensicWorkflow -> ForensicVerdict (con sub-esquemas reales, no MagicMock)
    expected_verdict = ForensicVerdict(
        audio_id="test.wav",
        risk_level=risk_level,
        is_vishing=is_vishing,
        confidence_score=confidence,
        acoustic_metrics=AcousticMetrics(
            spoof_probability=0.1,
            is_spoofed=False,
            speaker_similarity=0.9,
            acoustic_model_used="mock",
        ),
        transcription=Transcription(
            text=transcription_text,
            language="es",
            duration_seconds=1.0,
            model_size="base",
        ),
        openrouter_model="mock",
    )
    mock_workflow_instance = MagicMock()
    mock_workflow_instance.run.return_value = expected_verdict
    monkeypatch.setattr(
        "voiceguard.api.main.ForensicWorkflow",
        lambda *a, **k: mock_workflow_instance,
    )

    # OpenRouterVishingClient (se instancia en el workflow, pero mockeamos por seguridad)
    monkeypatch.setattr(
        "voiceguard.api.main.OpenRouterVishingClient",
        lambda *a, **k: MagicMock(),
    )

    return expected_verdict


def test_analyze_audio_success(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """POST /v1/forensics/analyze con WAV válido retorna ForensicVerdict."""
    expected = _mock_analyze_deps(
        monkeypatch,
        transcription_text="Hola mundo",
        risk_level="bajo",
        is_vishing=False,
        confidence=0.9,
    )

    wav = _make_wav_bytes(duration_sec=0.5)
    resp = client.post(
        "/v1/forensics/analyze",
        files={"file": ("test.wav", wav, "audio/wav")},
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["audio_id"] == expected.audio_id
    assert body["risk_level"] == expected.risk_level
    assert body["is_vishing"] == expected.is_vishing
    assert body["confidence_score"] == expected.confidence_score


def test_analyze_audio_empty_file(client: TestClient):
    """Archivo vacío debe retornar 400."""
    resp = client.post(
        "/v1/forensics/analyze",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400


def test_analyze_audio_invalid_audio(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Audio inválido (no WAV) debe retornar 400."""
    from voiceguard.audio.preprocessing import AudioError

    monkeypatch.setattr(
        "voiceguard.api.main.normalize_audio",
        MagicMock(side_effect=AudioError("No se pudo decodificar")),
    )

    resp = client.post(
        "/v1/forensics/analyze",
        files={"file": ("bad.wav", b"esto no es audio", "audio/wav")},
    )
    assert resp.status_code == 400


def test_analyze_audio_with_speaker_id(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Endpoint acepta speaker_id como parámetro opcional."""
    _mock_analyze_deps(monkeypatch, risk_level="medio", is_vishing=True)

    wav = _make_wav_bytes(duration_sec=0.3)
    resp = client.post(
        "/v1/forensics/analyze",
        files={"file": ("test.wav", wav, "audio/wav")},
        data={"speaker_id": "spk_001"},
    )
    assert resp.status_code == 200, resp.text


def test_analyze_audio_high_risk(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Caso de alto riesgo: veredicto critico."""
    _mock_analyze_deps(
        monkeypatch,
        transcription_text="Necesito tu contraseña ahora",
        risk_level="critico",
        is_vishing=True,
        confidence=0.95,
    )

    wav = _make_wav_bytes(duration_sec=0.5)
    resp = client.post(
        "/v1/forensics/analyze",
        files={"file": ("test.wav", wav, "audio/wav")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["risk_level"] == "critico"
    assert body["is_vishing"] is True
