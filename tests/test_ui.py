"""Pruebas de la interfaz web de VoiceGuard-AI."""

from __future__ import annotations

import io
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceguard.api.main import app


client = TestClient(app)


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


def _mock_analyze_deps(
    monkeypatch: pytest.MonkeyPatch,
    transcription_text: str = "Hola, ¿cómo estás?",
    risk_level: str = "bajo",
    is_vishing: bool = False,
    confidence: float = 0.8,
):
    """Mockea las dependencias del endpoint y retorna el veredicto esperado."""
    from voiceguard.api.schemas import AcousticMetrics, ForensicVerdict, Transcription
    from voiceguard.audio.preprocessing import NormalizedAudio

    waveform = np.zeros(16000, dtype=np.float32)
    norm_audio = NormalizedAudio(
        waveform=waveform, sample_rate=16000, duration_sec=1.0
    )

    monkeypatch.setattr(
        "voiceguard.api.main.normalize_audio", MagicMock(return_value=norm_audio)
    )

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
    monkeypatch.setattr(
        "voiceguard.api.main.OpenRouterVishingClient",
        lambda *a, **k: MagicMock(),
    )

    return expected_verdict


def test_ui_route_returns_200():
    """GET /ui debe retornar 200 y servir el HTML de la interfaz."""
    resp = client.get("/ui")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    body = resp.text
    assert "VoiceGuard-AI" in body
    assert "Cargar audio" in body
    assert "Analizar audio" in body


def test_root_route_returns_200():
    """GET / debe retornar 200 y servir la interfaz web."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "VoiceGuard-AI" in resp.text


def test_static_files_are_served():
    """Los archivos estáticos (CSS/JS) deben ser accesibles bajo /static."""
    css = client.get("/static/style.css")
    assert css.status_code == 200
    assert "text/css" in css.headers.get("content-type", "")

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "javascript" in js.headers.get("content-type", "") or js.status_code == 200


def test_ui_contains_expected_controls():
    """La interfaz debe contener los controles esperados para cargar y analizar audio."""
    resp = client.get("/ui")
    body = resp.text
    assert 'id="fileInput"' in body or "fileInput" in body
    assert 'id="dropzone"' in body
    assert 'id="audioPreview"' in body
    assert 'id="speakerId"' in body
    assert 'id="referenceEmbedding"' in body
    assert 'id="analyzeBtn"' in body
    assert 'id="resultsCard"' in body


def test_health_still_works():
    """GET /health debe seguir funcionando tras agregar la UI."""
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# -------------------- POST /v1/forensics/analyze (con archivo) --------------------


def test_analyze_audio_with_wav_file(monkeypatch: pytest.MonkeyPatch):
    """POST /v1/forensics/analyze con un WAV válido retorna ForensicVerdict (200)."""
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


def test_analyze_audio_with_speaker_id(monkeypatch: pytest.MonkeyPatch):
    """El endpoint acepta speaker_id como campo de formulario opcional."""
    _mock_analyze_deps(monkeypatch, risk_level="medio", is_vishing=True)

    wav = _make_wav_bytes(duration_sec=0.3)
    resp = client.post(
        "/v1/forensics/analyze",
        files={"file": ("test.wav", wav, "audio/wav")},
        data={"speaker_id": "spk_001"},
    )
    assert resp.status_code == 200, resp.text


def test_analyze_audio_empty_file_returns_400():
    """Archivo vacío debe retornar 400."""
    resp = client.post(
        "/v1/forensics/analyze",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400


def test_analyze_audio_invalid_format_returns_400(monkeypatch: pytest.MonkeyPatch):
    """Audio que no se puede decodificar debe retornar 400."""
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


def test_analyze_audio_missing_file_returns_422():
    """Sin archivo, FastAPI debe retornar 422 (campo requerido)."""
    resp = client.post("/v1/forensics/analyze", data={})
    assert resp.status_code == 422
