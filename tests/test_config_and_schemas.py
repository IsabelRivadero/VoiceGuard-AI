"""Pruebas unitarias de validación de configuración y esquemas."""

import pytest
from pydantic import ValidationError

from voiceguard.config import settings
from voiceguard.api.schemas import (
    AudioInput,
    AcousticMetrics,
    Transcription,
    ForensicVerdict,
)


def test_settings_loaded():
    """La configuración debe cargarse desde el entorno / .env."""
    assert settings is not None
    assert isinstance(settings.whisper_model_size, str)
    assert isinstance(settings.openrouter_chat_model, str)
    assert 0.0 <= settings.spoof_threshold <= 1.0
    assert 0.0 <= settings.speaker_sim_threshold <= 1.0
    assert isinstance(settings.allow_mock_acoustic, bool)


def test_audio_input_valid():
    """AudioInput debe aceptar datos válidos."""
    audio = AudioInput(
        audio_id="aud_001",
        sample_rate=16000,
        channels=1,
        duration_seconds=5.5,
    )
    assert audio.audio_id == "aud_001"
    assert audio.sample_rate == 16000
    assert audio.channels == 1


def test_audio_input_invalid_sample_rate():
    """Sample rate fuera de rango debe fallar la validación."""
    with pytest.raises(ValidationError):
        AudioInput(
            audio_id="aud_002",
            sample_rate=80000,
            channels=1,
            duration_seconds=5.0,
        )


def test_audio_input_negative_duration_fails():
    """Duración negativa debe fallar la validación."""
    with pytest.raises(ValidationError):
        AudioInput(
            audio_id="aud_003",
            sample_rate=16000,
            channels=1,
            duration_seconds=-1.0,
        )


def test_acoustic_metrics_valid():
    """AcousticMetrics debe aceptar valores válidos."""
    metrics = AcousticMetrics(
        spoof_probability=0.2,
        is_spoofed=False,
        speaker_similarity=0.85,
        acoustic_model_used="mock",
    )
    assert metrics.is_spoofed is False
    assert metrics.speaker_similarity == 0.85
    assert metrics.acoustic_model_used == "mock"


def test_acoustic_metrics_spoof_probability_out_of_range_fails():
    """spoof_probability fuera de [0,1] debe fallar."""
    with pytest.raises(ValidationError):
        AcousticMetrics(
            spoof_probability=1.5,
            is_spoofed=False,
            acoustic_model_used="mock",
        )


def test_transcription_valid():
    """Transcription debe aceptar datos válidos."""
    tx = Transcription(
        text="Hola, ¿quién habla?",
        language="es",
        duration_seconds=5.5,
        model_size="base",
    )
    assert tx.text == "Hola, ¿quién habla?"
    assert tx.language == "es"


def test_forensic_verdict_valid():
    """ForensicVerdict debe ensamblar todos los sub-esquemas."""
    verdict = ForensicVerdict(
        audio_id="aud_001",
        risk_level="bajo",
        is_vishing=False,
        confidence_score=0.1,
        acoustic_metrics=AcousticMetrics(
            spoof_probability=0.1,
            is_spoofed=False,
            acoustic_model_used="mock",
        ),
        transcription=Transcription(
            text="Hola",
            language="es",
            duration_seconds=1.0,
        ),
    )
    assert verdict.risk_level == "bajo"
    assert verdict.is_vishing is False
    assert verdict.audio_id == "aud_001"
    assert verdict.timestamp is not None
