"""Pruebas de preprocesamiento de audio y transcriber."""

from __future__ import annotations

import io
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceguard.api.schemas import Transcription
from voiceguard.audio.preprocessing import AudioError, NormalizedAudio, normalize_audio
from voiceguard.audio.transcriber import WhisperTranscriber


def _make_wav_bytes(
    freq: float = 440.0,
    duration_sec: float = 0.5,
    sample_rate: int = 44100,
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


def test_normalize_mono_16k_from_bytes():
    """Audio estéreo 44.1 kHz debe normalizarse a mono 16 kHz."""
    wav = _make_wav_bytes(sample_rate=44100, channels=1, duration_sec=0.5)
    audio = normalize_audio(wav)
    assert isinstance(audio, NormalizedAudio)
    assert audio.sample_rate == 16000
    assert audio.waveform.ndim == 1
    assert audio.waveform.dtype == np.float32
    assert audio.duration_sec > 0


def test_normalize_stereo_to_mono():
    """Audio estéreo 16 kHz debe convertirse a mono."""
    wav = _make_wav_bytes(sample_rate=16000, channels=2, duration_sec=0.5)
    audio = normalize_audio(wav)
    assert audio.waveform.ndim == 1
    assert audio.sample_rate == 16000


def test_normalize_from_bytesio():
    """BytesIO debe ser aceptado como entrada."""
    wav = _make_wav_bytes(sample_rate=16000, channels=1, duration_sec=0.3)
    audio = normalize_audio(io.BytesIO(wav))
    assert audio.sample_rate == 16000
    assert audio.waveform.ndim == 1


def test_empty_audio_raises():
    """Audio vacío debe lanzar AudioError."""
    with pytest.raises(AudioError):
        normalize_audio(b"")


def test_invalid_audio_raises():
    """Bytes que no son audio válido deben lanzar AudioError."""
    with pytest.raises(AudioError):
        normalize_audio(b"esto no es audio")


def test_transcriber_maps_to_transcription():
    """WhisperTranscriber debe mapear el resultado de WhisperModel a Transcription."""
    fake_model = MagicMock()
    fake_segment = MagicMock()
    fake_segment.text = "Hola mundo"
    fake_model.transcribe.return_value = ([fake_segment], MagicMock(language="es"))

    with patch("voiceguard.audio.transcriber.WhisperModel", return_value=fake_model):
        transcriber = WhisperTranscriber(
            model_size="base", device="cpu", compute_type="int8"
        )
        audio = NormalizedAudio(
            waveform=np.zeros(16000, dtype=np.float32),
            sample_rate=16000,
            duration_sec=1.0,
        )
        result = transcriber.transcribe(audio)

    assert isinstance(result, Transcription)
    assert result.text == "Hola mundo"
    assert result.language == "es"
    assert result.model_size == "base"
    assert result.duration_seconds == 1.0


def test_transcriber_default_compute_type_cpu():
    """En CPU el compute_type por defecto debe ser int8."""
    with patch("voiceguard.audio.transcriber.WhisperModel") as mock_model:
        transcriber = WhisperTranscriber(model_size="tiny", device="cpu")
        assert transcriber.compute_type == "int8"
        transcriber._load_model()
        mock_model.assert_called_with("tiny", device="cpu", compute_type="int8")


def test_transcriber_default_compute_type_cuda():
    """En CUDA el compute_type por defecto debe ser float16."""
    with patch("voiceguard.audio.transcriber.WhisperModel") as mock_model:
        transcriber = WhisperTranscriber(model_size="tiny", device="cuda")
        assert transcriber.compute_type == "float16"
        transcriber._load_model()
        mock_model.assert_called_with("tiny", device="cuda", compute_type="float16")
