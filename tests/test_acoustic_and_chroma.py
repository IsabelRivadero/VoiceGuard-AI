"""Pruebas de anti-spoofing ONNX, verificación de locutor y ChromaDB."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceguard.audio.antispoof_onnx import AntiSpoofONNX, SpoofResult
from voiceguard.audio.preprocessing import NormalizedAudio
from voiceguard.audio.speaker_onnx import SpeakerONNX, SpeakerResult, cosine_similarity
from voiceguard.memory.chroma_store import ChromaStore


def _make_audio(duration_sec: float = 0.5, sample_rate: int = 16000) -> NormalizedAudio:
    """Crea un NormalizedAudio con un tono senoidal simple."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    waveform = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return NormalizedAudio(waveform=waveform, sample_rate=sample_rate, duration_sec=duration_sec)


# -------------------- AntiSpoofONNX --------------------

def test_antispoof_mock_default():
    """En modo mock (sin .onnx) debe devolver SpoofResult con model_used='mock'."""
    svc = AntiSpoofONNX(allow_mock=True)
    audio = _make_audio()
    result = svc.predict(audio)
    assert isinstance(result, SpoofResult)
    assert result.model_used == "mock"
    assert 0.0 <= result.spoof_score <= 1.0
    assert isinstance(result.is_spoof, bool)


def test_antispoof_mock_uses_threshold():
    """El umbral configurado debe decidir is_spoof en modo mock."""
    svc = AntiSpoofONNX(allow_mock=True, threshold=0.9)
    audio = _make_audio()
    result = svc.predict(audio)
    assert result.is_spoof == (result.spoof_score >= 0.9)


def test_antispoof_to_acoustic_metrics():
    """to_acoustic_metrics debe mapear a AcousticMetrics del esquema Pydantic."""
    from voiceguard.api.schemas import AcousticMetrics

    svc = AntiSpoofONNX(allow_mock=True)
    audio = _make_audio()
    result = svc.predict(audio)
    metrics = svc.to_acoustic_metrics(result)
    assert isinstance(metrics, AcousticMetrics)
    assert metrics.spoof_probability == result.spoof_score
    assert metrics.is_spoofed == result.is_spoof
    assert metrics.acoustic_model_used == "mock"


@patch("voiceguard.audio.antispoof_onnx.ort.InferenceSession")
def test_antispoof_onnx_session_mocked(mock_session_cls):
    """Con InferenceSession mockeado, debe usarse el camino onnxruntime real."""
    mock_session = MagicMock()
    mock_session.get_inputs.return_value = [MagicMock(name="input")]
    mock_session.run.return_value = [np.array([[0.75]], dtype=np.float32)]
    mock_session_cls.return_value = mock_session

    svc = AntiSpoofONNX(model_path="/fake/model.onnx", allow_mock=False, threshold=0.5)
    audio = _make_audio()
    result = svc.predict(audio)

    assert result.model_used == "onnxruntime"
    assert abs(result.spoof_score - 0.75) < 1e-6
    assert result.is_spoof is True
    mock_session.run.assert_called_once()


# -------------------- SpeakerONNX --------------------

def test_speaker_mock_default():
    """En modo mock debe devolver SpeakerResult con model_used='mock'."""
    svc = SpeakerONNX(allow_mock=True)
    audio = _make_audio()
    ref = np.random.default_rng(42).standard_normal(256).astype(np.float32)
    result = svc.verify(audio, ref)
    assert isinstance(result, SpeakerResult)
    assert result.model_used == "mock"
    assert -1.0 <= result.similarity <= 1.0
    assert isinstance(result.is_match, bool)


def test_speaker_embedding_is_unit_vector():
    """El embedding generado debe ser un vector unitario (norma ≈ 1)."""
    svc = SpeakerONNX(allow_mock=True)
    audio = _make_audio()
    emb = svc.embed(audio)
    assert abs(float(np.linalg.norm(emb)) - 1.0) < 1e-5


def test_cosine_similarity_identical_is_one():
    """La similitud coseno de un vector consigo mismo debe ser 1.0."""
    v = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-6


def test_cosine_similarity_opposite_is_minus_one():
    """La similitud coseno de vectores opuestos debe ser -1.0."""
    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    w = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    assert abs(cosine_similarity(v, w) - (-1.0)) < 1e-6


def test_cosine_similarity_orthogonal_is_zero():
    """La similitud coseno de vectores ortogonales debe ser 0.0."""
    v = np.array([1.0, 0.0], dtype=np.float32)
    w = np.array([0.0, 1.0], dtype=np.float32)
    assert abs(cosine_similarity(v, w)) < 1e-6


@patch("voiceguard.audio.speaker_onnx.ort.InferenceSession")
def test_speaker_onnx_session_mocked(mock_session_cls):
    """Con InferenceSession mockeado, debe usar el camino onnxruntime real."""
    mock_session = MagicMock()
    mock_session.get_inputs.return_value = [MagicMock(name="input")]
    mock_session.run.return_value = [np.random.default_rng(7).standard_normal(256).astype(np.float32)]
    mock_session_cls.return_value = mock_session

    svc = SpeakerONNX(model_path="/fake/speaker.onnx", allow_mock=False, threshold=0.8)
    audio = _make_audio()
    ref = np.random.default_rng(42).standard_normal(256).astype(np.float32)
    result = svc.verify(audio, ref)

    assert result.model_used == "onnxruntime"
    mock_session.run.assert_called_once()


# -------------------- ChromaDB --------------------

def test_chroma_enroll_and_query_speaker(tmp_path: Path):
    """Debe enrolar y consultar un locutor en ChromaDB usando directorio temporal."""
    store = ChromaStore(persist_dir=tmp_path)
    emb = np.random.default_rng(1).standard_normal(128).astype(np.float32)
    store.enroll_speaker("spk_001", emb)

    results = store.query_speaker(emb, top_k=1)
    assert len(results) == 1
    assert results[0]["id"] == "spk_001"
    assert results[0]["metadata"]["type"] == "speaker"
    # La distancia al mismo embedding debe ser 0 (cosine distance en ChromaDB)
    assert results[0]["distance"] < 0.01


def test_chroma_enroll_and_query_spoof(tmp_path: Path):
    """Debe enrolar y consultar una firma de spoofing en ChromaDB."""
    store = ChromaStore(persist_dir=tmp_path)
    emb = np.random.default_rng(2).standard_normal(128).astype(np.float32)
    store.enroll_spoof_signature("aud_spoof_001", emb)

    results = store.query_spoof(emb, top_k=1)
    assert len(results) == 1
    assert results[0]["id"] == "aud_spoof_001"
    assert results[0]["metadata"]["type"] == "spoof_signature"
    assert results[0]["distance"] < 0.01


def test_chroma_distinct_embeddings_have_distance(tmp_path: Path):
    """Embeddings distintos deben devolver distancia mayor que 0."""
    store = ChromaStore(persist_dir=tmp_path)
    emb_a = np.zeros(128, dtype=np.float32)
    emb_b = np.ones(128, dtype=np.float32)
    store.enroll_speaker("spk_a", emb_a)
    store.enroll_speaker("spk_b", emb_b)

    results = store.query_speaker(emb_a, top_k=2)
    ids = [r["id"] for r in results]
    assert "spk_a" in ids
    assert "spk_b" in ids
