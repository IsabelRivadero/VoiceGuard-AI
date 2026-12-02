"""Pruebas unitarias del generador de variaciones y endpoints relacionados."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceguard.api.main import app
from voiceguard.audio.preprocessing import AudioError, NormalizedAudio
from voiceguard.audio.variations import (
    RECORDINGS_DIR,
    VARIATIONS_DIR,
    generate_variations,
    save_recording,
    _decode_audio_bytes,
)

client = TestClient(app)


def _make_wav_file(path: Path, duration_sec: float = 0.5, sample_rate: int = 16000) -> None:
    """Crea un archivo WAV de tono senoidal en la ruta dada."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    data = np.sin(2 * np.pi * 440 * t)
    data = (data * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())
    path.write_bytes(buf.getvalue())


def _make_normalized_audio(duration_sec: float = 0.5, sample_rate: int = 16000) -> NormalizedAudio:
    """Crea un NormalizedAudio con un tono senoidal simple."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    waveform = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return NormalizedAudio(waveform=waveform, sample_rate=sample_rate, duration_sec=duration_sec)


# -------------------- generate_variations --------------------


def test_generate_variations_from_normalized_audio(tmp_path: Path):
    """Generar variaciones desde NormalizedAudio devuelve metadatos válidos."""
    audio = _make_normalized_audio()
    results = generate_variations(audio, output_dir=tmp_path / "variations", kinds=["speed", "pitch"])

    assert len(results) == 2
    kinds = {r.kind for r in results}
    assert kinds == {"speed", "pitch"}

    for r in results:
        assert r.variation_id
        assert r.file_path
        assert r.description
        assert r.sample_rate == 16000
        assert r.duration_sec > 0
        assert Path(r.file_path).exists()
        assert Path(r.file_path).suffix == ".wav"


def test_generate_variations_all_kinds(tmp_path: Path):
    """Generar todos los tipos de variación funciona sin errores."""
    audio = _make_normalized_audio()
    results = generate_variations(audio, output_dir=tmp_path / "variations")

    kinds = {r.kind for r in results}
    assert kinds == {"speed", "pitch", "telephone", "noise"}
    assert len(results) == 4

    for r in results:
        assert Path(r.file_path).exists()
        # El archivo WAV debe poder leerse de vuelta
        import soundfile as sf
        info = sf.info(r.file_path)
        assert info.samplerate == 16000
        assert info.frames > 0


def test_generate_variations_from_file_path(tmp_path: Path):
    """Generar variaciones desde una ruta de archivo WAV funciona."""
    wav_path = tmp_path / "base.wav"
    _make_wav_file(wav_path)

    results = generate_variations(wav_path, output_dir=tmp_path / "variations", kinds=["noise"])

    assert len(results) == 1
    assert results[0].kind == "noise"
    assert Path(results[0].file_path).exists()


def test_generate_variations_empty_audio_raises():
    """Audio vacío lanza AudioError."""
    empty_audio = NormalizedAudio(
        waveform=np.array([], dtype=np.float32),
        sample_rate=16000,
        duration_sec=0.0,
    )
    with pytest.raises(AudioError, match="vacío"):
        generate_variations(empty_audio, output_dir=Path("/tmp/vg_test_empty"))


def test_generate_variations_unknown_kind_ignored(tmp_path: Path):
    """Tipos de variación desconocidos se ignoran sin fallar."""
    audio = _make_normalized_audio()
    results = generate_variations(audio, output_dir=tmp_path / "variations", kinds=["speed", "tipo_inexistente"])

    assert len(results) == 1
    assert results[0].kind == "speed"


# -------------------- save_recording --------------------


def test_save_recording_from_bytes(tmp_path: Path):
    """Guardar bytes de audio como grabación devuelve metadatos."""
    wav_path = tmp_path / "source.wav"
    _make_wav_file(wav_path)
    wav_bytes = wav_path.read_bytes()

    info = save_recording(wav_bytes, output_dir=tmp_path / "recordings", filename="mi_grabacion.wav")

    assert info["filename"] == "mi_grabacion.wav"
    assert info["normalized"] is True
    assert info["sample_rate"] == 16000
    assert info["duration_sec"] > 0
    assert Path(info["relative_path"]).exists()
    assert Path(info["absolute_path"]).exists()


def test_save_recording_empty_bytes_raises():
    """Bytes vacíos lanzan AudioError."""
    with pytest.raises(AudioError, match="No hay bytes"):
        save_recording(b"", output_dir=Path("/tmp/vg_test_empty_rec"))


# -------------------- Endpoints FastAPI --------------------


def test_save_recording_endpoint_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """POST /v1/recordings/save con WAV válido retorna 200 y metadatos."""
    # Mockeamos save_recording para no escribir en disco real durante el test
    mock_info = {
        "relative_path": "data/voice_experiments/recordings/rec_abc123.wav",
        "absolute_path": "/tmp/data/voice_experiments/recordings/rec_abc123.wav",
        "filename": "rec_abc123.wav",
        "sample_rate": 16000,
        "duration_sec": 0.5,
        "normalized": True,
    }
    monkeypatch.setattr("voiceguard.api.main.save_recording", lambda *a, **k: mock_info)

    wav_bytes = b"RIFF....WAVE....fake"  # no es un WAV real pero save_recording está mockeado
    resp = client.post(
        "/v1/recordings/save",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["filename"] == "rec_abc123.wav"
    assert body["sample_rate"] == 16000


def test_save_recording_endpoint_empty_file_returns_400():
    """Archivo vacío retorna 400."""
    resp = client.post(
        "/v1/recordings/save",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400


def test_generate_variations_endpoint_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """POST /v1/variations/generate con WAV válido retorna lista de variaciones."""
    # Mockeamos _decode_audio_bytes y generate_variations
    monkeypatch.setattr(
        "voiceguard.api.main._decode_audio_bytes",
        lambda *a, **k: (np.zeros(16000, dtype=np.float32), 16000),
    )

    fake_results = [
        MagicMock(
            variation_id="speed_x7g2h9",
            kind="speed",
            file_path="data/voice_experiments/variations/speed_x7g2h9.wav",
            description="Velocidad 1.10x",
            sample_rate=16000,
            duration_sec=0.9,
        ),
        MagicMock(
            variation_id="noise_k3m8p2",
            kind="noise",
            file_path="data/voice_experiments/variations/noise_k3m8p2.wav",
            description="Ruido gaussiano suave (SNR 25 dB)",
            sample_rate=16000,
            duration_sec=1.0,
        ),
    ]
    monkeypatch.setattr("voiceguard.api.main.generate_variations", lambda *a, **k: fake_results)

    wav_bytes = b"RIFF....WAVE....fake"
    resp = client.post(
        "/v1/variations/generate",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
        data={"kinds": "speed,noise"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["count"] == 2
    assert len(body["variations"]) == 2
    assert body["variations"][0]["kind"] == "speed"
    assert body["variations"][1]["kind"] == "noise"


def test_generate_variations_endpoint_invalid_kind_returns_400():
    """Tipo de variación inválido retorna 400."""
    wav_bytes = b"RIFF....WAVE....fake"
    resp = client.post(
        "/v1/variations/generate",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
        data={"kinds": "tipo_invalido"},
    )
    assert resp.status_code == 400


def test_generate_variations_endpoint_empty_file_returns_400():
    """Archivo vacío retorna 400."""
    resp = client.post(
        "/v1/variations/generate",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert resp.status_code == 400


# -------------------- _decode_audio_bytes (soporte formatos de navegador) --------------------


def test_decode_audio_bytes_wav_valid():
    """_decode_audio_bytes con WAV válido devuelve waveform y sample_rate sin ffmpeg."""
    wav_path = Path("/tmp/vg_decode_test.wav")
    _make_wav_file(wav_path)
    wav_bytes = wav_path.read_bytes()

    waveform, sample_rate = _decode_audio_bytes(wav_bytes, "test.wav")

    assert isinstance(waveform, np.ndarray)
    assert waveform.dtype == np.float32
    assert waveform.ndim == 1
    assert sample_rate == 16000
    assert len(waveform) > 0

    wav_path.unlink(missing_ok=True)


def test_decode_audio_bytes_invalid_without_ffmpeg_raises_clear_error():
    """_decode_audio_bytes con bytes inválidos y sin ffmpeg lanza AudioError con mensaje claro."""
    from voiceguard.audio.variations import _check_ffmpeg_available

    # Simular bytes que no son audio válido
    invalid_bytes = b"esto no es audio en absoluto"

    if _check_ffmpeg_available():
        # Si ffmpeg está disponible, el error puede ser diferente
        with pytest.raises(AudioError):
            _decode_audio_bytes(invalid_bytes, "test.webm")
    else:
        # Sin ffmpeg, debe lanzar AudioError con mensaje informativo
        with pytest.raises(AudioError) as exc_info:
            _decode_audio_bytes(invalid_bytes, "test.webm")
        error_msg = str(exc_info.value)
        assert "ffmpeg" in error_msg.lower() or "Format not recognised" in error_msg


def test_decode_audio_bytes_webm_with_ffmpeg_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """_decode_audio_bytes con extensión .webm y ffmpeg mockeado funciona."""
    from voiceguard.audio import variations as variations_mod

    # Crear un WAV válido que ffmpeg "producirá"
    fake_wav_path = tmp_path / "fake_converted.wav"
    _make_wav_file(fake_wav_path)

    # Mockeamos _check_ffmpeg_available para devolver True
    monkeypatch.setattr(variations_mod, "_check_ffmpeg_available", lambda: True)

    # Mockeamos subprocess.run para que no haga nada real (ffmpeg no se ejecuta)
    fake_subprocess = MagicMock()
    fake_subprocess.returncode = 0
    fake_subprocess.stderr = b""
    monkeypatch.setattr(variations_mod.subprocess, "run", lambda *a, **k: fake_subprocess)

    # Mockeamos sf.read para devolver el WAV falso
    import soundfile as sf

    fake_sf_read = MagicMock(return_value=(np.zeros(1600, dtype=np.float32), 16000))
    monkeypatch.setattr(variations_mod.sf, "read", fake_sf_read)

    # Bytes falsos de webm
    webm_bytes = b"fake webm bytes"

    waveform, sample_rate = _decode_audio_bytes(webm_bytes, "test.webm")

    assert isinstance(waveform, np.ndarray)
    assert sample_rate == 16000


def test_check_ffmpeg_available_returns_bool():
    """_check_ffmpeg_available devuelve un booleano."""
    from voiceguard.audio.variations import _check_ffmpeg_available

    result = _check_ffmpeg_available()
    assert isinstance(result, bool)


# -------------------- Endpoints con decode real --------------------


def test_save_recording_endpoint_webm_without_ffmpeg_returns_400(monkeypatch: pytest.MonkeyPatch):
    """POST /v1/recordings/save con .webm y sin ffmpeg retorna 400 con mensaje claro."""
    from voiceguard.audio import variations as variations_mod

    # Asegurar que ffmpeg no esté disponible para este test
    monkeypatch.setattr(variations_mod, "_check_ffmpeg_available", lambda: False)

    # Bytes de webm falsos que soundfile no puede decodificar
    webm_bytes = b"\x1aE\xdf\xa3" + b"\x00" * 100  # cabecera EBML/webm simplificada

    resp = client.post(
        "/v1/recordings/save",
        files={"file": ("grabacion.webm", webm_bytes, "audio/webm")},
    )
    assert resp.status_code == 400, resp.text
    body = resp.json()
    assert "ffmpeg" in body["detail"].lower() or "decodificar" in body["detail"].lower()


# -------------------- Guardado de .webm con ffmpeg mockeado --------------------


def test_save_recording_webm_saved_as_wav(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Guardar un .webm con ffmpeg mockeado debe producir un archivo .wav (no .webm)."""
    from voiceguard.audio import variations as variations_mod

    # Crear un WAV válido que ffmpeg "producirá"
    fake_wav_path = tmp_path / "fake_converted.wav"
    _make_wav_file(fake_wav_path, duration_sec=0.5)

    # Mockeamos _check_ffmpeg_available para devolver True
    monkeypatch.setattr(variations_mod, "_check_ffmpeg_available", lambda: True)

    # Mockeamos subprocess.run para simular que ffmpeg convirtió el archivo
    fake_subprocess = MagicMock()
    fake_subprocess.returncode = 0
    fake_subprocess.stderr = b""
    monkeypatch.setattr(variations_mod.subprocess, "run", lambda *a, **k: fake_subprocess)

    # Mockeamos sf.read para devulario el WAV convertido
    fake_sf_read = MagicMock(return_value=(np.zeros(8000, dtype=np.float32), 16000))
    monkeypatch.setattr(variations_mod.sf, "read", fake_sf_read)

    # Bytes falsos de webm
    webm_bytes = b"\x1aE\xdf\xa3" + b"\x00" * 200

    info = save_recording(
        webm_bytes,
        output_dir=tmp_path / "recordings",
        filename="grabacion.webm",
    )

    # Verificar que el archivo guardado termina en .wav, no .webm
    assert info["filename"].endswith(".wav"), f"filename debería terminar en .wav: {info['filename']}"
    assert not info["filename"].endswith(".webm"), "filename no debería terminar en .webm"
    assert info["sample_rate"] == 16000
    assert Path(info["relative_path"]).exists()
    assert Path(info["relative_path"]).suffix == ".wav"


def test_save_recording_endpoint_webm_with_ffmpeg_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """POST /v1/recordings/save con .webm y ffmpeg mockeado retorna 200 con .wav."""
    from voiceguard.audio import variations as variations_mod
    from voiceguard.api import main as main_mod

    # Mockeamos _check_ffmpeg_available para devolver True
    monkeypatch.setattr(variations_mod, "_check_ffmpeg_available", lambda: True)

    # Mockeamos subprocess.run para simular conversión ffmpeg
    fake_subprocess = MagicMock()
    fake_subprocess.returncode = 0
    fake_subprocess.stderr = b""
    monkeypatch.setattr(variations_mod.subprocess, "run", lambda *a, **k: fake_subprocess)

    # Mockeamos sf.read para devolver WAV convertido
    fake_sf_read = MagicMock(return_value=(np.zeros(8000, dtype=np.float32), 16000))
    monkeypatch.setattr(variations_mod.sf, "read", fake_sf_read)

    # Mockeamos save_recording para usar el directorio tmp_path
    def fake_save_recording(audio_bytes, output_dir=None, filename=None):
        from voiceguard.audio.variations import save_recording as real_save
        return real_save(audio_bytes, output_dir=tmp_path / "recordings", filename=filename)

    monkeypatch.setattr(main_mod, "save_recording", fake_save_recording)

    webm_bytes = b"\x1aE\xdf\xa3" + b"\x00" * 200

    resp = client.post(
        "/v1/recordings/save",
        files={"file": ("grabacion.webm", webm_bytes, "audio/webm")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["filename"].endswith(".wav")
    assert body["sample_rate"] == 16000


# -------------------- Flujo completo: grabar .webm -> guardar -> analizar --------------------


def test_webm_recording_can_be_analyzed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Un archivo .webm guardado puede ser analizado por /v1/forensics/analyze."""
    from voiceguard.audio import variations as variations_mod
    from voiceguard.api import main as main_mod
    from voiceguard.api.schemas import (
        AcousticMetrics,
        ForensicVerdict,
        Transcription,
    )
    from voiceguard.audio.preprocessing import NormalizedAudio

    # Mockeamos ffmpeg disponible
    monkeypatch.setattr(variations_mod, "_check_ffmpeg_available", lambda: True)

    # Mockeamos subprocess.run para simular ffmpeg
    fake_subprocess = MagicMock()
    fake_subprocess.returncode = 0
    fake_subprocess.stderr = b""
    monkeypatch.setattr(variations_mod.subprocess, "run", lambda *a, **k: fake_subprocess)

    # Mockeamos sf.read para devolver WAV convertido
    fake_sf_read = MagicMock(return_value=(np.zeros(8000, dtype=np.float32), 16000))
    monkeypatch.setattr(variations_mod.sf, "read", fake_sf_read)

    # Mockeamos WhisperTranscriber y ForensicWorkflow para el análisis
    fake_transcription = Transcription(
        text="Hola mundo", language="es", duration_seconds=0.5, model_size="base"
    )
    mock_transcriber = MagicMock()
    mock_transcriber.transcribe.return_value = fake_transcription
    monkeypatch.setattr(
        main_mod, "WhisperTranscriber", lambda *a, **k: mock_transcriber
    )

    expected_verdict = ForensicVerdict(
        audio_id="grabacion.wav",
        risk_level="bajo",
        is_vishing=False,
        confidence_score=0.8,
        acoustic_metrics=AcousticMetrics(
            spoof_probability=0.1,
            is_spoofed=False,
            speaker_similarity=0.9,
            acoustic_model_used="mock",
        ),
        transcription=fake_transcription,
        openrouter_model="mock",
    )
    mock_workflow_instance = MagicMock()
    mock_workflow_instance.run.return_value = expected_verdict
    monkeypatch.setattr(
        main_mod, "ForensicWorkflow", lambda *a, **k: mock_workflow_instance
    )
    monkeypatch.setattr(
        main_mod, "OpenRouterVishingClient", lambda *a, **k: MagicMock()
    )

    # 1. Guardar el .webm
    webm_bytes = b"\x1aE\xdf\xa3" + b"\x00" * 200
    resp_save = client.post(
        "/v1/recordings/save",
        files={"file": ("grabacion.webm", webm_bytes, "audio/webm")},
    )
    assert resp_save.status_code == 200, resp_save.text
    save_info = resp_save.json()
    assert save_info["filename"].endswith(".wav")

    # 2. Analizar el archivo guardado (leer el .wav guardado y enviarlo a analyze)
    saved_path = Path(save_info["relative_path"])
    assert saved_path.exists()
    assert saved_path.suffix == ".wav"

    wav_bytes = saved_path.read_bytes()
    resp_analyze = client.post(
        "/v1/forensics/analyze",
        files={"file": ("grabacion.wav", wav_bytes, "audio/wav")},
    )
    assert resp_analyze.status_code == 200, resp_analyze.text
    verdict = resp_analyze.json()
    assert verdict["audio_id"] == "grabacion.wav"
    assert verdict["risk_level"] == "bajo"
    assert verdict["is_vishing"] is False


# -------------------- Flujo completo: guardar -> analizar -> variaciones --------------------


def test_full_flow_record_then_analyze_then_variations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Flujo completo: guardar .webm -> analizar -> generar variaciones."""
    from voiceguard.audio import variations as variations_mod
    from voiceguard.api import main as main_mod
    from voiceguard.api.schemas import (
        AcousticMetrics,
        ForensicVerdict,
        Transcription,
    )

    # Mockeamos ffmpeg disponible
    monkeypatch.setattr(variations_mod, "_check_ffmpeg_available", lambda: True)

    # Mockeamos subprocess.run para simular ffmpeg
    fake_subprocess = MagicMock()
    fake_subprocess.returncode = 0
    fake_subprocess.stderr = b""
    monkeypatch.setattr(variations_mod.subprocess, "run", lambda *a, **k: fake_subprocess)

    # Mockeamos sf.read para devolver WAV convertido
    fake_sf_read = MagicMock(return_value=(np.zeros(8000, dtype=np.float32), 16000))
    monkeypatch.setattr(variations_mod.sf, "read", fake_sf_read)

    # Mockeamos WhisperTranscriber y ForensicWorkflow para el análisis
    fake_transcription = Transcription(
        text="Hola mundo", language="es", duration_seconds=0.5, model_size="base"
    )
    mock_transcriber = MagicMock()
    mock_transcriber.transcribe.return_value = fake_transcription
    monkeypatch.setattr(
        main_mod, "WhisperTranscriber", lambda *a, **k: mock_transcriber
    )

    expected_verdict = ForensicVerdict(
        audio_id="grabacion.wav",
        risk_level="bajo",
        is_vishing=False,
        confidence_score=0.8,
        acoustic_metrics=AcousticMetrics(
            spoof_probability=0.1,
            is_spoofed=False,
            speaker_similarity=0.9,
            acoustic_model_used="mock",
        ),
        transcription=fake_transcription,
        openrouter_model="mock",
    )
    mock_workflow_instance = MagicMock()
    mock_workflow_instance.run.return_value = expected_verdict
    monkeypatch.setattr(
        main_mod, "ForensicWorkflow", lambda *a, **k: mock_workflow_instance
    )
    monkeypatch.setattr(
        main_mod, "OpenRouterVishingClient", lambda *a, **k: MagicMock()
    )

    # Mockeamos generate_variations para no depender de ffmpeg real
    from voiceguard.audio.variations import VariationResult

    fake_variations = [
        VariationResult(
            variation_id="speed_abc123",
            kind="speed",
            file_path="data/voice_experiments/variations/speed_abc123.wav",
            description="Velocidad 1.10x",
            sample_rate=16000,
            duration_sec=0.9,
        ),
        VariationResult(
            variation_id="noise_def456",
            kind="noise",
            file_path="data/voice_experiments/variations/noise_def456.wav",
            description="Ruido gaussiano suave (SNR 25 dB)",
            sample_rate=16000,
            duration_sec=1.0,
        ),
    ]
    monkeypatch.setattr(
        main_mod, "generate_variations", lambda *a, **k: fake_variations
    )

    # 1. Guardar el .webm
    webm_bytes = b"\x1aE\xdf\xa3" + b"\x00" * 200
    resp_save = client.post(
        "/v1/recordings/save",
        files={"file": ("grabacion.webm", webm_bytes, "audio/webm")},
    )
    assert resp_save.status_code == 200, resp_save.text
    save_info = resp_save.json()
    assert save_info["filename"].endswith(".wav")

    # 2. Analizar el archivo guardado
    saved_path = Path(save_info["relative_path"])
    assert saved_path.exists()
    assert saved_path.suffix == ".wav"

    wav_bytes = saved_path.read_bytes()
    resp_analyze = client.post(
        "/v1/forensics/analyze",
        files={"file": ("grabacion.wav", wav_bytes, "audio/wav")},
    )
    assert resp_analyze.status_code == 200, resp_analyze.text
    verdict = resp_analyze.json()
    assert verdict["audio_id"] == "grabacion.wav"
    assert verdict["risk_level"] == "bajo"
    assert verdict["is_vishing"] is False

    # 3. Generar variaciones del mismo audio WAV
    resp_var = client.post(
        "/v1/variations/generate",
        files={"file": ("grabacion.wav", wav_bytes, "audio/wav")},
        data={"kinds": "speed,noise"},
    )
    assert resp_var.status_code == 200, resp_var.text
    var_body = resp_var.json()
    assert var_body["count"] == 2
    assert len(var_body["variations"]) == 2
    kinds = {v["kind"] for v in var_body["variations"]}
    assert kinds == {"speed", "noise"}
