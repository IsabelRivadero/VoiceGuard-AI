"""Pruebas unitarias para scripts/run_voice_similarity_eval.py."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from scripts.run_voice_similarity_eval import run_eval


def _make_wav_file(path: Path, duration_sec: float = 0.5, sample_rate: int = 16000) -> None:
    """Crea un archivo WAV de tono senoidal en la ruta dada."""
    import io
    import wave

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


def _write_manifest(path: Path, rows: list[dict]) -> None:
    """Escribe un archivo CSV de manifest."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["relative_path", "label", "style", "notes"]
        )
        writer.writeheader()
        writer.writerows(rows)


def test_run_eval_simulate_mode(tmp_path: Path):
    """El modo simulate debe ejecutarse sin archivos de audio reales."""
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [
            {"relative_path": "real/spk1.wav", "label": "genuine", "style": "neutral", "notes": ""},
            {"relative_path": "real/spk2.wav", "label": "genuine", "style": "neutral", "notes": ""},
            {"relative_path": "synthetic/spk1_clone.wav", "label": "impostor", "style": "cloned", "notes": ""},
            {"relative_path": "synthetic/spk2_ai.wav", "label": "impostor", "style": "ai_generated", "notes": ""},
        ],
    )

    output_json = tmp_path / "report.json"
    output_csv = tmp_path / "scores.csv"

    result = run_eval(
        manifest_path=manifest,
        base_dir=tmp_path / "data",
        simulate=True,
        output_json=output_json,
        output_csv=output_csv,
    )

    assert result is not None
    assert result["simulate"] is True
    assert result["eer_report"]["n_genuine"] == 2
    assert result["eer_report"]["n_impostor"] == 2
    assert result["eer_report"]["eer"] is not None
    assert 0.0 <= result["eer_report"]["eer"] <= 1.0
    assert output_json.exists()
    assert output_csv.exists()


def test_run_eval_with_real_wavs(tmp_path: Path):
    """El modo con WAVs reales debe normalizar y calcular EER sin errores."""
    data_dir = tmp_path / "data"
    real_dir = data_dir / "real"
    synth_dir = data_dir / "synthetic"
    real_dir.mkdir(parents=True)
    synth_dir.mkdir(parents=True)

    # Crear WAVs reales
    _make_wav_file(real_dir / "spk1_real.wav")
    _make_wav_file(real_dir / "spk2_real.wav")
    _make_wav_file(synth_dir / "spk1_clone.wav")

    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [
            {"relative_path": "real/spk1_real.wav", "label": "genuine", "style": "neutral", "notes": ""},
            {"relative_path": "real/spk2_real.wav", "label": "genuine", "style": "neutral", "notes": ""},
            {"relative_path": "synthetic/spk1_clone.wav", "label": "impostor", "style": "cloned", "notes": ""},
        ],
    )

    result = run_eval(
        manifest_path=manifest,
        base_dir=data_dir,
        simulate=False,
    )

    assert result is not None
    assert result["simulate"] is False
    assert result["eer_report"]["n_genuine"] == 2
    assert result["eer_report"]["n_impostor"] == 1
    # Todos los archivos deben existir
    for row in result["rows"]:
        assert row["audio_exists"] is True


def test_run_eval_missing_manifest_raises(tmp_path: Path):
    """Un manifest inexistente debe fallar con error claro."""
    missing = tmp_path / "no_existe.csv"
    with pytest.raises(FileNotFoundError):
        run_eval(manifest_path=missing, base_dir=tmp_path, simulate=True)


def test_run_eval_only_genuine_returns_none_eer(tmp_path: Path):
    """Si solo hay scores genuinos, el EER debe ser None con mensaje de error."""
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [
            {"relative_path": "real/spk1.wav", "label": "genuine", "style": "neutral", "notes": ""},
            {"relative_path": "real/spk2.wav", "label": "genuine", "style": "neutral", "notes": ""},
        ],
    )

    result = run_eval(
        manifest_path=manifest,
        base_dir=tmp_path / "data",
        simulate=True,
    )

    assert result["eer_report"]["eer"] is None
    assert "error" in result["eer_report"]
    assert result["eer_report"]["n_genuine"] == 2
    assert result["eer_report"]["n_impostor"] == 0


def test_run_eval_eer_report_structure(tmp_path: Path):
    """El reporte de EER debe tener las claves esperadas."""
    manifest = tmp_path / "manifest.csv"
    _write_manifest(
        manifest,
        [
            {"relative_path": "real/spk1.wav", "label": "genuine", "style": "neutral", "notes": ""},
            {"relative_path": "synthetic/spk1_clone.wav", "label": "impostor", "style": "cloned", "notes": ""},
        ],
    )

    result = run_eval(
        manifest_path=manifest,
        base_dir=tmp_path / "data",
        simulate=True,
    )

    report = result["eer_report"]
    expected_keys = {
        "eer", "threshold", "fpr", "fnr",
        "n_genuine", "n_impostor", "higher_score_is_match",
    }
    assert expected_keys.issubset(set(report.keys()))
