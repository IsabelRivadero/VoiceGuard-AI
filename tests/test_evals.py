"""Pruebas unitarias de métricas de evaluación (EER)."""

import pytest
import numpy as np

from voiceguard.evals.metrics import compute_eer, compute_fpr_fnr, eer_report


# -------------------- compute_eer --------------------


def test_eer_separated_scores():
    """Scores bien separados (genuinos altos, impostores bajos) → EER ≈ 0."""
    genuine = np.array([0.9, 0.95, 0.85, 0.92], dtype=np.float64)
    impostor = np.array([0.1, 0.05, 0.2, 0.15], dtype=np.float64)
    eer, threshold = compute_eer(genuine, impostor, higher_score_is_match=True)
    assert eer == 0.0
    assert 0.2 <= threshold <= 0.85


def test_eer_identical_scores():
    """Scores idénticos en ambos grupos → EER ≈ 0.5."""
    genuine = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    impostor = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    eer, _ = compute_eer(genuine, impostor, higher_score_is_match=True)
    assert abs(eer - 0.5) < 1e-6


def test_eer_overlapping_scores():
    """Scores superpuestos → EER intermedio determinístico."""
    genuine = np.array([0.6, 0.7, 0.8], dtype=np.float64)
    impostor = np.array([0.4, 0.5, 0.6], dtype=np.float64)
    eer, threshold = compute_eer(genuine, impostor, higher_score_is_match=True)
    # En threshold=0.6: FPR = 1/3 (impostor 0.6>=0.6), FNR = 1/3 (genuine <0.6: ninguno... espera)
    # genuine < 0.6: ninguno, FNR=0. impostor >= 0.6: uno (0.6), FPR=1/3.
    # En threshold justo arriba de 0.6: FPR=0, FNR=1/3 (genuine 0.6 < thr).
    # El cruce está entre. EER debería ser ~0.167 o similar.
    assert 0.0 < eer < 0.5
    assert 0.4 <= threshold <= 0.8


def test_eer_lower_score_is_match():
    """Cuando score bajo indica match (distancia), la lógica se invierte."""
    genuine = np.array([0.1, 0.2, 0.15], dtype=np.float64)  # bajas = genuinas
    impostor = np.array([0.8, 0.9, 0.85], dtype=np.float64)  # altas = impostoras
    eer, threshold = compute_eer(genuine, impostor, higher_score_is_match=False)
    assert eer == 0.0
    assert 0.2 <= threshold <= 0.8


def test_eer_single_element_each():
    """Un elemento por grupo funciona."""
    genuine = np.array([0.7], dtype=np.float64)
    impostor = np.array([0.3], dtype=np.float64)
    eer, threshold = compute_eer(genuine, impostor, higher_score_is_match=True)
    assert eer == 0.0
    assert 0.3 <= threshold <= 0.7


# -------------------- compute_fpr_fnr --------------------


def test_fpr_fnr_at_threshold():
    """FPR y FNR en un umbral concreto son correctos."""
    genuine = np.array([0.9, 0.4, 0.5], dtype=np.float64)
    impostor = np.array([0.2, 0.6, 0.7], dtype=np.float64)
    fpr, fnr = compute_fpr_fnr(genuine, impostor, 0.5, higher_score_is_match=True)
    # impostor >= 0.5: [0.6, 0.7] = 2/3
    assert abs(fpr - 2 / 3) < 1e-6
    # genuine < 0.5: [0.4] = 1/3
    assert abs(fnr - 1 / 3) < 1e-6


# -------------------- eer_report --------------------


def test_eer_report_structure():
    """eer_report devuelve las claves esperadas con tipos correctos."""
    genuine = np.array([0.9, 0.8], dtype=np.float64)
    impostor = np.array([0.2, 0.1], dtype=np.float64)
    report = eer_report(genuine, impostor)
    assert set(report.keys()) == {
        "eer",
        "threshold",
        "fpr_at_threshold",
        "fnr_at_threshold",
        "n_genuine",
        "n_impostor",
        "higher_score_is_match",
    }
    assert report["n_genuine"] == 2
    assert report["n_impostor"] == 2
    assert report["higher_score_is_match"] is True
    assert 0.0 <= report["eer"] <= 1.0


# -------------------- Casos borde --------------------


def test_eer_empty_genuine_raises():
    """genuine_scores vacío lanza ValueError."""
    with pytest.raises(ValueError, match="genuine_scores"):
        compute_eer(np.array([], dtype=np.float64), np.array([0.1, 0.2]))


def test_eer_empty_impostor_raises():
    """impostor_scores vacío lanza ValueError."""
    with pytest.raises(ValueError, match="impostor_scores"):
        compute_eer(np.array([0.8, 0.9]), np.array([], dtype=np.float64))
