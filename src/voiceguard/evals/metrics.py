"""Métricas de evaluación para sistemas antifraude de audio.

Implementa el cálculo del Equal Error Rate (EER) a partir de scores de
locutor genuino vs. impostor/spoof, más helpers de FPR/FNR por umbral.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


def compute_fpr_fnr(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    threshold: float,
    higher_score_is_match: bool = True,
) -> Tuple[float, float]:
    """Calcula FPR y FNR en un umbral dado.

    Args:
        genuine_scores: scores de intentos genuinos (mismo locutor / no spoof).
        impostor_scores: scores de intentos impostores (otro locutor / spoof).
        threshold: umbral de decisión.
        higher_score_is_match: si True, score >= threshold es "match/positivo";
            si False, score <= threshold es match (p. ej. distancia coseno).

    Returns:
        (fpr, fnr) donde:
            FPR = impostores clasificados como positivo / total impostores
            FNR = genuinos clasificados como negativo / total genuinos
    """
    genuine = np.asarray(genuine_scores, dtype=np.float64).ravel()
    impostor = np.asarray(impostor_scores, dtype=np.float64).ravel()

    if higher_score_is_match:
        fpr = float(np.mean(impostor >= threshold)) if impostor.size else 0.0
        fnr = float(np.mean(genuine < threshold)) if genuine.size else 0.0
    else:
        fpr = float(np.mean(impostor <= threshold)) if impostor.size else 0.0
        fnr = float(np.mean(genuine > threshold)) if genuine.size else 0.0

    return fpr, fnr


def compute_eer(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    higher_score_is_match: bool = True,
) -> Tuple[float, float]:
    """Calcula el Equal Error Rate (EER) y el umbral asociado.

    El EER es la tasa de error donde FPR = FNR. Se barre sobre todos los
    valores únicos de scores como candidatos de umbral y se selecciona el
    punto donde |FPR - FNR| es mínimo.

    Args:
        genuine_scores: arreglo 1D de scores genuinos.
        impostor_scores: arreglo 1D de scores impostores/spoof.
        higher_score_is_match: dirección de decisión (ver compute_fpr_fnr).

    Returns:
        (eer, threshold) con EER en [0, 1] y el umbral asociado.

    Raises:
        ValueError: si cualquiera de los arreglos está vacío.
    """
    genuine = np.asarray(genuine_scores, dtype=np.float64).ravel()
    impostor = np.asarray(impostor_scores, dtype=np.float64).ravel()

    if genuine.size == 0:
        raise ValueError("genuine_scores no puede estar vacío")
    if impostor.size == 0:
        raise ValueError("impostor_scores no puede estar vacío")

    # Candidatos de umbral: todos los valores únicos de ambos arreglos
    thresholds = np.unique(np.concatenate([genuine, impostor]))

    best_eer = 1.0
    best_threshold = float(thresholds[0])
    best_diff = float("inf")

    for thr in thresholds:
        fpr, fnr = compute_fpr_fnr(
            genuine, impostor, float(thr), higher_score_is_match
        )
        diff = abs(fpr - fnr)
        eer_candidate = (fpr + fnr) / 2.0
        if diff < best_diff:
            best_diff = diff
            best_eer = eer_candidate
            best_threshold = float(thr)

    logger.debug(
        "EER calculado: eer=%.4f threshold=%.4f (n_genuine=%d n_impostor=%d)",
        best_eer,
        best_threshold,
        genuine.size,
        impostor.size,
    )
    return round(best_eer, 4), round(best_threshold, 4)


def eer_report(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    higher_score_is_match: bool = True,
) -> dict:
    """Devuelve un reporte dict con EER, umbral y conteos de evaluación."""
    eer, threshold = compute_eer(
        genuine_scores, impostor_scores, higher_score_is_match
    )
    fpr, fnr = compute_fpr_fnr(
        genuine_scores, impostor_scores, threshold, higher_score_is_match
    )
    return {
        "eer": eer,
        "threshold": threshold,
        "fpr_at_threshold": round(fpr, 4),
        "fnr_at_threshold": round(fnr, 4),
        "n_genuine": int(np.asarray(genuine_scores).size),
        "n_impostor": int(np.asarray(impostor_scores).size),
        "higher_score_is_match": higher_score_is_match,
    }
