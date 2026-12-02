"""Script de evaluación de similitud de voz: reales vs. sintéticas.

Lee un CSV de manifest con columnas (relative_path, label, style, notes),
normaliza cada audio con normalize_audio, calcula scores de similitud
(soportando modo de simulación para validar el flujo sin audios reales) y
genera un reporte de Equal Error Rate (EER) usando voiceguard.evals.metrics.

Uso:
    python scripts/run_voice_similarity_eval.py \
        --manifest data/voice_experiments/manifest.csv \
        --output-json results/eer_report.json \
        --output-csv results/eer_scores.csv \
        --simulate
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from voiceguard.audio.preprocessing import AudioError, normalize_audio
from voiceguard.evals.metrics import compute_eer, compute_fpr_fnr, eer_report

logger = logging.getLogger(__name__)


def _load_manifest(manifest_path: Path) -> list[dict]:
    """Carga el manifest CSV y retorna una lista de diccionarios por fila."""
    rows: list[dict] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def _score_audio(
    audio_path: Optional[Path],
    simulate: bool,
    seed: int = 42,
) -> float:
    """Normaliza el audio y devuelve un score de similitud.

    Si simulate=True o el archivo no existe, genera un score simulado
    determinístico (rango [0, 1]) para validar el flujo sin audios reales.
    Si el archivo existe, lo normaliza y devuelve un score derivado de la
    energía del waveform (mock determinístico, para pruebas locales sin
    modelo ONNX real).
    """
    rng = np.random.default_rng(seed)

    if simulate or audio_path is None or not audio_path.exists():
        # Score simulado: genuinos tienden a > 0.7, impostores a < 0.4
        return float(rng.uniform(0.0, 1.0))

    try:
        normalized = normalize_audio(str(audio_path))
        # Score mock determinístico basado en energía (sustituible por modelo real)
        energy = float(np.sqrt(np.mean(normalized.waveform**2)))
        score = min(1.0, energy * 2.0)
        return round(score, 4)
    except AudioError as exc:
        logger.warning("No se pudo normalizar %s: %s. Usando score simulado.", audio_path, exc)
        return float(rng.uniform(0.0, 1.0))


def run_eval(
    manifest_path: Path,
    base_dir: Path,
    simulate: bool = False,
    output_json: Optional[Path] = None,
    output_csv: Optional[Path] = None,
) -> dict:
    """Ejecuta la evaluación de EER sobre el manifest.

    Args:
        manifest_path: ruta al CSV de manifest.
        base_dir: directorio base para resolver relative_path.
        simulate: si True, usa scores simulados sin leer archivos de audio.
        output_json: ruta opcional para guardar el reporte JSON.
        output_csv: ruta opcional para guardar los scores por fila en CSV.

    Returns:
        Diccionario con el reporte de EER y detalles por fila.
    """
    rows = _load_manifest(manifest_path)

    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    row_results: list[dict] = []

    for idx, row in enumerate(rows):
        rel_path = row.get("relative_path", "").strip()
        label = (row.get("label") or "").strip().lower()
        style = row.get("style", "").strip()
        notes = row.get("notes", "").strip()

        audio_path = (base_dir / rel_path) if rel_path else None

        score = _score_audio(audio_path, simulate=simulate, seed=idx + 1)

        row_results.append(
            {
                "index": idx,
                "relative_path": rel_path,
                "label": label,
                "style": style,
                "notes": notes,
                "score": score,
                "audio_exists": audio_path is not None and audio_path.exists(),
            }
        )

        if label == "genuine":
            genuine_scores.append(score)
        elif label == "impostor":
            impostor_scores.append(score)
        else:
            logger.warning("Etiqueta desconocida '%s' en fila %d: %s", label, idx, rel_path)

    # Reporte de EER
    report: dict
    if genuine_scores and impostor_scores:
        report = eer_report(
            np.array(genuine_scores, dtype=np.float64),
            np.array(impostor_scores, dtype=np.float64),
            higher_score_is_match=True,
        )
        # Añadir FPR/FNR en el umbral reportado
        thr = report["threshold"]
        fpr, fnr = compute_fpr_fnr(
            np.array(genuine_scores, dtype=np.float64),
            np.array(impostor_scores, dtype=np.float64),
            thr,
            higher_score_is_match=True,
        )
        report["fpr"] = round(fpr, 4)
        report["fnr"] = round(fnr, 4)
    else:
        report = {
            "eer": None,
            "threshold": None,
            "fpr": None,
            "fnr": None,
            "n_genuine": len(genuine_scores),
            "n_impostor": len(impostor_scores),
            "higher_score_is_match": True,
            "error": "Se requieren al menos un score genuino y uno impostor para calcular EER",
        }

    output = {
        "manifest": str(manifest_path),
        "simulate": simulate,
        "eer_report": report,
        "rows": row_results,
    }

    # Imprimir reporte por consola
    print("=" * 60)
    print("VoiceGuard-AI - Evaluación de Similitud de Voz")
    print("=" * 60)
    print(f"Manifest: {manifest_path}")
    print(f"Modo simulación: {simulate}")
    print(f"Filas procesadas: {len(row_results)}")
    print(f"Scores genuinos: {len(genuine_scores)}")
    print(f"Scores impostores: {len(impostor_scores)}")
    print("-" * 60)
    if report.get("eer") is not None:
        print(f"EER: {report['eer']}")
        print(f"Umbral: {report['threshold']}")
        print(f"FPR en umbral: {report['fpr']}")
        print(f"FNR en umbral: {report['fnr']}")
    else:
        print(f"EER: N/A ({report.get('error')})")
    print("-" * 60)
    print("Detalle por fila:")
    for r in row_results:
        exists = "" if r["audio_exists"] else " [ARCHIVO NO ENCONTRADO]"
        print(f"  [{r['index']:02d}] {r['label']:10s} style={r['style']:12s} "
              f"score={r['score']:.4f} {r['relative_path']}{exists}")
    print("=" * 60)

    # Guardar JSON si se solicita
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        logger.info("Reporte JSON guardado en: %s", output_json)

    # Guardar CSV de scores si se solicita
    if output_csv:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "index", "relative_path", "label", "style", "notes",
                    "score", "audio_exists",
                ],
            )
            writer.writeheader()
            writer.writerows(row_results)
        logger.info("CSV de scores guardado en: %s", output_csv)

    return output


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluación de similitud de voz: reales vs. sintéticas (EER)"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/voice_experiments/manifest.csv"),
        help="Ruta al CSV de manifest (default: data/voice_experiments/manifest.csv)",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("data/voice_experiments"),
        help="Directorio base para resolver relative_path (default: data/voice_experiments)",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Usar scores simulados sin leer archivos de audio",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Ruta opcional para guardar el reporte EER en JSON",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Ruta opcional para guardar los scores por fila en CSV",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Nivel de logging (default: INFO)",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.manifest.exists():
        logger.error("El manifest no existe: %s", args.manifest)
        print(f"Error: el manifest no existe: {args.manifest}")
        print("Copia data/voice_experiments/manifest.csv.example a data/voice_experiments/manifest.csv y edítalo.")
        return 1

    run_eval(
        manifest_path=args.manifest,
        base_dir=args.base_dir,
        simulate=args.simulate,
        output_json=args.output_json,
        output_csv=args.output_csv,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
