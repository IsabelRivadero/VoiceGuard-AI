"""Cliente de OpenRouter para análisis semántico de riesgo / vishing.

Utiliza el SDK de OpenAI con base_url apuntando a OpenRouter. Nunca se
hardcodean las API keys: se leen de Settings (entorno / .env).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Optional

from openai import OpenAI
from openai import APIError, APIConnectionError, RateLimitError

from voiceguard.config import settings

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class VishingAssessment:
    """Resultado del análisis semántico de vishing / ingeniería social."""

    risk_score: float  # 0.0 (sin riesgo) a 1.0 (riesgo crítico)
    indicators: list[str]
    summary: str
    model_used: str


class OpenRouterVishingClient:
    """Cliente para analizar texto transcrito y detectar señales de vishing."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = OPENROUTER_BASE_URL,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or settings.openrouter_api_key
        self.base_url = base_url
        self.model = model or settings.openrouter_chat_model
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            logger.info(
                "Inicializando cliente OpenRouter: model=%s base_url=%s",
                self.model,
                self.base_url,
            )
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def _build_prompt(self, text: str) -> str:
        return (
            "Eres un analista forense de audio especializado en detección de vishing "
            "(suplantación de identidad por teléfono). Analiza la siguiente transcripción "
            "y responde ÚNICAMENTE con un objeto JSON válido con los campos: "
            "\"risk_score\" (numero entre 0.0 y 1.0), \"indicators\" (lista de strings) "
            "y \"summary\" (string breve en español).\n\n"
            "Señales de vishing: urgencia, solicitud de credenciales/datos bancarios, "
            "amenazas, suplantación de entidad oficial, presión emocional.\n\n"
            f"Transcripción: \"{text}\"\n\n"
            "Responde solo con el JSON, sin texto adicional."
        )

    def _parse_response(self, content: str) -> VishingAssessment:
        """Parsea la respuesta del modelo de forma segura."""
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning("Respuesta de OpenRouter no es JSON válido: %s", exc)
            return VishingAssessment(
                risk_score=0.5,
                indicators=["respuesta_no_parseable"],
                summary="No se pudo parsear el análisis semántico; se asume riesgo medio.",
                model_used=self.model,
            )

        risk_score = float(data.get("risk_score", 0.5))
        risk_score = max(0.0, min(1.0, risk_score))

        indicators = data.get("indicators", [])
        if not isinstance(indicators, list):
            indicators = [str(indicators)]
        indicators = [str(i) for i in indicators]

        summary = str(data.get("summary", "Análisis sin resumen."))

        return VishingAssessment(
            risk_score=round(risk_score, 4),
            indicators=indicators,
            summary=summary,
            model_used=self.model,
        )

    def assess(self, text: str) -> VishingAssessment:
        """Analiza texto transcrito y retorna una VishingAssessment.

        Si falla la red, la API o el parseo, retorna una evaluación de riesgo
        medio (0.5) sin romper el flujo del grafo.
        """
        if not text or not text.strip():
            logger.warning("Texto vacío para análisis de vishing")
            return VishingAssessment(
                risk_score=0.0,
                indicators=["texto_vacio"],
                summary="No hay texto transrito para analizar.",
                model_used=self.model,
            )

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Analiza texto para detectar vishing. Responde solo JSON."},
                    {"role": "user", "content": self._build_prompt(text)},
                ],
                temperature=0.1,
            )
            content = completion.choices[0].message.content or ""
            return self._parse_response(content)

        except RateLimitError as exc:
            logger.warning("Límite de velocidad de OpenRouter: %s", exc)
            return VishingAssessment(
                risk_score=0.5,
                indicators=["rate_limit"],
                summary="Límite de velocidad de la API; se asume riesgo medio.",
                model_used=self.model,
            )
        except APIConnectionError as exc:
            logger.warning("Error de conexión con OpenRouter: %s", exc)
            return VishingAssessment(
                risk_score=0.5,
                indicators=["error_conexion"],
                summary="No se pudo conectar con OpenRouter; se asume riesgo medio.",
                model_used=self.model,
            )
        except APIError as exc:
            logger.warning("Error de API de OpenRouter: %s", exc)
            return VishingAssessment(
                risk_score=0.5,
                indicators=["error_api"],
                summary="Error de la API de OpenRouter; se asume riesgo medio.",
                model_used=self.model,
            )
        except Exception as exc:
            logger.exception("Error inesperado en análisis de vishing: %s", exc)
            return VishingAssessment(
                risk_score=0.5,
                indicators=["error_inesperado"],
                summary="Error inesperado en el análisis semántico; se asume riesgo medio.",
                model_used=self.model,
            )
