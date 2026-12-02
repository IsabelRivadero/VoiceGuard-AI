"""Configuración tipada de VoiceGuard-AI con pydantic-settings.

Lee los valores de las variables de entorno y del archivo `.env`. Nunca se
hardcodean API keys: OPENROUTER_API_KEY debe venir siempre del entorno.
"""

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Configuración centralizada de la aplicación."""

    # --- OpenRouter (análisis semántico de riesgo / vishing) ---
    openrouter_api_key: str = Field(
        ...,
        description="API Key de OpenRouter (obligatoria, sin valor por defecto)",
    )
    openrouter_chat_model: str = Field(
        default="openrouter/free/llama-3.2-3b-instruct:free",
        description="Modelo de chat de OpenRouter (ej. :free o openrouter/free)",
    )

    # --- faster-whisper (transcripción local) ---
    whisper_model_size: str = Field(
        default="base",
        description="Tamaño del modelo Whisper (tiny/base/small/medium/large-v3)",
    )
    whisper_device: str = Field(
        default="cpu",
        description="Dispositivo para Whisper: auto | cpu | cuda (default cpu para entornos sin CUDA)",
    )
    whisper_compute_type: str = Field(
        default="int8",
        description="Tipo de cómputo para Whisper: int8 | float16 | float32 (default int8 para CPU)",
    )

    # --- ChromaDB (memoria vectorial de forensia) ---
    chroma_persist_dir: str = Field(
        default=".chroma",
        description="Directorio de persistencia de ChromaDB",
    )

    # --- Acústico (anti-spoofing y verificación de locutor) ---
    allow_mock_acoustic: bool = Field(
        default=True,
        description="Modo simulado para modelos acústicos ONNX (no fallan sin .onnx)",
    )
    spoof_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Umbral de detección de spoofing (0-1)",
    )
    speaker_sim_threshold: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Umbral de similitud de locutor (0-1)",
    )

    # --- Rutas de modelos ONNX (vacío = modo mock, sin archivo .onnx) ---
    onnx_spoof_model_path: str = Field(
        default="",
        description="Ruta al modelo ONNX de anti-spoofing (vacío = mock)",
    )
    onnx_speaker_model_path: str = Field(
        default="",
        description="Ruta al modelo ONNX de verificación de locutor (vacío = mock)",
    )

    # --- Colecciones ChromaDB ---
    chroma_collection_speaker: str = Field(
        default="speaker_embeddings",
        description="Colección de embeddings de locutor autorizado",
    )
    chroma_collection_spoof: str = Field(
        default="spoof_signatures",
        description="Colección de firmas de audio sospechoso de spoofing",
    )

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()
