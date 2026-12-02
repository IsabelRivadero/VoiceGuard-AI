# VoiceGuard-AI - Dockerfile para la API forense de audio
FROM python:3.11-slim

WORKDIR /app

# Dependencias del sistema (mínimas, para compilación de wheels si fuera necesario)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        && rm -rf /var/lib/apt/lists/*

# Dependencias de Python
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[dev]"

# Código de la aplicación
COPY src ./src
COPY .env.example .env.example

# Puerto de la API
EXPOSE 8000

# Ejecutar la API con uvicorn
CMD ["uvicorn", "voiceguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
