"""Configuración global de pytest para VoiceGuard-AI.

Añade el directorio raíz del proyecto a sys.path para permitir importar
módulos fuera del paquete src/ (por ejemplo, scripts/).
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
