"""Memoria vectorial con ChromaDB para embeddings de locutor y firmas de spoofing.

Envuelve chromadb.PersistentClient usando CHROMA_PERSIST_DIR. Permite
enrolar embeddings de locutor autorizado y firmas de audio sospechoso, y
consultar el match más cercano por similitud coseno.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import chromadb
import numpy as np
from chromadb.api.models.Collection import Collection

from voiceguard.config import settings

logger = logging.getLogger(__name__)


class ChromaStore:
    """Tienda vectorial persistente con ChromaDB."""

    def __init__(self, persist_dir: Optional[Union[str, Path]] = None) -> None:
        self.persist_dir = Path(persist_dir or settings.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client: Optional[chromadb.PersistentClient] = None

    @property
    def client(self) -> chromadb.PersistentClient:
        if self._client is None:
            logger.info(
                "Inicializando ChromaDB persistente en: %s", self.persist_dir
            )
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def get_or_create_collection(self, name: str) -> Collection:
        return self.client.get_or_create_collection(name=name)

    def enroll_speaker(
        self,
        speaker_id: str,
        embedding: np.ndarray,
        collection_name: Optional[str] = None,
    ) -> str:
        """Guarda un embedding de locutor autorizado. Devuelve el ID enrolado."""
        collection = self.get_or_create_collection(
            collection_name or settings.chroma_collection_speaker
        )
        emb = embedding.astype(np.float32).tolist()
        collection.add(
            ids=[speaker_id],
            embeddings=[emb],
            metadatas=[{"type": "speaker"}],
        )
        logger.info("Locutor enrolado: %s (colección=%s)", speaker_id, collection.name)
        return speaker_id

    def enroll_spoof_signature(
        self,
        audio_id: str,
        embedding: np.ndarray,
        collection_name: Optional[str] = None,
    ) -> str:
        """Guarda una firma de audio sospechoso de spoofing."""
        collection = self.get_or_create_collection(
            collection_name or settings.chroma_collection_spoof
        )
        emb = embedding.astype(np.float32).tolist()
        collection.add(
            ids=[audio_id],
            embeddings=[emb],
            metadatas=[{"type": "spoof_signature"}],
        )
        logger.info("Firma de spoof enrolada: %s", audio_id)
        return audio_id

    def query_speaker(
        self,
        embedding: np.ndarray,
        collection_name: Optional[str] = None,
        top_k: int = 1,
    ) -> list[dict]:
        """Consulta el match más cercano de locutor por similitud coseno."""
        collection = self.get_or_create_collection(
            collection_name or settings.chroma_collection_speaker
        )
        emb = embedding.astype(np.float32).tolist()
        results = collection.query(
            query_embeddings=[emb],
            n_results=top_k,
            include=["distances", "metadatas"],
        )
        return self._format_query_results(results)

    def query_spoof(
        self,
        embedding: np.ndarray,
        collection_name: Optional[str] = None,
        top_k: int = 1,
    ) -> list[dict]:
        """Consulta firmas de spoofing similares."""
        collection = self.get_or_create_collection(
            collection_name or settings.chroma_collection_spoof
        )
        emb = embedding.astype(np.float32).tolist()
        results = collection.query(
            query_embeddings=[emb],
            n_results=top_k,
            include=["distances", "metadatas"],
        )
        return self._format_query_results(results)

    @staticmethod
    def _format_query_results(results: dict) -> list[dict]:
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        out: list[dict] = []
        for idx, id_ in enumerate(ids):
            out.append(
                {
                    "id": id_,
                    "distance": float(distances[idx]) if idx < len(distances) else 0.0,
                    "metadata": metadatas[idx] if idx < len(metadatas) else {},
                }
            )
        return out
