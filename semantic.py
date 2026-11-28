"""Optional hybrid retrieval with a local, content-addressed embedding cache."""

import hashlib
import math
import os
import sqlite3
import struct
import sys
from array import array
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from knowledge import Chunk, search


DEFAULT_CACHE = Path(__file__).resolve().parent / ".cache" / "knowledge-chat" / "embeddings.sqlite3"
DEFAULT_MODEL = "text-embedding-3-small"
BATCH_SIZE = 32


def _check_vector(vector: array, dimension: int | None) -> None:
    if dimension is not None and len(vector) != dimension:
        raise ValueError("Inconsistent embedding dimensions for the selected model.")
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("The embedding vector must contain finite values and have nonzero length.")


def _embed(client, model: str, texts: list[str], dimension: int | None) -> list[array]:
    response = client.embeddings.create(model=model, input=texts, encoding_format="float")
    rows = sorted(response.data, key=lambda row: row.index)
    if len(rows) != len(texts) or any(type(row.index) is not int or row.index != i
                                      for i, row in enumerate(rows)):
        raise ValueError("Embedding response did not contain one unique index per input.")
    vectors = []
    for row in rows:
        vector = array("f", row.embedding)
        _check_vector(vector, dimension)
        dimension = len(vector)
        vectors.append(vector)
    return vectors


def _decode(blob: bytes) -> array:
    vector = array("f")
    vector.frombytes(blob)
    if sys.byteorder == "big":
        vector.byteswap()
    return vector


class SemanticIndex:
    def __init__(self, client, chunks: Sequence[Chunk], *, cache_path: Path = DEFAULT_CACHE):
        self.client = client
        self.chunks = tuple(chunks)
        self.model = os.getenv("OPENAI_EMBEDDING_MODEL", "").strip() or DEFAULT_MODEL
        digests = [hashlib.sha256(c.text.encode("utf-8")).digest() for c in self.chunks]
        texts = {digest: chunk.text for digest, chunk in zip(digests, self.chunks)}

        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(cache_path, timeout=30)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    model TEXT NOT NULL, digest BLOB NOT NULL, vector BLOB NOT NULL,
                    PRIMARY KEY (model, digest)
                ) WITHOUT ROWID
            """)
            vectors = self._load_vectors(db, texts)
        self.vectors = [vectors[digest] for digest in digests]

    def _load_vectors(self, db, texts: dict[bytes, str]) -> dict[bytes, array]:
        keys = list(texts)
        vectors = {}
        dimension = None
        for start in range(0, len(keys), BATCH_SIZE):
            batch = keys[start:start + BATCH_SIZE]
            placeholders = ",".join("?" for _ in batch)
            for digest, blob in db.execute(
                f"SELECT digest, vector FROM embeddings WHERE model = ? AND digest IN ({placeholders})",
                (self.model, *batch),
            ):
                vector = _decode(blob)
                _check_vector(vector, dimension)
                dimension = len(vector)
                vectors[digest] = vector

            missing = [key for key in batch if key not in vectors]
            if not missing:
                continue
            fresh = _embed(self.client, self.model, [texts[key] for key in missing], dimension)
            dimension = len(fresh[0])
            # Never hold a database write lock over the network call. The unique key
            # lets two instances finish indexing the same content concurrently.
            with db:
                db.executemany(
                    "INSERT INTO embeddings(model, digest, vector) VALUES (?, ?, ?) "
                    "ON CONFLICT(model, digest) DO NOTHING",
                    ((self.model, key, struct.pack(f"<{dimension}f", *vec))
                     for key, vec in zip(missing, fresh)),
                )
            vectors.update(zip(missing, fresh))
        return vectors

    def search(self, question: str, *, limit: int = 5) -> list[Chunk]:
        if not self.chunks or not question.strip() or limit < 1:
            return []
        query_vector, = _embed(self.client, self.model, [question], len(self.vectors[0]))
        return search(self.chunks, question, limit=limit, embeddings=self.vectors,
                      query_embedding=query_vector)
