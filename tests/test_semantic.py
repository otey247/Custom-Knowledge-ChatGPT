import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from knowledge import Chunk
from semantic import DEFAULT_MODEL, SemanticIndex


class FakeEmbeddings:
    def __init__(self):
        self.calls = []
        self.vectors = {
            "alpha evidence": [1, 0],
            "beta evidence": [0, 1],
            "updated document": [1, 1],
            "private question": [0, 1],
        }
        self.transform = lambda rows: list(reversed(rows))

    def create(self, *, model, input, encoding_format):
        self.calls.append((model, list(input)))
        assert encoding_format == "float"
        rows = [SimpleNamespace(index=i, embedding=self.vectors[text]) for i, text in enumerate(input)]
        return SimpleNamespace(data=self.transform(rows))


class SemanticIndexTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name, "cache", "index.sqlite3")
        self.embeddings = FakeEmbeddings()
        self.client = SimpleNamespace(embeddings=self.embeddings)
        self.alpha = Chunk("private-filename.txt", "chunk 1", "alpha evidence")
        self.beta = Chunk("second.md", "chunk 2", "beta evidence")
        self.env = patch.dict(os.environ, {"OPENAI_EMBEDDING_MODEL": ""})
        self.env.start()
        self.addCleanup(self.env.stop)

    def index(self, *chunks):
        return SemanticIndex(self.client, chunks, cache_path=self.cache)

    def test_reversed_response_rows_and_cache_hits_align_to_current_passages(self):
        index = self.index(self.alpha, self.beta)
        self.assertEqual(index.search("private question"), [self.beta])
        renamed = Chunk("new.txt", "chunk 7", self.beta.text)
        index = self.index(renamed, self.alpha, self.beta)
        self.assertEqual(index.search("private question"), [renamed, self.beta])
        self.assertEqual(self.embeddings.calls, [
            (DEFAULT_MODEL, ["alpha evidence", "beta evidence"]),
            (DEFAULT_MODEL, ["private question"]),
            (DEFAULT_MODEL, ["private question"]),
        ])
        with closing(sqlite3.connect(self.cache)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM embeddings").fetchone(), (2,))
        cache_bytes = self.cache.read_bytes()
        for cleartext in [b"alpha evidence", b"private question", b"private-filename.txt"]:
            self.assertNotIn(cleartext, cache_bytes)

    def test_changed_text_and_embedding_model_have_separate_entries(self):
        self.index(self.alpha, self.alpha, self.beta)
        updated = Chunk(self.beta.source, self.beta.locator, "updated document")
        self.index(self.alpha, updated)
        with patch.dict(os.environ, {"OPENAI_EMBEDDING_MODEL": "fixture-embedding"}):
            self.index(self.alpha, updated)
        self.index(self.beta)
        self.assertEqual(self.embeddings.calls, [
            (DEFAULT_MODEL, ["alpha evidence", "beta evidence"]),
            (DEFAULT_MODEL, ["updated document"]),
            ("fixture-embedding", ["alpha evidence", "updated document"]),
        ])

    def test_failed_batch_keeps_completed_batches_and_retries_only_missing_text(self):
        def fail_second_batch(rows):
            if len(self.embeddings.calls) == 2:
                raise ConnectionError("fixture failure")
            return rows

        self.embeddings.transform = fail_second_batch
        with patch("semantic.BATCH_SIZE", 1):
            with self.assertRaises(ConnectionError):
                self.index(self.alpha, self.beta)
            self.index(self.alpha, self.beta)
        self.assertEqual([texts for _, texts in self.embeddings.calls], [
            ["alpha evidence"], ["beta evidence"], ["beta evidence"],
        ])

    def test_malformed_batches_leave_no_partial_cache_entries(self):
        for transform in [
            lambda rows: rows[:1],
            lambda rows: [rows[0], rows[0]],
            lambda rows: [rows[0], SimpleNamespace(index=9, embedding=[0, 1])],
            lambda rows: [rows[0], SimpleNamespace(index=1, embedding=[1])],
            lambda rows: [rows[0], SimpleNamespace(index=1, embedding=[float("nan"), 0])],
        ]:
            with self.subTest(transform=transform):
                self.embeddings.transform = transform
                with self.assertRaises(ValueError):
                    self.index(self.alpha, self.beta)
                with closing(sqlite3.connect(self.cache)) as db:
                    count, = db.execute("SELECT COUNT(*) FROM embeddings").fetchone()
                self.assertEqual(count, 0)
        self.embeddings.transform = lambda rows: rows
        self.assertEqual(self.index(self.alpha, self.beta).search("private question"), [self.beta])

    def test_empty_searches_make_no_query_request(self):
        self.assertEqual(self.index().search("private question"), [])
        index = self.index(self.alpha)
        self.assertEqual(index.search("   "), [])
        self.assertEqual(index.search("private question", limit=0), [])
        self.assertEqual(len(self.embeddings.calls), 1)


if __name__ == "__main__":
    unittest.main()
