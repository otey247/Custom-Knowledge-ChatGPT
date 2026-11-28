import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from knowledge import CHUNK_OVERLAP, CHUNK_SIZE, Chunk, load_chunks, search


def write_pdf(path, texts):
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in texts:
        page = writer.add_blank_page(width=300, height=200)
        if text:
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = stream
    writer.write(path)


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_supported_sources_have_stable_relative_locators(self):
        (self.root / "nested").mkdir()
        (self.root / "nested/note.MD").write_text("# Team\nZèbre", encoding="utf-8-sig")
        (self.root / ".secret.md").write_text("private")
        (self.root / ".config").mkdir()
        (self.root / ".config/info.txt").write_text("private")
        (self.root / "data.json").write_text('{"key":"value"}')
        write_pdf(self.root / "manual.pdf", ["First page", "Second page"])
        chunks = load_chunks(self.root)
        self.assertEqual(
            [(c.source, c.locator) for c in chunks],
            [("data.json", "chunk 1"), ("manual.pdf", "page 1, chunk 1"),
             ("manual.pdf", "page 2, chunk 1"), ("nested/note.MD", "chunk 1")],
        )
        self.assertIn("Second page", chunks[2].text)
        self.assertIn("Zèbre", chunks[3].text)
        self.assertEqual(load_chunks(self.root), chunks)

    def test_long_unbroken_text_remains_reconstructable(self):
        text = ("abcdefg" * 750) + "end"
        (self.root / "code.txt").write_text(text)
        chunks = load_chunks(self.root)
        self.assertLessEqual(max(len(c.text) for c in chunks), CHUNK_SIZE)
        self.assertEqual(chunks[-1].locator, f"chunk {len(chunks)}")
        self.assertEqual(chunks[0].text + "".join(c.text[CHUNK_OVERLAP:] for c in chunks[1:]), text)

    def test_malformed_unreadable_and_unsupported_sources_explain_the_error(self):
        for name, data, pattern in [
            ("bad.json", b"invalid", "bad.json"),
            ("bad.txt", b"\xff\xfe", "bad.txt"),
            ("empty.md", b" \n", "contains no text"),
            ("sheet.xlsx", b"content", "Unsupported source sheet.xlsx"),
        ]:
            with self.subTest(name=name):
                path = self.root / name
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, pattern):
                    load_chunks(self.root)
                path.unlink()

    def test_blank_page_cannot_disappear_from_a_valid_pdf(self):
        write_pdf(self.root / "scan.pdf", ["Readable page", ""])
        with self.assertRaisesRegex(ValueError, r"scan\.pdf.*page 2.*OCR"):
            load_chunks(self.root)

    def test_empty_corpus_and_legacy_marker(self):
        self.assertEqual(load_chunks(self.root), [])
        marker = self.root / "Add json txt or pdfs here.txt"
        marker.touch()
        self.assertEqual(load_chunks(self.root), [])
        marker.write_text("This was a marker, now it has a policy.")
        self.assertEqual(load_chunks(self.root)[0].source, marker.name)

    def test_symlink_is_excluded(self):
        original = self.root / "original.txt"
        original.write_text("Included once.")
        try:
            (self.root / "linked.txt").symlink_to(original)
        except OSError:
            self.skipTest("This account cannot create symlinks.")
        self.assertEqual([c.source for c in load_chunks(self.root)], [original.name])

    def test_corpus_limit_raises_instead_of_truncating(self):
        (self.root / "too-long.txt").write_text("X" * (CHUNK_SIZE + 100))
        with patch("knowledge.MAX_CHUNKS", 1), self.assertRaisesRegex(ValueError, "corpus exceeds"):
            load_chunks(self.root)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.policy = Chunk("policy.md", "chunk 1", "Support tickets have a 48-hour response target.")
        self.hours = Chunk("calendar.txt", "chunk 1", "The office opens on weekdays at 9.")
        self.chunks = [self.policy, self.hours]

    def test_bm25_ranks_evidence_and_abstains_without_meaningful_overlap(self):
        self.assertEqual(search(self.chunks, "What is the response target?"), [self.policy])
        self.assertEqual(search(self.chunks, "What are the lunar phases?"), [])
        self.assertEqual(search(self.chunks, "what is the"), [])

    def test_semantic_paraphrase_without_word_overlap(self):
        result = search(self.chunks, "opening time", embeddings=[[0, 1], [10, 0]],
                        query_embedding=[2, 0])
        self.assertEqual(result, [self.hours])

    def test_rank_fusion_and_limit(self):
        shared = Chunk("also.txt", "chunk 1", "response status")
        result = search([self.policy, self.hours, shared], "response target", limit=1,
                        embeddings=[[0, 1], [1, 0], [0.9, 0.1]], query_embedding=[1, 0])
        self.assertEqual(result, [shared])

    def test_ties_follow_corpus_order(self):
        other = Chunk("another.md", "chunk 1", self.policy.text)
        self.assertEqual(search([other, self.policy], "target"), [other, self.policy])

    def test_rejects_misaligned_or_nonfinite_vectors(self):
        for vectors, query in [
            ([[1]], [1]), ([[1], [0, 1]], [1]), ([[1], [float("nan")]], [1]),
            ([[1], [1]], [0]), (None, [1]), ([[1], [1]], None),
        ]:
            with self.subTest(vectors=vectors, query=query), self.assertRaises(ValueError):
                search(self.chunks, "office", embeddings=vectors, query_embedding=query)


if __name__ == "__main__":
    unittest.main()
