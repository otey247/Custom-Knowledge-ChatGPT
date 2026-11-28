"""Read a small local corpus and retrieve passages with verifiable source locations."""

import json
import math
import re
import stat
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path


CHUNK_SIZE = 1600
CHUNK_OVERLAP = 160
MAX_CHUNKS = 10_000
SUPPORTED_SUFFIXES = {".txt", ".md", ".json", ".pdf"}
STOP_WORDS = set(
    "a an and are as at be by can did do does for from how i in is it me of on or "
    "our that the their there these this to was we what when where which who why "
    "will with would you your".split()
)


def _terms(text: str) -> list[str]:
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in STOP_WORDS]


@dataclass(frozen=True)
class Chunk:
    source: str
    locator: str
    text: str

    @cached_property
    def _counts(self) -> Counter[str]:
        return Counter(_terms(self.text))


def _split(text: str) -> Iterator[str]:
    """Prefer complete paragraphs, lines, or words; hard-wrap very long tokens."""
    text = text.strip()
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            for separator in ("\n\n", "\n", " "):
                boundary = text.rfind(separator, start + CHUNK_SIZE // 2, end)
                if boundary >= 0:
                    end = boundary + len(separator)
                    break
        passage = text[start:end].strip()
        if passage:
            yield passage
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP


def _is_link_or_hidden(path: Path, info) -> bool:
    attributes = getattr(info, "st_file_attributes", 0)
    return (
        path.name.startswith(".")
        or stat.S_ISLNK(info.st_mode)
        or bool(attributes & (stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_REPARSE_POINT))
    )


def _files(folder: Path) -> Iterator[Path]:
    for entry in sorted(folder.iterdir(), key=lambda path: path.name):
        info = entry.lstat()
        if _is_link_or_hidden(entry, info):
            continue
        if stat.S_ISDIR(info.st_mode):
            yield from _files(entry)
        elif stat.S_ISREG(info.st_mode):
            yield entry
        else:
            raise ValueError(f"Unsupported file type at {entry}. Use a regular document file.")


def _pages(path: Path) -> Iterator[tuple[int | None, str]]:
    if path.suffix.lower() != ".pdf":
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".json":
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        yield None, text
        return

    from pypdf import PdfReader

    with path.open("rb") as stream:
        reader = PdfReader(stream)
        if reader.is_encrypted:
            raise ValueError("encrypted PDF; supply a readable copy")
        if not len(reader.pages):
            raise ValueError("PDF contains no pages")
        for number, page in enumerate(reader.pages, 1):
            try:
                text = page.extract_text()
            except Exception as exc:
                raise ValueError(f"could not extract page {number}: {exc}") from exc
            if not text or not text.strip():
                raise ValueError(f"page {number} has no extractable text; OCR or provide a text copy")
            yield number, text


def load_chunks(root: Path) -> list[Chunk]:
    """Load all visible, regular source files. A broken source fails the entire load."""
    root = Path(root)
    if not root.is_dir() or _is_link_or_hidden(root, root.lstat()):
        raise ValueError(f"Choose a visible document directory that is not a link: {root}")
    chunks = []
    try:
        for path in _files(root):
            source = path.relative_to(root).as_posix()
            if path.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError(f"Unsupported source {source}. Use TXT, MD, JSON, or PDF.")
            # Older checkouts contain this empty marker in docs/.
            if source == "Add json txt or pdfs here.txt" and path.stat().st_size == 0:
                continue
            try:
                for page, text in _pages(path):
                    if not text.strip():
                        raise ValueError("file contains no text")
                    for number, passage in enumerate(_split(text), 1):
                        locator = f"chunk {number}"
                        if page is not None:
                            locator = f"page {page}, {locator}"
                        chunks.append(Chunk(source, locator, passage))
                        if len(chunks) > MAX_CHUNKS:
                            raise ValueError(f"corpus exceeds the limit of {MAX_CHUNKS:,} chunks")
            except Exception as exc:
                raise ValueError(f"Cannot index {source}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Cannot read document directory: {exc}") from exc
    return chunks


def _lexical_scores(chunks: Sequence[Chunk], words: set[str]) -> dict[int, float]:
    """Okapi BM25 with k1=1.2 and b=0.75."""
    if not words:
        return {}
    lengths = [chunk._counts.total() for chunk in chunks]
    mean_length = sum(lengths) / len(lengths) or 1.0
    frequencies = Counter(word for chunk in chunks for word in words if word in chunk._counts)
    weights = {
        word: math.log1p((len(chunks) - frequency + 0.5) / (frequency + 0.5))
        for word, frequency in frequencies.items()
    }
    scores = {}
    for i, (chunk, length) in enumerate(zip(chunks, lengths)):
        norm = 1.2 * (0.25 + 0.75 * length / mean_length)
        score = math.fsum(
            weights[word] * chunk._counts[word] * 2.2 / (chunk._counts[word] + norm)
            for word in weights if word in chunk._counts
        )
        if score > 0:
            scores[i] = score
    return scores


def _cosine(vector: Sequence[float], query: Sequence[float], query_norm: float) -> float:
    if len(vector) != len(query):
        raise ValueError("Document and query embeddings must have the same dimension.")
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or not norm:
        raise ValueError("Document embeddings must be finite, nonzero vectors.")
    return math.fsum((x / norm) * (y / query_norm) for x, y in zip(vector, query))


def search(
    chunks: Sequence[Chunk],
    question: str,
    *,
    limit: int = 5,
    embeddings: Sequence[Sequence[float]] | None = None,
    query_embedding: Sequence[float] | None = None,
) -> list[Chunk]:
    """Rank lexical matches, optionally fusing them with cosine matches using RRF."""
    if (embeddings is None) != (query_embedding is None):
        raise ValueError("Provide both document embeddings and a query embedding for hybrid search.")
    if embeddings is not None and len(embeddings) != len(chunks):
        raise ValueError("Provide one embedding per chunk in the same order as the corpus.")
    if limit < 1 or not chunks or not question.strip():
        return []
    lexical = _lexical_scores(chunks, set(_terms(question)))
    rankings = [lexical]
    if embeddings is not None and query_embedding is not None:
        query_norm = math.hypot(*query_embedding)
        if not math.isfinite(query_norm) or not query_norm:
            raise ValueError("The query embedding must be a finite, nonzero vector.")
        semantic = {}
        for i, vector in enumerate(embeddings):
            score = _cosine(vector, query_embedding, query_norm)
            if score >= 0.30:
                semantic[i] = score
        rankings.append(semantic)

    fused = Counter()
    for scores in rankings:
        for rank, i in enumerate(sorted(scores, key=lambda i: (-scores[i], i)), 1):
            fused[i] += 1 / (60 + rank)
    indices = sorted(fused, key=lambda i: (-fused[i], i))[:limit]
    return [chunks[i] for i in indices]
