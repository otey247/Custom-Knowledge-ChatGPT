"""Run the offline lexical retrieval checks against the two shipped sample files."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from knowledge import load_chunks, search


SAMPLES = Path(__file__).resolve().parents[1] / "docs"
VISITOR = "visitor-guide.md"
WORKSHOP = "workshop-notes.txt"
CASES = (
    ("When does intake close?", VISITOR, "Intake closes 45 minutes before the session ends."),
    ("What is the label on the orange parts bin?", WORKSHOP, "The orange parts bin is labeled RC-17."),
    ("What should I bring to collect a repaired item?", VISITOR, "Bring the blue claim ticket to collect a repaired item."),
    ("Which constellations are visible from Antarctica?", None, None),
)


def main():
    with TemporaryDirectory() as scratch:
        corpus = Path(scratch)
        for filename in (VISITOR, WORKSHOP):
            copyfile(SAMPLES / filename, corpus / filename)
        chunks = load_chunks(corpus)

    successes = 0
    for question, source, fact in CASES:
        hits = search(chunks, question, limit=1)
        result = f"{hits[0].source}, {hits[0].locator}" if hits else "no match"
        if source is None:
            passed = not hits
        else:
            passed = bool(hits) and hits[0].source == source and fact in hits[0].text
        print(f"{'PASS' if passed else 'FAIL'}  {question} -> {result}")
        if not passed:
            print(f"      Expected {source or 'no match'}" + (f" containing: {fact}" if fact else ""))
        successes += passed

    print(f"{successes}/{len(CASES)} lexical retrieval checks passed.")
    return 0 if successes == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
