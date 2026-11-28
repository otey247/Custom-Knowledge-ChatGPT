"""Check the README reading order, publication placeholders and local references."""

import argparse
import re
import sys
from functools import cache
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
SECTIONS = (
    "See it in action", "Key capabilities", "Quick start",
    "Prerequisites and compatibility", "Architecture", "Development and testing",
    "Configuration and security", "Documentation and support", "Contributing", "License",
)
PLACEHOLDER = re.compile(
    r"\{\{\s*[A-Z][A-Z_0-9]*\s*\}\}|"
    r"\b(?:hero|feature|architecture|agent-workflow)-example\.(?:webp|png|svg)\b"
)
HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)(?:\s+#+)?\s*$", re.MULTILINE)
LINK = re.compile(
    r"(!?)\[([^\]\n]*)\]\(\s*(?:<([^>\n]+)>|([^\s()]+(?:\([^\s()]*\)[^\s()]*)*))"
    r'(?:\s+["\'][^)\n]*["\'])?\s*\)'
)


@cache
def markdown(path):
    text = path.read_text(encoding="utf-8-sig")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    # Code samples and Mermaid diagrams can contain text that resembles a link.
    lines = []
    fence = ""
    for line in text.splitlines():
        marker = re.match(r"^ {0,3}(\x60{3,}|~{3,})(.*)$", line)
        if marker and not fence:
            fence = marker[1]
        elif fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        else:
            lines.append(line)
    return text, "\n".join(lines)


class HtmlReferences(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(values["id"])
        if tag == "img":
            self.links.append((True, values.get("alt") or "", values.get("src") or ""))
        if tag == "a" and values.get("href"):
            self.links.append((False, "", values["href"]))


@cache
def references_and_anchors(path):
    _, prose = markdown(path)
    html = HtmlReferences()
    html.feed(prose)
    anchors = html.ids.copy()
    for _, title in HEADING.findall(prose):
        title = LINK.sub(r"\2", title)
        slug = re.sub(r"[^\w -]", "", title.casefold()).replace(" ", "-")
        anchor = slug
        suffix = 0
        while anchor in anchors:
            suffix += 1
            anchor = f"{slug}-{suffix}"
        anchors.add(anchor)
    links = list(html.links)
    for match in LINK.finditer(prose):
        image, label, bracketed, plain = match.groups()
        links.append((bool(image), label, bracketed or plain))
    return links, anchors


def inspect(path, errors):
    name = path.relative_to(ROOT)
    text, _ = markdown(path)
    for token in sorted(set(PLACEHOLDER.findall(text))):
        errors.append(f"{name}: replace starter template text {token!r}")

    linked_docs = set()
    links, _ = references_and_anchors(path)
    for image, label, destination in links:
        if image and (not label.strip() or not destination):
            errors.append(f"{name}: an image needs both alt text and a source")
        url = urlsplit(destination)
        if url.scheme or url.netloc:
            continue
        target = (path.parent / unquote(url.path)).resolve() if url.path else path
        if not target.is_relative_to(ROOT) or not target.exists():
            errors.append(f"{name}: missing or out-of-repository target {destination!r}")
            continue
        if image and target.is_file() and target.stat().st_size > 1024 * 1024:
            print(f"Warning: {name} links an image over 1 MiB: {destination}")
        if target.is_file() and target.suffix.lower() in {".md", ".markdown"}:
            linked_docs.add(target)
            if url.fragment and unquote(url.fragment) not in references_and_anchors(target)[1]:
                errors.append(f"{name}: missing heading in {destination!r}")
    return linked_docs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readme", type=Path, default=ROOT / "README.md", nargs="?")
    parser.add_argument("--check-linked-docs", action="store_true",
                        help="also validate each Markdown file linked by the README")
    args = parser.parse_args()
    readme = args.readme.resolve()
    if not readme.is_relative_to(ROOT) or not readme.is_file():
        parser.error("supply a README file inside the repository")

    errors = []
    _, prose = markdown(readme)
    sections = [title.casefold() for level, title in HEADING.findall(prose) if level == "##"]
    required = [title.casefold() for title in SECTIONS]
    if [title for title in sections if title in required] != required:
        errors.append("README sections must appear once in this order: " + ", ".join(SECTIONS))
    linked = inspect(readme, errors)
    if args.check_linked_docs:
        for doc in sorted(linked - {readme}):
            inspect(doc, errors)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print("README checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
