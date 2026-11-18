"""Check local Markdown links in maintained project docs and companion indexes."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def main():
    documents = [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]
    for area in ("deepdfa_paper", "artur_future_work"):
        documents.extend((ROOT / area).glob("*.md"))
        documents.extend((ROOT / area / "docs").glob("*.md"))
    documents.append(ROOT / "results/README.md")
    if (ROOT / "third_party/README.md").exists():
        documents.append(ROOT / "third_party/README.md")
    errors = []
    checked = 0
    for document in documents:
        for match in re.finditer(r"\]\(([^)]+)\)", document.read_text()):
            link = match.group(1).strip().strip("<>")
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            target = document.parent / unquote(parsed.path)
            checked += 1
            if not target.exists():
                line = document.read_text().count("\n", 0, match.start()) + 1
                errors.append(f"{document.relative_to(ROOT)}:{line}: {link}")
    if errors:
        raise SystemExit("Broken documentation links:\n" + "\n".join(errors))
    print(f"Validated {checked} local links across {len(documents)} Markdown files")


if __name__ == "__main__":
    main()
