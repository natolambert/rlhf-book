#!/usr/bin/env python3
"""Per-deck asset discovery, copying, and content hashing for teaching slides.

Used by the root Makefile so each rendered deck only copies (and hashes) the
assets it actually references, rather than duplicating all of teach/course/assets/
into every lecture directory.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import sys
from pathlib import Path

# Matches relative `assets/...` references (Markdown images, HTML src, CSS url)
# while excluding absolute URLs (`https://.../assets/...`) and root-absolute
# paths (`/assets/...`).
_ASSET_RE = re.compile(r"(?<![A-Za-z0-9_./:-])assets/[A-Za-z0-9_./-]+")
_CUSTOM_CSS_RE = re.compile(r"^custom_css:\s*([^\s#]+)", re.MULTILINE)
_SHARE_IMAGE_RE = re.compile(r"^share_image:\s*([^\n#]+)", re.MULTILINE)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _extract_frontmatter(text: str) -> str:
    if not text.startswith("---"):
        return ""
    end = text.find("\n---", 3)
    return "" if end == -1 else text[3:end]


def _extract_custom_css(deck_path: Path, text: str) -> Path | None:
    frontmatter = _extract_frontmatter(text)
    if not frontmatter:
        return None
    m = _CUSTOM_CSS_RE.search(frontmatter)
    if not m:
        return None
    raw = m.group(1).strip().strip("\"'")
    if not raw or raw in {"|", ">"}:
        return None
    css_path = deck_path.parent / raw
    return css_path if css_path.is_file() else None


def expected_share_output(deck_path: Path) -> str | None:
    """Return the relative share-image path expected inside out_dir, or None for external URLs."""
    frontmatter = _extract_frontmatter(deck_path.read_text(encoding="utf-8"))
    m = _SHARE_IMAGE_RE.search(frontmatter) if frontmatter else None
    if not m:
        return "share.png"
    raw = m.group(1).strip().strip("\"'")
    if not raw or raw.lower() in {"auto", "true", "false", "none", "share.png"}:
        return "share.png"
    if raw.startswith("/") or re.match(r"^[a-z][a-z0-9+.-]*:", raw, re.IGNORECASE):
        return None
    return raw


def has_outputs(deck_path: Path, out_dir: Path) -> bool:
    """Return True if all required built outputs for deck_path exist and are non-empty."""
    required = ["index.html", "slides.pdf"]
    share_rel = expected_share_output(deck_path)
    if share_rel:
        required.append(share_rel)
    return all((out_dir / rel).is_file() and (out_dir / rel).stat().st_size > 0 for rel in required)


def referenced_assets(deck_path: Path) -> list[str]:
    """Return sorted relative `assets/...` paths that exist next to deck_path."""
    text = deck_path.read_text(encoding="utf-8")
    candidates = set(_ASSET_RE.findall(text))

    css_path = _extract_custom_css(deck_path, text)
    if css_path is not None:
        candidates.update(_ASSET_RE.findall(css_path.read_text(encoding="utf-8")))

    base = deck_path.parent
    return sorted(rel for rel in candidates if (base / rel).is_file())


def deck_hash(deck_path: Path) -> str:
    """Compute a portable SHA-256 stamp for a deck's inputs."""
    h = hashlib.sha256()

    def add_file(label: str, path: Path) -> None:
        h.update(label.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")

    root = _repo_root()
    for rel_tool in (
        "pyproject.toml",
        "teach/scripts/build_deck.py",
        "teach/scripts/deck_assets.py",
    ):
        tool_path = root / rel_tool
        if tool_path.is_file():
            add_file(rel_tool, tool_path)

    add_file(deck_path.name, deck_path)

    text = deck_path.read_text(encoding="utf-8")
    css_path = _extract_custom_css(deck_path, text)
    if css_path is not None:
        add_file(css_path.name, css_path)

    refs_bib = deck_path.parent / "refs.bib"
    if refs_bib.is_file():
        add_file("refs.bib", refs_bib)

    for rel in referenced_assets(deck_path):
        add_file(rel, deck_path.parent / rel)

    return h.hexdigest()


def copy_assets(deck_path: Path, out_dir: Path) -> None:
    """Replace out_dir/assets with only the assets referenced by deck_path."""
    out_assets = out_dir / "assets"
    if out_assets.exists():
        shutil.rmtree(out_assets)

    assets = referenced_assets(deck_path)
    if not assets:
        return

    base = deck_path.parent
    for rel in assets:
        src = base / rel
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(
            "Usage: deck_assets.py <hash|copy|list|has-outputs> <deck.md> [out_dir]",
            file=sys.stderr,
        )
        return 2

    cmd = argv[1]
    deck_path = Path(argv[2])

    if cmd == "hash":
        print(deck_hash(deck_path))
        return 0
    if cmd == "list":
        for rel in referenced_assets(deck_path):
            print(rel)
        return 0
    if cmd == "copy":
        if len(argv) < 4:
            print("Usage: deck_assets.py copy <deck.md> <out_dir>", file=sys.stderr)
            return 2
        copy_assets(deck_path, Path(argv[3]))
        return 0
    if cmd == "has-outputs":
        if len(argv) < 4:
            print("Usage: deck_assets.py has-outputs <deck.md> <out_dir>", file=sys.stderr)
            return 2
        return 0 if has_outputs(deck_path, Path(argv[3])) else 1

    print(f"Unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
