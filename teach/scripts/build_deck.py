#!/usr/bin/env python3
"""Build a Colloquium slide deck for rlhfbook.com (HTML, assets, PDF, share image).

Sets site-wide defaults when omitted from deck frontmatter:
  - canonical `url` (e.g. https://rlhfbook.com/teach/rl-systems-2026/)
  - `share_image: share.png` (Open Graph / Twitter large-image card captured from slide 1)
  - `pdf: slides.pdf` (shows the native PDF button alongside Copy slide)

Assets are copied into `out_dir/assets/` before headless Chromium renders
`slides.pdf` and `share.png`, so every relative asset resolves cleanly and no
build artifacts are written next to the markdown source.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deck_assets

from colloquium.build import _write_text_atomic, build_deck
from colloquium.export import export_pdf, export_share_image
from colloquium.parse import parse_file

_OG_IMAGE_RE = re.compile(r'(<meta property="og:image" content="[^"]+">)')

# Colloquium hides `.colloquium-controls` on touch devices alongside the
# fullscreen Present button. Keep `Copy slide` and `PDF` accessible in the
# top-right on mobile (styled to match the mobile `SLIDES` pill so they read
# cleanly on both portrait black letterbox bars and landscape white slides),
# while keeping Present, print, capture, and embedded modes hidden.
_MOBILE_CONTROLS_CSS = """
@media (hover: none) and (pointer: coarse) {
  body:not(.colloquium-capture):not(.colloquium-embedded) .colloquium-controls {
    display: flex !important;
    top: max(12px, env(safe-area-inset-top));
    right: max(12px, env(safe-area-inset-right));
    gap: 8px;
  }
  .colloquium-control {
    opacity: 1;
    height: 36px;
    padding: 0 14px;
    font-size: 13px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.94);
    color: var(--colloquium-accent);
    border: 1px solid rgba(15, 52, 96, 0.14);
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
  }
  .colloquium-present {
    display: none !important;
  }
}
@media print {
  .colloquium-controls {
    display: none !important;
  }
}
"""


def _inject_og_dimensions(html: str, width: int, height: int) -> str:
    if 'property="og:image:width"' in html:
        return html
    replacement = (
        r"\1\n"
        f'<meta property="og:image:width" content="{width}">\n'
        f'<meta property="og:image:height" content="{height}">'
    )
    return _OG_IMAGE_RE.sub(replacement, html, count=1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Path to the deck markdown file")
    parser.add_argument("out_dir", help="Output directory (e.g. build/html/teach/rl-systems-2026)")
    parser.add_argument("--url", required=True, help="Canonical public URL for the deck directory")
    parser.add_argument(
        "--share-scale",
        type=float,
        default=2.0,
        help="Device scale factor for the 1280x720 cover-slide share image (default: 2.0 -> 2560x1440)",
    )
    args = parser.parse_args(argv)

    src = Path(args.source).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    deck = parse_file(str(src))

    if not (deck.url or "").strip():
        deck.url = args.url.rstrip("/") + "/"

    generate_share_png = False
    if deck.share_image is False or not deck.share_image:
        deck.share_image = "share.png"
        generate_share_png = True
    elif deck.share_image is True or (
        isinstance(deck.share_image, str) and deck.share_image.strip().lower() in {"auto", "true", "share.png"}
    ):
        deck.share_image = "share.png"
        generate_share_png = True

    if deck.pdf is False or not deck.pdf:
        deck.pdf = "slides.pdf"

    deck.custom_css = f"{deck.custom_css}\n{_MOBILE_CONTROLS_CSS}" if deck.custom_css else _MOBILE_CONTROLS_CSS

    html = build_deck(deck, output_stem="index")
    if generate_share_png:
        width = round(1280 * args.share_scale)
        height = round(720 * args.share_scale)
        html = _inject_og_dimensions(html, width, height)

    html_path = out_dir / "index.html"
    _write_text_atomic(str(html_path), html)
    if not html_path.is_file() or html_path.stat().st_size == 0:
        print(f"ERROR: failed to write {html_path}", file=sys.stderr)
        return 1

    # Copy referenced assets before Chromium exports PDF and share.png.
    deck_assets.copy_assets(src, out_dir)

    pdf_path = out_dir / "slides.pdf"
    pdf_result = export_pdf(str(html_path), str(pdf_path))
    if not pdf_result or not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        print(f"ERROR: failed to export PDF {pdf_path}", file=sys.stderr)
        return 1

    if generate_share_png:
        share_path = out_dir / "share.png"
        share_result = export_share_image(str(html_path), str(share_path), scale=args.share_scale)
        if not share_result or not share_path.is_file() or share_path.stat().st_size == 0:
            print(f"ERROR: failed to export share image {share_path}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
