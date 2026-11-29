"""Print the extracted text of one PDF page.

Usage: python -m backend.scripts.debug_page <pdf> <page> [--chunks]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Works from the repo root, from backend/, or as `python -m backend.scripts.debug_page`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.pdf_handler import compute_doc_id, describe_page, extract_pages, split_pages


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.DEBUG)
    parser = argparse.ArgumentParser(description="Show extracted text for one PDF page.")
    parser.add_argument("pdf", help="Path to the PDF")
    parser.add_argument("page", type=int, help="1-based page number")
    parser.add_argument("--chunks", action="store_true", help="Also print chunks for that page")
    args = parser.parse_args(argv)

    data = open(args.pdf, "rb").read()
    print(describe_page(data, args.page))
    if args.chunks:
        print("\nchunks:")
        pages = extract_pages(data, compute_doc_id(data), args.pdf)
        for chunk in split_pages(pages):
            if chunk.metadata["page"] != args.page:
                continue
            print(f"\n--- {chunk.metadata['chunk_id']} ---")
            print(chunk.page_content)
    return 0


if __name__ == "__main__":
    sys.exit(main())
