"""Main entry point for GenKM P3 source scraper.

Downloads and extracts structured content from Section 4.1 data sources.

Usage:
    # Scrape all Section 4.1 sources
    python -m src.genkg_lifecycle.p3.scraper.scraper

    # Scrape a single URL
    python -m src.genkg_lifecycle.p3.scraper.scraper --url "https://www.ndss.com.au/..."

    # Force re-download
    python -m src.genkg_lifecycle.p3.scraper.scraper --force
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from .downloader import download, source_id_for
from .extractors.html_extractor import extract_html
from .extractors.pdf_extractor import extract_pdf

logger = logging.getLogger(__name__)

# Project root (4 levels up from this file)
PROJECT_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = PROJECT_ROOT / "data" / "genkg_lifecycle" / "p3"
REGISTRY_DIR = PROJECT_ROOT / "data" / "genkg_lifecycle" / "p3"

# Section 4.1 confirmed data sources (deduplicated)
SECTION_41_SOURCES = [
    # HTML pages
    "https://www.ndss.com.au/living-with-diabetes/management-and-care/",
    "https://www.ndss.com.au/living-with-diabetes/management-and-care/hypoglycaemia/",
    "https://www.ndss.com.au/living-with-diabetes/management-and-care/ketoacidosis/",
    "https://www.ndss.com.au/living-with-diabetes/health-management/your-health-care-team/",
    # PDF documents
    "https://www.ndis.gov.au/media/7804/download?attachment=",
    "https://www.ndss.com.au/wp-content/uploads/fact-sheets/fact-sheet-managing-hypoglycaemia.pdf",
    "https://www.ndss.com.au/wp-content/uploads/fact-sheets/fact-sheet-managing-sick-days-for-type1.pdf",
    "https://www.ndss.com.au/wp-content/uploads/fact-sheets/fact-sheet-blood-glucose-monitoring.pdf",
    "https://www.ndss.com.au/wp-content/uploads/fact-sheets/fact-sheet-surgeries-and-hospital-stays.pdf",
]


def _is_pdf(content_type: str) -> bool:
    return "pdf" in content_type.lower()


def _load_registry(registry_path: Path) -> dict:
    """Load existing source_registry.json, keyed by source_id."""
    if registry_path.exists():
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        return {entry["source_id"]: entry for entry in data.get("sources", [])}
    return {}


def scrape_source(url: str, data_dir: Path, force: bool = False) -> dict:
    """Download and extract a single source. Returns a processing_history entry."""
    sid = source_id_for(url)
    logger.info("Processing %s (source_id: %s)", url, sid)

    # Step 1: Download
    result = download(url, data_dir, force=force)

    # Step 2: Extract
    raw_path = Path(result.file_path)
    processed_dir = data_dir / sid / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    content_path = processed_dir / "content.json"

    if _is_pdf(result.content_type):
        content = extract_pdf(raw_path, url, sid)
        engine = f"pymupdf/{__import__('pymupdf').__version__}"
    else:
        content = extract_html(raw_path, url, sid)
        engine = f"beautifulsoup4/{__import__('bs4').__version__}"

    # Add checksum from download
    content["metadata"]["checksum"] = result.checksum

    # Save processed output
    content_path.write_text(json.dumps(content, indent=2, ensure_ascii=False))
    logger.info("Saved extracted content to %s", content_path)

    # Build processing history entry
    processing_entry = {
        "download_timestamp": result.timestamp,
        "checksum": result.checksum,
        "sections": len(content.get("sections", [])),
        "word_count": content.get("metadata", {}).get("word_count", 0),
        "engine": engine,
        "status": "ok",
    }

    return {
        "source_id": sid,
        "url": url,
        "content_type": result.content_type,
        "title": content.get("title", ""),
        "processing_entry": processing_entry,
    }


def scrape_sources(
    urls: list[str] | None = None,
    data_dir: Path | None = None,
    force: bool = False,
) -> dict:
    """Scrape multiple sources and generate source_registry.json.

    Each source gets a processing_history array that appends on re-runs,
    allowing the registry to serve as a journal of all ingestion activity.

    Args:
        urls: List of URLs to scrape. Defaults to SECTION_41_SOURCES.
        data_dir: Base data directory. Defaults to DATA_DIR.
        force: Force re-download even if files exist.

    Returns:
        The full registry dict.
    """
    if urls is None:
        urls = SECTION_41_SOURCES
    if data_dir is None:
        data_dir = DATA_DIR

    data_dir.mkdir(parents=True, exist_ok=True)

    # Load existing registry to preserve processing_history
    # Registry lives in p1 (source of truth for all ingested sources)
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    registry_path = REGISTRY_DIR / "source_registry.json"
    existing = _load_registry(registry_path)

    ok_count = 0
    err_count = 0

    for url in urls:
        sid = source_id_for(url)
        try:
            result = scrape_source(url, data_dir, force=force)
            entry = result["processing_entry"]

            if sid in existing:
                # Append to processing_history
                existing[sid]["title"] = result["title"]
                existing[sid]["content_type"] = result["content_type"]
                existing[sid]["processing_history"].append(entry)
            else:
                # New source
                existing[sid] = {
                    "source_id": sid,
                    "url": url,
                    "content_type": result["content_type"],
                    "title": result["title"],
                    "processing_history": [entry],
                }
            ok_count += 1

        except Exception as e:
            logger.error("Failed to process %s: %s", url, e)
            error_entry = {
                "download_timestamp": datetime.now(timezone.utc).isoformat(),
                "checksum": None,
                "sections": 0,
                "word_count": 0,
                "engine": None,
                "status": f"error: {e}",
            }
            if sid in existing:
                existing[sid]["processing_history"].append(error_entry)
            else:
                existing[sid] = {
                    "source_id": sid,
                    "url": url,
                    "content_type": "",
                    "title": "",
                    "processing_history": [error_entry],
                }
            err_count += 1

    # Build output
    registry = {
        "version": "1.0",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source_count": len(existing),
        "sources": list(existing.values()),
    }

    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False))
    logger.info("Registry written to %s (%d sources)", registry_path, len(existing))

    print(f"\nScraping complete: {ok_count} succeeded, {err_count} failed")
    print(f"Registry: {registry_path}")

    return registry


def main():
    parser = argparse.ArgumentParser(
        description="GenKM P3 Source Scraper — download and extract Section 4.1 sources"
    )
    parser.add_argument(
        "--url",
        type=str,
        help="Scrape a single URL instead of all Section 4.1 sources",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if raw files exist",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=f"Base data directory (default: {DATA_DIR})",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    urls = [args.url] if args.url else None
    data_dir = Path(args.data_dir) if args.data_dir else None

    registry = scrape_sources(urls=urls, data_dir=data_dir, force=args.force)

    # Exit with error code if any source's latest processing failed
    has_errors = any(
        src["processing_history"][-1]["status"] != "ok"
        for src in registry["sources"]
    )
    if has_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
