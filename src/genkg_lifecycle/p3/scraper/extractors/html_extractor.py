"""Extract structured content from HTML pages with layout metadata."""

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup, NavigableString, Tag

from . import table_to_html

logger = logging.getLogger(__name__)

# Elements to strip before extraction
STRIP_TAGS = {"script", "style", "nav", "footer", "header", "aside", "noscript", "iframe"}

# Heading tags in order
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}


def _heading_level(tag_name: str) -> int:
    return int(tag_name[1]) if tag_name in HEADING_TAGS else 0


def _clean_text(text: str) -> str:
    """Collapse whitespace and strip."""
    return re.sub(r"\s+", " ", text).strip()


def _extract_list(tag: Tag) -> Optional[dict]:
    """Extract a <ul> or <ol> as a content block."""
    items = []
    for li in tag.find_all("li", recursive=False):
        text = _clean_text(li.get_text())
        if text:
            items.append(text)
    if not items:
        return None
    return {
        "type": "list",
        "list_type": "ordered" if tag.name == "ol" else "unordered",
        "items": items,
    }


def _extract_table(tag: Tag) -> Optional[dict]:
    """Extract a <table> as a content block."""
    headers = []
    rows = []

    thead = tag.find("thead")
    if thead:
        for th in thead.find_all(["th", "td"]):
            headers.append(_clean_text(th.get_text()))

    for tr in tag.find_all("tr"):
        cells = tr.find_all(["td", "th"])
        if not cells:
            continue
        row = [_clean_text(c.get_text()) for c in cells]
        # If no explicit thead, treat first row as headers
        if not headers and tr.find("th"):
            headers = row
        else:
            rows.append(row)

    if not rows and not headers:
        return None
    return {
        "type": "table",
        "headers": headers,
        "rows": rows,
        "html": table_to_html(headers, rows),
    }


def _extract_content_blocks(container: Tag) -> list[dict]:
    """Walk direct children of a container and extract content blocks."""
    blocks = []
    for child in container.children:
        if isinstance(child, NavigableString):
            text = _clean_text(str(child))
            if text:
                blocks.append({"type": "paragraph", "text": text})
            continue

        if not isinstance(child, Tag):
            continue

        tag_name = child.name

        # Skip headings — they're handled as section delimiters
        if tag_name in HEADING_TAGS:
            continue

        if tag_name in ("ul", "ol"):
            block = _extract_list(child)
            if block:
                blocks.append(block)
        elif tag_name == "table":
            block = _extract_table(child)
            if block:
                blocks.append(block)
        elif tag_name == "blockquote":
            text = _clean_text(child.get_text())
            if text:
                blocks.append({"type": "blockquote", "text": text})
        elif tag_name in ("p", "div", "span", "article", "section", "figcaption"):
            # For div/section, check if it contains sub-structure
            inner_lists = child.find_all(["ul", "ol"], recursive=False)
            inner_tables = child.find_all("table", recursive=False)

            if inner_lists or inner_tables:
                # Recurse into container-like elements
                blocks.extend(_extract_content_blocks(child))
            else:
                text = _clean_text(child.get_text())
                if text:
                    blocks.append({"type": "paragraph", "text": text})
        elif tag_name == "dl":
            # Definition list
            items = []
            for dt in child.find_all("dt"):
                dd = dt.find_next_sibling("dd")
                term = _clean_text(dt.get_text())
                definition = _clean_text(dd.get_text()) if dd else ""
                if term:
                    items.append(f"{term}: {definition}" if definition else term)
            if items:
                blocks.append({"type": "list", "list_type": "definition", "items": items})

    return blocks


def _find_main_content(soup: BeautifulSoup) -> Tag:
    """Find the main content area, stripping navigation/chrome."""
    # Try semantic elements first
    for selector in ["main", "article", '[role="main"]', "#content", ".content", "#main"]:
        el = soup.select_one(selector)
        if el:
            return el
    # Fallback to body
    return soup.body or soup


def extract_html(html_path: Path, url: str, source_id: str) -> dict:
    """Extract structured content from an HTML file.

    Returns a dict matching the content.json schema.
    """
    raw_html = html_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw_html, "html.parser")

    # Strip unwanted elements
    for tag_name in STRIP_TAGS:
        for el in soup.find_all(tag_name):
            el.decompose()

    # Extract title
    title = ""
    title_tag = soup.find("title")
    if title_tag:
        title = _clean_text(title_tag.get_text())
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = _clean_text(h1.get_text())

    # Find main content area
    main = _find_main_content(soup)

    # Build sections by finding ALL headings recursively (handles deeply nested DOMs)
    # Collect all headings in document order
    all_headings = main.find_all(list(HEADING_TAGS))

    sections = []
    block_counter = [0]  # mutable counter shared across calls

    def _extract_between(start_el, end_el, container) -> list[dict]:
        """Extract content blocks between two elements (or from start_el to end of container)."""
        blocks = []
        collecting = start_el is None  # If no start, collect from beginning

        for el in container.descendants:
            if not isinstance(el, Tag):
                continue
            if el is start_el:
                collecting = True
                continue
            if el is end_el:
                break

            if not collecting:
                continue

            # Skip headings — they're section delimiters
            if el.name in HEADING_TAGS:
                continue

            # Skip if this element is inside another element we'd process
            # (avoid double-counting nested content)
            parent = el.parent
            if parent and parent is not container and parent.name in ("ul", "ol", "table", "dl", "blockquote"):
                continue

            if el.name in ("ul", "ol"):
                block = _extract_list(el)
                if block:
                    block["block_index"] = block_counter[0]
                    block_counter[0] += 1
                    blocks.append(block)
            elif el.name == "table":
                block = _extract_table(el)
                if block:
                    block["block_index"] = block_counter[0]
                    block_counter[0] += 1
                    blocks.append(block)
            elif el.name == "blockquote":
                text = _clean_text(el.get_text())
                if text:
                    blocks.append({"type": "blockquote", "text": text, "block_index": block_counter[0]})
                    block_counter[0] += 1
            elif el.name == "p":
                text = _clean_text(el.get_text())
                if text:
                    blocks.append({"type": "paragraph", "text": text, "block_index": block_counter[0]})
                    block_counter[0] += 1
            elif el.name == "dl":
                items = []
                for dt in el.find_all("dt"):
                    dd = dt.find_next_sibling("dd")
                    term = _clean_text(dt.get_text())
                    definition = _clean_text(dd.get_text()) if dd else ""
                    if term:
                        items.append(f"{term}: {definition}" if definition else term)
                if items:
                    blocks.append({"type": "list", "list_type": "definition", "items": items, "block_index": block_counter[0]})
                    block_counter[0] += 1

        return blocks

    if all_headings:
        # Preamble: content before first heading
        preamble_blocks = _extract_between(None, all_headings[0], main)
        if preamble_blocks:
            sections.append({
                "heading": "(preamble)",
                "heading_level": 0,
                "content_blocks": preamble_blocks,
            })

        # Sections between consecutive headings
        for i, heading in enumerate(all_headings):
            next_heading = all_headings[i + 1] if i + 1 < len(all_headings) else None
            heading_text = _clean_text(heading.get_text())
            heading_lvl = _heading_level(heading.name)
            content_blocks = _extract_between(heading, next_heading, main)

            sections.append({
                "heading": heading_text,
                "heading_level": heading_lvl,
                "content_blocks": content_blocks,
            })
    else:
        # No headings found — treat entire content as one section
        all_blocks = _extract_between(None, None, main)
        sections.append({
            "heading": "(preamble)",
            "heading_level": 0,
            "content_blocks": all_blocks,
        })

    # Word count
    all_text = " ".join(
        block.get("text", " ".join(block.get("items", [])))
        for sec in sections
        for block in sec["content_blocks"]
    )
    word_count = len(all_text.split())

    logger.info(
        "Extracted %d sections, %d words from %s",
        len(sections), word_count, html_path.name,
    )

    return {
        "source_id": source_id,
        "source_url": url,
        "content_type": "text/html",
        "title": title,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "extractor": "html_extractor",
        "sections": sections,
        "metadata": {
            "page_count": None,
            "word_count": word_count,
        },
    }
