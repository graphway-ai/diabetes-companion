"""Extract structured content from PDF documents with layout metadata."""

import logging
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

from . import table_to_html

logger = logging.getLogger(__name__)

# Bullet/number patterns for list detection
LIST_BULLET_RE = re.compile(r"^[\u2022\u2023\u25E6\u2043\u2219\-\*\>]\s+")
LIST_NUMBER_RE = re.compile(r"^(\d+[\.\)]\s+|[a-zA-Z][\.\)]\s+|[ivxIVX]+[\.\)]\s+)")


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _classify_font_sizes(blocks_with_fonts: list[dict]) -> dict[str, str]:
    """Determine heading vs body based on font size distribution.

    Returns a mapping of font_size -> role ('title' | 'heading' | 'body').
    """
    size_counts = Counter()
    for b in blocks_with_fonts:
        if b["text"].strip():
            size_counts[b["font_size"]] += len(b["text"])

    if not size_counts:
        return {}

    # Most common size (by character count) is body text
    body_size = size_counts.most_common(1)[0][0]

    roles = {}
    sorted_sizes = sorted(size_counts.keys(), reverse=True)
    for size in sorted_sizes:
        if size > body_size * 1.4:
            roles[size] = "title"
        elif size > body_size * 1.15:
            roles[size] = "heading"
        else:
            roles[size] = "body"

    # Ensure at most one title size (the largest)
    title_sizes = [s for s, r in roles.items() if r == "title"]
    if len(title_sizes) > 1:
        max_title = max(title_sizes)
        for s in title_sizes:
            if s != max_title:
                roles[s] = "heading"

    return roles


def _extract_blocks_from_page(page: pymupdf.Page) -> list[dict]:
    """Extract text blocks with font metadata from a page.

    Detects multi-column lines (lines sharing the same y-coordinate within a block)
    and marks the block as a table row candidate with separated columns.
    """
    blocks = []
    text_dict = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)

    for block in text_dict.get("blocks", []):
        if block["type"] != 0:  # text blocks only
            continue

        block_text_parts = []
        font_sizes = []
        lines = block.get("lines", [])

        # Group lines by y-coordinate (within tolerance) to detect columns
        y_groups: dict[int, list[dict]] = {}
        for line in lines:
            y_key = round(line["bbox"][1])  # top-y rounded to int
            y_groups.setdefault(y_key, []).append(line)

        # A block is a "table row" if it has lines at the same y (multiple columns)
        has_columns = any(len(group) > 1 for group in y_groups.values())

        if has_columns:
            # Extract as column cells: sort each y-group by x, collect cell texts
            cells = []
            for y_key in sorted(y_groups.keys()):
                group = sorted(y_groups[y_key], key=lambda l: l["bbox"][0])
                for line in group:
                    cell_text = "".join(s["text"] for s in line["spans"]).strip()
                    if cell_text:
                        cells.append(cell_text)
                        for span in line["spans"]:
                            font_sizes.append((span["size"], len(span["text"])))
            text = "\t".join(cells)  # tab-separated columns
        else:
            for line in lines:
                line_text = ""
                for span in line.get("spans", []):
                    line_text += span["text"]
                    font_sizes.append((span["size"], len(span["text"])))
                block_text_parts.append(line_text)
            text = "\n".join(block_text_parts)

        if not text.strip():
            continue

        # Dominant font size (weighted by character count)
        if font_sizes:
            size_weights = Counter()
            for size, count in font_sizes:
                size_weights[round(size, 1)] += count
            dominant_size = size_weights.most_common(1)[0][0]
        else:
            dominant_size = 0

        blocks.append({
            "text": text,
            "font_size": dominant_size,
            "bbox": block["bbox"],
            "is_table_row": has_columns,
        })

    return blocks


def _detect_list_items(text: str) -> list[str] | None:
    """If text looks like a list, return the items. Otherwise None."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) < 2:
        return None

    bullet_count = sum(1 for ln in lines if LIST_BULLET_RE.match(ln))
    number_count = sum(1 for ln in lines if LIST_NUMBER_RE.match(ln))

    if bullet_count >= len(lines) * 0.6:
        return [LIST_BULLET_RE.sub("", ln).strip() for ln in lines if LIST_BULLET_RE.match(ln)]
    if number_count >= len(lines) * 0.6:
        return [LIST_NUMBER_RE.sub("", ln).strip() for ln in lines if LIST_NUMBER_RE.match(ln)]
    return None


def _is_bullet_line(text: str) -> bool:
    """Check if a single line of text starts with a bullet or number prefix."""
    stripped = text.strip()
    return bool(LIST_BULLET_RE.match(stripped) or LIST_NUMBER_RE.match(stripped))


def _strip_bullet(text: str) -> str:
    """Remove bullet/number prefix from a line."""
    stripped = text.strip()
    m = LIST_BULLET_RE.match(stripped)
    if m:
        return stripped[m.end():].strip()
    m = LIST_NUMBER_RE.match(stripped)
    if m:
        return stripped[m.end():].strip()
    return stripped


def _merge_consecutive_bullets(blocks: list[dict]) -> list[dict]:
    """Merge runs of consecutive single-line bullet paragraphs into list blocks.

    PyMuPDF often extracts each bullet point as a separate text block,
    so _detect_list_items (which needs 2+ lines) never fires. This
    post-processing step detects runs of adjacent paragraph blocks whose
    text starts with a bullet/number prefix and collapses them into a
    single list block.
    """
    if not blocks:
        return blocks

    merged = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        # Only merge paragraph blocks that look like a bullet line
        if b.get("type") == "paragraph" and _is_bullet_line(b.get("text", "")):
            # Start collecting a run of bullet paragraphs
            run = [b]
            j = i + 1
            while j < len(blocks):
                nb = blocks[j]
                if nb.get("type") == "paragraph" and _is_bullet_line(nb.get("text", "")):
                    run.append(nb)
                    j += 1
                else:
                    break
            if len(run) >= 2:
                # Merge into a list block
                first_text = run[0]["text"].strip()
                is_numbered = bool(LIST_NUMBER_RE.match(first_text))
                items = [_strip_bullet(r["text"]) for r in run]
                merged.append({
                    "type": "list",
                    "list_type": "ordered" if is_numbered else "unordered",
                    "items": items,
                    "page": run[0].get("page"),
                    "block_index": run[0].get("block_index"),
                })
                i = j
            else:
                # Single bullet line — keep as paragraph
                merged.append(b)
                i += 1
        else:
            merged.append(b)
            i += 1

    return merged


def _extract_tables_from_page(page: pymupdf.Page) -> list[dict]:
    """Extract tables from a page using PyMuPDF's built-in table finder."""
    tables = []
    try:
        found = page.find_tables()
        for table in found:
            extracted = table.extract()
            if not extracted or len(extracted) < 2:
                continue
            headers = [_clean_text(c or "") for c in extracted[0]]
            rows = []
            for row in extracted[1:]:
                rows.append([_clean_text(c or "") for c in row])
            if headers or rows:
                tables.append({
                    "type": "table",
                    "headers": headers,
                    "rows": rows,
                    "html": table_to_html(headers, rows),
                })
    except Exception as e:
        logger.debug("Table extraction failed on page: %s", e)
    return tables


def extract_pdf(pdf_path: Path, url: str, source_id: str) -> dict:
    """Extract structured content from a PDF file.

    Returns a dict matching the content.json schema.
    """
    doc = pymupdf.open(str(pdf_path))
    page_count = len(doc)

    # First pass: collect all blocks with font info for size classification
    all_blocks = []
    for page_num in range(page_count):
        page = doc[page_num]
        blocks = _extract_blocks_from_page(page)
        for b in blocks:
            b["page"] = page_num + 1
        all_blocks.extend(blocks)

    font_roles = _classify_font_sizes(all_blocks)

    # Merge horizontally-adjacent blocks at the same y into table rows.
    # This catches borderless table headers that are separate blocks.
    merged_blocks = []
    i = 0
    while i < len(all_blocks):
        b = all_blocks[i]
        # Find blocks on the same page with overlapping y-ranges (within 3pt tolerance)
        group = [b]
        j = i + 1
        while j < len(all_blocks):
            nb = all_blocks[j]
            if nb["page"] != b["page"]:
                break
            # Check if vertically aligned (overlapping y-ranges)
            b_top, b_bot = b["bbox"][1], b["bbox"][3]
            nb_top, nb_bot = nb["bbox"][1], nb["bbox"][3]
            y_overlap = min(b_bot, nb_bot) - max(b_top, nb_top)
            min_height = min(b_bot - b_top, nb_bot - nb_top)
            if min_height > 0 and y_overlap / min_height > 0.5:
                group.append(nb)
                j += 1
            else:
                break

        if len(group) > 1:
            # Sort by x position and merge into a tab-separated row
            group.sort(key=lambda g: g["bbox"][0])
            cells = []
            for g in group:
                cell_text = _clean_text(g["text"])
                if cell_text:
                    cells.append(cell_text)
            if cells:
                merged_blocks.append({
                    "text": "\t".join(cells),
                    "font_size": group[0]["font_size"],
                    "bbox": (group[0]["bbox"][0], group[0]["bbox"][1],
                             group[-1]["bbox"][2], group[-1]["bbox"][3]),
                    "page": b["page"],
                    "is_table_row": True,
                })
            i = j
        else:
            merged_blocks.append(b)
            i += 1

    all_blocks = merged_blocks

    # Second pass: build sections
    title = ""
    sections = []
    current_heading = None
    current_level = 0
    current_blocks = []
    block_index = 0

    for b in all_blocks:
        role = font_roles.get(b["font_size"], "body")
        text = _clean_text(b["text"])
        if not text:
            continue

        if role == "title" and not title:
            title = text
            # Also treat as a section heading
            if current_heading is not None or current_blocks:
                sections.append({
                    "heading": current_heading or "(preamble)",
                    "heading_level": current_level,
                    "content_blocks": current_blocks,
                })
            current_heading = text
            current_level = 1
            current_blocks = []

        elif role == "heading":
            # Flush previous section
            if current_heading is not None or current_blocks:
                sections.append({
                    "heading": current_heading or "(preamble)",
                    "heading_level": current_level,
                    "content_blocks": current_blocks,
                })
            current_heading = text
            current_level = 2
            current_blocks = []

        else:
            # Check if this is a borderless table row (multi-column block)
            if b.get("is_table_row") and "\t" in b["text"]:
                cells = [c.strip() for c in b["text"].split("\t")]
                prev_table = (current_blocks[-1]
                              if current_blocks and current_blocks[-1]["type"] == "table"
                              else None)
                if prev_table:
                    n_hdr = len(prev_table["headers"])
                    n_cells = len(cells)
                    if n_cells == n_hdr:
                        prev_table["rows"].append(cells)
                    elif n_cells > n_hdr and not prev_table["rows"]:
                        # Data row has more columns than header — pad headers with ""
                        prev_table["headers"] = [""] * (n_cells - n_hdr) + prev_table["headers"]
                        prev_table["rows"].append(cells)
                    else:
                        # Column count mismatch — start new table
                        current_blocks.append({
                            "type": "table",
                            "headers": cells,
                            "rows": [],
                            "page": b["page"],
                            "block_index": block_index,
                        })
                else:
                    # Start a new table — first row becomes headers
                    current_blocks.append({
                        "type": "table",
                        "headers": cells,
                        "rows": [],
                        "page": b["page"],
                        "block_index": block_index,
                    })
                block_index += 1
                continue

            # Body text — check for lists
            list_items = _detect_list_items(b["text"])
            if list_items:
                is_numbered = bool(LIST_NUMBER_RE.match(b["text"].strip().split("\n")[0]))
                current_blocks.append({
                    "type": "list",
                    "list_type": "ordered" if is_numbered else "unordered",
                    "items": list_items,
                    "page": b["page"],
                    "block_index": block_index,
                })
            else:
                current_blocks.append({
                    "type": "paragraph",
                    "text": text,
                    "page": b["page"],
                    "block_index": block_index,
                })
            block_index += 1

    # Flush last section
    if current_heading is not None or current_blocks:
        sections.append({
            "heading": current_heading or "(preamble)",
            "heading_level": current_level,
            "content_blocks": current_blocks,
        })

    # Merge consecutive bullet paragraphs into list blocks
    for sec in sections:
        sec["content_blocks"] = _merge_consecutive_bullets(sec["content_blocks"])

    # Extract tables per page and append to the nearest section
    for page_num in range(page_count):
        page = doc[page_num]
        tables = _extract_tables_from_page(page)
        for table in tables:
            table["page"] = page_num + 1
            table["block_index"] = block_index
            block_index += 1
        if tables and sections:
            sections[-1]["content_blocks"].extend(tables)

    doc.close()

    # Generate HTML for borderless tables (built incrementally, so html wasn't set at creation)
    for sec in sections:
        for block in sec["content_blocks"]:
            if block["type"] == "table" and "html" not in block:
                block["html"] = table_to_html(block["headers"], block["rows"])

    # Word count
    word_count = sum(
        len(block.get("text", "").split()) + sum(len(i.split()) for i in block.get("items", []))
        for sec in sections
        for block in sec["content_blocks"]
    )

    logger.info(
        "Extracted %d sections, %d words, %d pages from %s",
        len(sections), word_count, page_count, pdf_path.name,
    )

    return {
        "source_id": source_id,
        "source_url": url,
        "content_type": "application/pdf",
        "title": title,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "extractor": "pdf_extractor",
        "sections": sections,
        "metadata": {
            "page_count": page_count,
            "word_count": word_count,
        },
    }
