"""Shared utilities for extractors."""


def table_to_html(headers: list[str], rows: list[list[str]]) -> str:
    """Convert a table (headers + rows) to an HTML <table> string."""
    parts = ["<table>"]
    if headers:
        parts.append("  <thead>")
        parts.append("    <tr>")
        for h in headers:
            parts.append(f"      <th>{_esc(h)}</th>")
        parts.append("    </tr>")
        parts.append("  </thead>")
    if rows:
        parts.append("  <tbody>")
        for row in rows:
            parts.append("    <tr>")
            for cell in row:
                parts.append(f"      <td>{_esc(cell)}</td>")
            parts.append("    </tr>")
        parts.append("  </tbody>")
    parts.append("</table>")
    return "\n".join(parts)


def _esc(text: str) -> str:
    """Minimal HTML escaping."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
