"""Download HTML/PDF sources with metadata tracking."""

import hashlib
import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

USER_AGENT = (
    "GenKM-Scraper/1.0 "
    "(NDIS Diabetes Companion; research use; +https://github.com)"
)
TIMEOUT = 30.0
MAX_RETRIES = 3


@dataclass
class DownloadResult:
    source_id: str
    url: str
    content_type: str
    file_path: str
    checksum: str
    timestamp: str
    http_status: int
    content_length: int


def source_id_for(url: str) -> str:
    """Generate a 16-char hex SOURCE_ID from the full URL."""
    return hashlib.sha256(url.encode()).hexdigest()[:16]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _filename_for_content_type(content_type: str) -> str:
    ct = content_type.lower().split(";")[0].strip()
    if "pdf" in ct:
        return "document.pdf"
    return "page.html"


def download(url: str, base_dir: Path, force: bool = False) -> DownloadResult:
    """Download a URL to base_dir/<source_id>/raw/.

    Returns DownloadResult with metadata.
    Skips download if raw file already exists unless force=True.
    """
    sid = source_id_for(url)
    raw_dir = base_dir / sid / "raw"
    meta_path = raw_dir / "download_meta.json"

    # Check for existing download
    if not force and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        existing = Path(meta.get("file_path", ""))
        if existing.exists():
            logger.info("Skipping %s (already downloaded as %s)", url, sid)
            return DownloadResult(**meta)

    raw_dir.mkdir(parents=True, exist_ok=True)

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with httpx.Client(
                follow_redirects=True,
                timeout=TIMEOUT,
                headers={"User-Agent": USER_AGENT},
            ) as client:
                resp = client.get(url)
                resp.raise_for_status()

            content_type = resp.headers.get("content-type", "application/octet-stream")
            filename = _filename_for_content_type(content_type)
            file_path = raw_dir / filename

            file_path.write_bytes(resp.content)

            checksum = _sha256_file(file_path)
            ts = datetime.now(timezone.utc).isoformat()

            result = DownloadResult(
                source_id=sid,
                url=url,
                content_type=content_type.split(";")[0].strip(),
                file_path=str(file_path),
                checksum=checksum,
                timestamp=ts,
                http_status=resp.status_code,
                content_length=len(resp.content),
            )

            meta_path.write_text(json.dumps(asdict(result), indent=2))
            logger.info("Downloaded %s -> %s (%d bytes)", url, sid, len(resp.content))
            return result

        except httpx.HTTPError as e:
            last_error = e
            logger.warning("Attempt %d/%d failed for %s: %s", attempt, MAX_RETRIES, url, e)

    raise RuntimeError(f"Failed to download {url} after {MAX_RETRIES} attempts: {last_error}")
