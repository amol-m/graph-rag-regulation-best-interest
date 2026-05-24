"""
Stage 1 — Corpus Acquisition & Parsing
Graph RAG: Reg BI + FINRA 2111 Regulatory Cross-Reference System

Fetches, parses, and chunks five regulatory documents into structured
RegulatoryChunk objects with section IDs, metadata, and cross-reference signals
preserved — ready for Stage 2 entity extraction and Neo4j ingestion.

Dependencies:
    pip install requests beautifulsoup4 pymupdf langchain-text-splitters
"""

from __future__ import annotations

import re
import time
import json
import logging
import tempfile
from dataclasses import dataclass, field, asdict, fields as dc_fields
from pathlib import Path
from typing import Optional

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cross-platform temp directory — fixes the Windows /tmp bug
# ---------------------------------------------------------------------------
TMP = Path(tempfile.gettempdir())


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class RegulatoryChunk:
    """
    A single text unit ready for entity extraction and Neo4j ingestion.

    Every chunk carries its lineage (source doc, section ID, position) and
    regulatory metadata so that cross-references can be resolved at query time.
    """
    chunk_id: str               # unique: "{doc_id}_{seq:04d}"
    doc_id: str                 # e.g. "reg_bi", "finra_2111"
    doc_title: str
    section_id: str             # e.g. "240.15l-1(a)(2)", "2111.01"
    text: str
    seq: int                    # position within parent document
    source_url: str
    regulator: str              # "SEC" | "FINRA" | "SEC/FINRA"
    cfr_title: Optional[str] = None
    rule_number: Optional[str] = None
    product_type: Optional[str] = None
    is_footnote: bool = False
    is_definition: bool = False
    cross_refs: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.cross_refs = _extract_cross_refs(self.text)
        self.is_definition = bool(re.search(
            r'\b(means?|defined?\s+as|for\s+purposes?\s+of\s+this|the\s+term)\b',
            self.text, re.IGNORECASE
        ))


def _extract_cross_refs(text: str) -> list[str]:
    """Pull explicit rule/section citations from raw text."""
    patterns = [
        r'Rule\s+(\d{4}(?:\.\d+)?)',
        r'§\s*([\d\.]+[a-z]?(?:\([^)]+\))*)',
        r'(\d{1,2}\s+CFR\s+[\d\.]+)',
        r'Exchange\s+Act\s+(?:Rule\s+)?([\w\-]+)',
        r'Regulation\s+(BI|S-P|S-ID|SP)',
    ]
    refs = []
    for pat in patterns:
        refs.extend(re.findall(pat, text, re.IGNORECASE))
    return list(set(r.strip() for r in refs if r.strip()))


# ---------------------------------------------------------------------------
# Shared HTTP helpers
# ---------------------------------------------------------------------------

# Rotate between two realistic UA strings to reduce bot-detection hits
_USER_AGENTS = [
    (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    ),
]

def _headers(index: int = 0) -> dict:
    return {
        "User-Agent": _USER_AGENTS[index % len(_USER_AGENTS)],
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }


def _fetch_html(url: str, retries: int = 3, delay: float = 2.5) -> str:
    """
    Fetch a URL with retry logic and polite delays.
    Raises RuntimeError after all retries are exhausted.
    """
    for attempt in range(retries):
        try:
            resp = requests.get(
                url,
                headers=_headers(attempt),
                timeout=30,
                allow_redirects=True,
            )
            resp.raise_for_status()
            time.sleep(delay)
            return resp.text
        except requests.RequestException as exc:
            log.warning("Attempt %d/%d failed for %s: %s", attempt + 1, retries, url, exc)
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 2))   # back-off: 5s, 7.5s
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts")


def _split_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Word-count-based chunking with overlap (1 word ≈ 1.3 tokens)."""
    words = text.split()
    target = max(1, int(chunk_size / 1.3))
    step   = max(1, target - int(overlap / 1.3))
    chunks = []
    for i in range(0, len(words), step):
        chunk = " ".join(words[i: i + target]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# Document 1 — Reg BI rule text  (eCFR HTML)
# ---------------------------------------------------------------------------

REG_BI_URL = (
    "https://www.ecfr.gov/current/title-17/chapter-II/part-240/section-240.15l-1"
)

def fetch_reg_bi() -> list[RegulatoryChunk]:
    log.info("Fetching Reg BI from eCFR …")
    html   = _fetch_html(REG_BI_URL)
    soup   = BeautifulSoup(html, "html.parser")
    chunks: list[RegulatoryChunk] = []
    seq    = 0
    current_section = "240.15l-1"

    content = soup.find("main") or soup.find("body")
    for tag in content.find_all(["h2", "h3", "h4", "p", "li"]):
        if tag.name in ("h2", "h3", "h4"):
            current_section = f"240.15l-1_{tag.get_text(strip=True)[:40]}"
            continue
        text = tag.get_text(separator=" ", strip=True)
        if len(text) < 60:
            continue
        for sub in _split_into_chunks(text):
            chunks.append(RegulatoryChunk(
                chunk_id=f"reg_bi_{seq:04d}",
                doc_id="reg_bi",
                doc_title="Regulation Best Interest (Reg BI)",
                section_id=current_section,
                text=sub, seq=seq,
                source_url=REG_BI_URL,
                regulator="SEC",
                cfr_title="17 CFR 240",
                rule_number="15l-1",
            ))
            seq += 1

    log.info("Reg BI: %d chunks", len(chunks))
    return chunks


# ---------------------------------------------------------------------------
# Document 2 — SEC Adopting Release PDF (770 pages)
# ---------------------------------------------------------------------------

SEC_RELEASE_URL   = "https://www.sec.gov/rules/final/2019/34-86031.pdf"
SEC_RELEASE_LOCAL = TMP / "34-86031.pdf"   # ← cross-platform fix


def fetch_sec_adopting_release() -> list[RegulatoryChunk]:
    """Download the adopting release PDF and parse with PyMuPDF (fitz)."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        log.error("PyMuPDF not installed. Run: pip install pymupdf")
        return []

    if not SEC_RELEASE_LOCAL.exists():
        log.info("Downloading SEC adopting release PDF (~25 MB) …")
        resp = requests.get(
            SEC_RELEASE_URL,
            headers=_headers(),
            timeout=120,
            stream=True,
        )
        resp.raise_for_status()
        with open(SEC_RELEASE_LOCAL, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=8192):
                fh.write(chunk)
        log.info("PDF saved → %s", SEC_RELEASE_LOCAL)
    else:
        log.info("Using cached PDF at %s", SEC_RELEASE_LOCAL)

    doc    = fitz.open(str(SEC_RELEASE_LOCAL))
    chunks: list[RegulatoryChunk] = []
    seq    = 0

    for page_num, page in enumerate(doc):
        page_height = page.rect.height
        for block in page.get_text("blocks"):
            x0, y0, x1, y1, text, _, block_type = block
            if block_type != 0:
                continue
            text = text.strip()
            if len(text) < 60:
                continue
            is_footnote  = y0 > (page_height * 0.85)
            section_id   = _detect_pdf_section(text, page_num)
            for sub in _split_into_chunks(text, chunk_size=500, overlap=50):
                chunks.append(RegulatoryChunk(
                    chunk_id=f"sec_release_{seq:04d}",
                    doc_id="sec_adopting_release",
                    doc_title="SEC Reg BI Adopting Release (34-86031)",
                    section_id=section_id,
                    text=sub, seq=seq,
                    source_url=SEC_RELEASE_URL,
                    regulator="SEC",
                    cfr_title="17 CFR 240",
                    rule_number="15l-1",
                    is_footnote=is_footnote,
                ))
                seq += 1

    doc.close()
    log.info(
        "SEC adopting release: %d chunks (%d footnotes)",
        len(chunks), sum(1 for c in chunks if c.is_footnote),
    )
    return chunks


def _detect_pdf_section(text: str, page_num: int) -> str:
    m = re.match(r'^([IVXLC]+\.|[A-Z]\.)\s+(.{5,50})', text)
    if m:
        return m.group(0)[:50].replace(" ", "_")
    return f"page_{page_num + 1}"


# ---------------------------------------------------------------------------
# FINRA scraping strategy
#
# FINRA's rulebook HTML pages (finra.org/rules-guidance/rulebooks/finra-rules/…)
# require a JS-rendered browser session — simple requests return a 403/404.
#
# Two reliable fallback sources used instead:
#   A) FINRA's own FAQ / key-topics pages  →  plain HTML, scraper-friendly
#   B) FINRA-hosted PDF notices on SEC.gov →  authoritative, no bot-blocking
#
# For a production system with Selenium/Playwright available, swap in
# _fetch_finra_rulebook_browser() below.
# ---------------------------------------------------------------------------

# --- 2111: FAQ page (plain HTML, publicly accessible) ---------------------

FINRA_2111_FAQ_URL  = "https://www.finra.org/rules-guidance/key-topics/suitability/faq"
FINRA_2111_PAGE_URL = "https://www.finra.org/rules-guidance/key-topics/suitability"

# Full rule text available as plain text via FINRA's inline notice PDF
FINRA_2111_PDF_URL = (
    "https://www.finra.org/sites/default/files/NoticeDocument/p120949.pdf"
)

def fetch_finra_2111() -> list[RegulatoryChunk]:
    """
    Fetch FINRA Rule 2111 content from two complementary sources:
      1. The suitability key-topics page  (rule summary + context)
      2. The suitability FAQ page         (authoritative Q&A on 3 obligations)
    Both are plain-HTML pages that don't require JS rendering.
    """
    log.info("Fetching FINRA 2111 content …")
    all_chunks: list[RegulatoryChunk] = []

    sources = [
        (FINRA_2111_PAGE_URL, "finra_2111_summary",  "FINRA Rule 2111 — Suitability (Overview)"),
        (FINRA_2111_FAQ_URL,  "finra_2111_faq",      "FINRA Rule 2111 — Suitability FAQ"),
    ]

    for url, doc_id, title in sources:
        try:
            html = _fetch_html(url)
        except RuntimeError as exc:
            log.warning("Skipping %s: %s", url, exc)
            continue

        soup = BeautifulSoup(html, "html.parser")
        # Remove nav / footer noise
        for tag in soup.find_all(["nav", "footer", "header", "script", "style"]):
            tag.decompose()

        content = soup.find("main") or soup.find("article") or soup.find("body")
        seq     = len(all_chunks)
        current_section = f"{doc_id}_intro"

        for tag in content.find_all(["h2", "h3", "h4", "p", "li"]):
            if tag.name in ("h2", "h3", "h4"):
                current_section = f"2111_{tag.get_text(strip=True)[:40].replace(' ','_')}"
                continue
            text = tag.get_text(separator=" ", strip=True)
            if len(text) < 60:
                continue
            for sub in _split_into_chunks(text):
                all_chunks.append(RegulatoryChunk(
                    chunk_id=f"{doc_id}_{seq:04d}",
                    doc_id=doc_id,
                    doc_title=title,
                    section_id=current_section,
                    text=sub, seq=seq,
                    source_url=url,
                    regulator="FINRA",
                    rule_number="2111",
                ))
                seq += 1

    log.info("FINRA 2111: %d chunks", len(all_chunks))
    return all_chunks


# --- 2330: FINRA notice PDF (SEC-hosted, no bot-blocking) -----------------

FINRA_2330_PDF_URL   = "https://www.finra.org/sites/default/files/NoticeDocument/p120756.pdf"
FINRA_2330_PAGE_URL  = "https://www.finra.org/rules-guidance/key-topics/variable-annuities"
FINRA_2330_LOCAL     = TMP / "finra_2330_notice.pdf"   # ← cross-platform fix


def fetch_finra_2330() -> list[RegulatoryChunk]:
    """
    Fetch FINRA Rule 2330 from two sources:
      1. The variable-annuities key-topics page (plain HTML)
      2. FINRA Regulatory Notice 10-05 PDF (contains full Rule 2330 text)
    """
    log.info("Fetching FINRA 2330 content …")
    all_chunks: list[RegulatoryChunk] = []

    # Source A: key-topics HTML page
    try:
        html   = _fetch_html(FINRA_2330_PAGE_URL)
        soup   = BeautifulSoup(html, "html.parser")
        for tag in soup.find_all(["nav", "footer", "header", "script", "style"]):
            tag.decompose()
        content = soup.find("main") or soup.find("body")
        seq     = 0
        current_section = "2330_overview"

        for tag in content.find_all(["h2", "h3", "h4", "p", "li"]):
            if tag.name in ("h2", "h3", "h4"):
                current_section = f"2330_{tag.get_text(strip=True)[:40].replace(' ','_')}"
                continue
            text = tag.get_text(separator=" ", strip=True)
            if len(text) < 60:
                continue
            for sub in _split_into_chunks(text):
                c = RegulatoryChunk(
                    chunk_id=f"finra_2330_{seq:04d}",
                    doc_id="finra_2330",
                    doc_title="FINRA Rule 2330 — Variable Annuities",
                    section_id=current_section,
                    text=sub, seq=seq,
                    source_url=FINRA_2330_PAGE_URL,
                    regulator="FINRA",
                    rule_number="2330",
                    product_type="variable_annuity",
                )
                all_chunks.append(c)
                seq += 1
        log.info("FINRA 2330 HTML page: %d chunks", seq)
    except RuntimeError as exc:
        log.warning("FINRA 2330 HTML page failed: %s", exc)

    # Source B: Regulatory Notice PDF (contains full rule text in Attachment A)
    try:
        import fitz
        if not FINRA_2330_LOCAL.exists():
            log.info("Downloading FINRA 2330 notice PDF …")
            resp = requests.get(
                FINRA_2330_PDF_URL, headers=_headers(),
                timeout=60, stream=True,
            )
            resp.raise_for_status()
            with open(FINRA_2330_LOCAL, "wb") as fh:
                for chunk in resp.iter_content(8192):
                    fh.write(chunk)
        pdf_doc = fitz.open(str(FINRA_2330_LOCAL))
        seq     = len(all_chunks)
        for page_num, page in enumerate(pdf_doc):
            for block in page.get_text("blocks"):
                _, _, _, _, text, _, block_type = block
                if block_type != 0:
                    continue
                text = text.strip()
                if len(text) < 60:
                    continue
                for sub in _split_into_chunks(text):
                    all_chunks.append(RegulatoryChunk(
                        chunk_id=f"finra_2330_pdf_{seq:04d}",
                        doc_id="finra_2330_pdf",
                        doc_title="FINRA Rule 2330 — Regulatory Notice 10-05 (Full Text)",
                        section_id=f"2330_page_{page_num+1}",
                        text=sub, seq=seq,
                        source_url=FINRA_2330_PDF_URL,
                        regulator="FINRA",
                        rule_number="2330",
                        product_type="variable_annuity",
                    ))
                    seq += 1
        pdf_doc.close()
        log.info("FINRA 2330 PDF: %d chunks total", len(all_chunks))
    except ImportError:
        log.warning("PyMuPDF not installed — skipping 2330 PDF. pip install pymupdf")
    except Exception as exc:
        log.warning("FINRA 2330 PDF failed: %s", exc)

    return all_chunks


# ---------------------------------------------------------------------------
# Document 5 — Form CRS rules  (eCFR HTML)
# ---------------------------------------------------------------------------

FORM_CRS_URL = (
    "https://www.ecfr.gov/current/title-17/chapter-II/part-240/section-240.17a-14"
)

def fetch_form_crs() -> list[RegulatoryChunk]:
    log.info("Fetching Form CRS rules from eCFR …")
    html    = _fetch_html(FORM_CRS_URL)
    soup    = BeautifulSoup(html, "html.parser")
    content = soup.find("main") or soup.find("body")
    chunks: list[RegulatoryChunk] = []
    seq     = 0
    current_section = "240.17a-14"

    for tag in content.find_all(["h2", "h3", "h4", "p"]):
        if tag.name in ("h2", "h3", "h4"):
            current_section = f"240.17a-14_{tag.get_text(strip=True)[:40]}"
            continue
        text = tag.get_text(separator=" ", strip=True)
        if len(text) < 60:
            continue
        for sub in _split_into_chunks(text):
            chunks.append(RegulatoryChunk(
                chunk_id=f"form_crs_{seq:04d}",
                doc_id="form_crs",
                doc_title="Form CRS — Relationship Summary Rules",
                section_id=current_section,
                text=sub, seq=seq,
                source_url=FORM_CRS_URL,
                regulator="SEC",
                cfr_title="17 CFR 240",
                rule_number="17a-14",
            ))
            seq += 1

    log.info("Form CRS: %d chunks", len(chunks))
    return chunks


# ---------------------------------------------------------------------------
# Corpus validation
# ---------------------------------------------------------------------------

def validate_corpus(chunks: list[RegulatoryChunk]) -> dict:
    from collections import Counter
    return {
        "total_chunks":             len(chunks),
        "by_doc":                   dict(Counter(c.doc_id for c in chunks)),
        "definition_chunks":        sum(1 for c in chunks if c.is_definition),
        "footnote_chunks":          sum(1 for c in chunks if c.is_footnote),
        "chunks_with_cross_refs":   sum(1 for c in chunks if c.cross_refs),
        "unique_cross_refs":        len({r for c in chunks for r in c.cross_refs}),
        "avg_chunk_words":          (
            sum(len(c.text.split()) for c in chunks) / max(len(chunks), 1)
        ),
        "empty_chunks":             sum(1 for c in chunks if not c.text.strip()),
    }


def print_validation(stats: dict) -> None:
    print("\n" + "=" * 55)
    print("  CORPUS VALIDATION REPORT")
    print("=" * 55)
    print(f"  Total chunks           : {stats['total_chunks']}")
    print(f"  Avg chunk word count   : {stats['avg_chunk_words']:.0f}")
    print(f"  Chunks with cross-refs : {stats['chunks_with_cross_refs']}")
    print(f"  Unique cross-refs      : {stats['unique_cross_refs']}")
    print(f"  Definition chunks      : {stats['definition_chunks']}")
    print(f"  Footnote chunks        : {stats['footnote_chunks']}")
    print(f"  Empty chunks           : {stats['empty_chunks']}")
    print("\n  Breakdown by document:")
    for doc_id, count in sorted(stats["by_doc"].items()):
        print(f"    {doc_id:<35} {count:>4} chunks")
    print("=" * 55 + "\n")


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def save_corpus(chunks: list[RegulatoryChunk], path: Optional[str] = None) -> Path:
    out = Path(path) if path else (TMP / "reg_bi_corpus.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump([asdict(c) for c in chunks], fh, indent=2, ensure_ascii=False)
    log.info("Corpus saved → %s  (%d chunks)", out, len(chunks))
    return out


def load_corpus(path: Optional[str] = None) -> list[RegulatoryChunk]:
    src = Path(path) if path else (TMP / "reg_bi_corpus.json")
    with open(src, encoding="utf-8") as fh:
        data = json.load(fh)
    valid = {f.name for f in dc_fields(RegulatoryChunk)}
    return [RegulatoryChunk(**{k: v for k, v in d.items() if k in valid}) for d in data]


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def build_corpus(skip_pdf: bool = False) -> list[RegulatoryChunk]:
    """
    Fetch and parse all five regulatory documents.

    Args:
        skip_pdf: Skip the 770-page SEC adopting release PDF during dev
                  (saves ~2 min). Re-enable for production indexing.
    """
    all_chunks: list[RegulatoryChunk] = []

    fetchers = [
        ("Reg BI",       fetch_reg_bi),
        ("Form CRS",     fetch_form_crs),
        ("FINRA 2111",   fetch_finra_2111),
        ("FINRA 2330",   fetch_finra_2330),
    ]

    for name, fn in fetchers:
        try:
            chunks = fn()
            all_chunks.extend(chunks)
        except Exception as exc:
            log.error("Failed to fetch %s: %s", name, exc)

    if not skip_pdf:
        try:
            all_chunks.extend(fetch_sec_adopting_release())
        except Exception as exc:
            log.error("Failed to fetch SEC adopting release: %s", exc)
    else:
        log.info("Skipping SEC PDF (--skip-pdf)")

    stats = validate_corpus(all_chunks)
    print_validation(stats)
    return all_chunks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 1 — Corpus Acquisition")
    parser.add_argument(
        "--skip-pdf", action="store_true",
        help="Skip the 770-page SEC adopting release PDF (faster dev iteration)",
    )
    parser.add_argument(
        "--output", default=None,
        help=f"Output JSON path (default: {TMP / 'reg_bi_corpus.json'})",
    )
    args = parser.parse_args()

    corpus   = build_corpus(skip_pdf=args.skip_pdf)
    out_path = save_corpus(corpus, path=args.output)
    log.info("Stage 1 complete. Corpus at: %s", out_path)
    log.info("Next: python stage2_graph_schema.py --corpus %s", out_path)
