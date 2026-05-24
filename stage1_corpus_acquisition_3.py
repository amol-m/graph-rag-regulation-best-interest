"""
Stage 1 — Corpus Acquisition & Parsing
Graph RAG: Reg BI + FINRA 2111 Regulatory Cross-Reference System

Parses five locally-downloaded regulatory documents into structured
RegulatoryChunk objects ready for Stage 2 entity extraction + Neo4j ingestion.

Expected files in --downloads-dir (default: ./downloads/):
  34-86031.pdf              SEC Reg BI Adopting Release
  reg_bi_rule_text.html     17 CFR 240.15l-1 (eCFR Save-As)
  form_crs_rule.html        17 CFR 240.17a-14 (eCFR Save-As)
  finra_2111.pdf            FINRA Rule 2111 Suitability
  finra_2330.pdf            FINRA Rule 2330 Variable Annuities

Dependencies:
    pip install beautifulsoup4 pymupdf
"""

from __future__ import annotations

import re
import json
import logging
import tempfile
from dataclasses import dataclass, field, asdict, fields as dc_fields
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

TMP              = Path(tempfile.gettempdir())
DEFAULT_DOWNLOADS = Path("downloads")

# ─────────────────────────────────────────────────────────────────────────────
# Filename map  →  actual files on disk (edit here if you rename anything)
# ─────────────────────────────────────────────────────────────────────────────
FILE_MAP = {
    "reg_bi_adopting_release": "reg_bi_adopting_release.pdf",
    "reg_bi_rule_text":        "reg_bi_rule_text.html",
    "form_crs":                "form_crs_rule.html",
    "finra_2111":              "finra_2111.pdf",
    "finra_2330":              "finra_2330.pdf",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RegulatoryChunk:
    """
    A single text unit carrying full lineage for Neo4j ingestion.
    cross_refs and is_definition are auto-populated in __post_init__.
    """
    chunk_id:    str
    doc_id:      str
    doc_title:   str
    section_id:  str
    text:        str
    seq:         int
    source_url:  str
    regulator:   str
    cfr_title:   Optional[str] = None
    rule_number: Optional[str] = None
    product_type:Optional[str] = None
    is_footnote: bool = False
    is_definition:bool = False
    cross_refs:  list[str] = field(default_factory=list)

    def __post_init__(self):
        self.cross_refs    = _extract_cross_refs(self.text)
        self.is_definition = bool(re.search(
            r'\b(means?|defined?\s+as|for\s+purposes?\s+of\s+this|the\s+term)\b',
            self.text, re.IGNORECASE,
        ))


def _extract_cross_refs(text: str) -> list[str]:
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
    return list({r.strip() for r in refs if r.strip()})


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _split_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Word-count chunking with overlap  (1 word ≈ 1.3 tokens)."""
    words  = text.split()
    target = max(1, int(chunk_size / 1.3))
    step   = max(1, target - int(overlap / 1.3))
    return [
        " ".join(words[i: i + target]).strip()
        for i in range(0, len(words), step)
        if " ".join(words[i: i + target]).strip()
    ]


def _resolve(dl: Path, key: str) -> Path:
    """Return the full path for a document key, using FILE_MAP."""
    return dl / FILE_MAP[key]


def _check_file(path: Path, label: str) -> bool:
    if not path.exists():
        log.error("Missing %-40s → %s", label, path)
        return False
    log.info("Found  %-40s  (%.0f KB)", label, path.stat().st_size / 1024)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# PDF parser  (PyMuPDF / fitz)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_pdf(
    path: Path,
    doc_id: str,
    doc_title: str,
    source_url: str,
    regulator: str,
    cfr_title:   Optional[str] = None,
    rule_number: Optional[str] = None,
    product_type:Optional[str] = None,
    start_seq: int = 0,
) -> list[RegulatoryChunk]:

    try:
        import fitz
    except ImportError:
        log.error("PyMuPDF not installed — run: pip install pymupdf")
        return []

    if not path.exists():
        log.error("File not found: %s", path)
        return []

    doc    = fitz.open(str(path))
    chunks: list[RegulatoryChunk] = []
    seq    = start_seq

    for page_num, page in enumerate(doc):
        page_height = page.rect.height
        for block in page.get_text("blocks"):
            _, y0, _, _, text, _, block_type = block
            if block_type != 0:
                continue
            text = text.strip()
            if len(text) < 60:
                continue
            is_fn      = y0 > (page_height * 0.85)
            section_id = _detect_pdf_section(text, page_num)

            for sub in _split_into_chunks(text):
                chunks.append(RegulatoryChunk(
                    chunk_id    = f"{doc_id}_{seq:04d}",
                    doc_id      = doc_id,
                    doc_title   = doc_title,
                    section_id  = section_id,
                    text        = sub,
                    seq         = seq,
                    source_url  = source_url,
                    regulator   = regulator,
                    cfr_title   = cfr_title,
                    rule_number = rule_number,
                    product_type= product_type,
                    is_footnote = is_fn,
                ))
                seq += 1

    doc.close()
    log.info("%-45s %4d chunks  (%d footnotes)",
             doc_title[:45], len(chunks),
             sum(1 for c in chunks if c.is_footnote))
    return chunks


def _detect_pdf_section(text: str, page_num: int) -> str:
    m = re.match(r'^([IVXLC]+\.|[A-Z]\.)\s+(.{5,50})', text)
    return m.group(0)[:50].replace(" ", "_") if m else f"page_{page_num + 1}"


# ─────────────────────────────────────────────────────────────────────────────
# HTML parser  (BeautifulSoup)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_html(
    path: Path,
    doc_id: str,
    doc_title: str,
    source_url: str,
    regulator: str,
    cfr_title:   Optional[str] = None,
    rule_number: Optional[str] = None,
    product_type:Optional[str] = None,
    start_seq: int = 0,
) -> list[RegulatoryChunk]:

    try:
        from bs4 import BeautifulSoup
    except ImportError:
        log.error("BeautifulSoup not installed — run: pip install beautifulsoup4")
        return []

    if not path.exists():
        log.error("File not found: %s", path)
        return []

    html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")

    # Strip nav chrome
    for tag in soup.find_all(["nav", "footer", "header", "script", "style"]):
        tag.decompose()

    content = soup.find("main") or soup.find("article") or soup.find("body")
    chunks: list[RegulatoryChunk] = []
    seq     = start_seq
    current = f"{doc_id}_intro"

    for tag in content.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        if tag.name in ("h1", "h2", "h3", "h4"):
            label   = tag.get_text(strip=True)[:50].replace(" ", "_")
            current = f"{rule_number or doc_id}_{label}"
            continue
        text = tag.get_text(separator=" ", strip=True)
        if len(text) < 60:
            continue
        for sub in _split_into_chunks(text):
            chunks.append(RegulatoryChunk(
                chunk_id    = f"{doc_id}_{seq:04d}",
                doc_id      = doc_id,
                doc_title   = doc_title,
                section_id  = current,
                text        = sub,
                seq         = seq,
                source_url  = source_url,
                regulator   = regulator,
                cfr_title   = cfr_title,
                rule_number = rule_number,
                product_type= product_type,
            ))
            seq += 1

    log.info("%-45s %4d chunks", doc_title[:45], len(chunks))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Per-document parsers
# ─────────────────────────────────────────────────────────────────────────────

def parse_reg_bi_adopting_release(dl: Path) -> list[RegulatoryChunk]:
    """34-86031.pdf — SEC Reg BI Adopting Release (84 FR 33318)"""
    return _parse_pdf(
        path        = _resolve(dl, "reg_bi_adopting_release"),
        doc_id      = "reg_bi_adopting_release",
        doc_title   = "Reg BI Adopting Release — 84 FR 33318 (June 2019)",
        source_url  = "https://www.sec.gov/rules/final/2019/34-86031.pdf",
        regulator   = "SEC",
        cfr_title   = "17 CFR 240",
        rule_number = "15l-1",
    )


def parse_reg_bi_rule_text(dl: Path) -> list[RegulatoryChunk]:
    """reg_bi_rule_text.html — 17 CFR 240.15l-1 saved from eCFR"""
    return _parse_html(
        path        = _resolve(dl, "reg_bi_rule_text"),
        doc_id      = "reg_bi_rule_text",
        doc_title   = "Regulation Best Interest — 17 CFR 240.15l-1",
        source_url  = "https://www.ecfr.gov/current/title-17/chapter-II/part-240/section-240.15l-1",
        regulator   = "SEC",
        cfr_title   = "17 CFR 240",
        rule_number = "15l-1",
    )


def parse_form_crs(dl: Path) -> list[RegulatoryChunk]:
    """form_crs_rule.html — 17 CFR 240.17a-14 saved from eCFR"""
    return _parse_html(
        path        = _resolve(dl, "form_crs"),
        doc_id      = "form_crs",
        doc_title   = "Form CRS — 17 CFR 240.17a-14",
        source_url  = "https://www.ecfr.gov/current/title-17/chapter-II/part-240/section-240.17a-14",
        regulator   = "SEC",
        cfr_title   = "17 CFR 240",
        rule_number = "17a-14",
    )


def parse_finra_2111(dl: Path) -> list[RegulatoryChunk]:
    """finra_2111.pdf — SR-FINRA-2020-007 (full Rule 2111 text)"""
    return _parse_pdf(
        path        = _resolve(dl, "finra_2111"),
        doc_id      = "finra_2111",
        doc_title   = "FINRA Rule 2111 — Suitability (SR-FINRA-2020-007)",
        source_url  = "https://www.finra.org/sites/default/files/2020-03/SR-FINRA-2020-007.pdf",
        regulator   = "FINRA",
        rule_number = "2111",
    )


def parse_finra_2330(dl: Path) -> list[RegulatoryChunk]:
    """finra_2330.pdf — Regulatory Notice 10-05 (full Rule 2330 in Attachment A)"""
    return _parse_pdf(
        path         = _resolve(dl, "finra_2330"),
        doc_id       = "finra_2330",
        doc_title    = "FINRA Rule 2330 — Deferred Variable Annuities (RN 10-05)",
        source_url   = "https://www.finra.org/sites/default/files/NoticeDocument/p120756.pdf",
        regulator    = "FINRA",
        rule_number  = "2330",
        product_type = "variable_annuity",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Validation + reporting
# ─────────────────────────────────────────────────────────────────────────────

def validate_corpus(chunks: list[RegulatoryChunk]) -> dict:
    from collections import Counter
    return {
        "total_chunks":           len(chunks),
        "by_doc":                 dict(Counter(c.doc_id for c in chunks)),
        "definition_chunks":      sum(1 for c in chunks if c.is_definition),
        "footnote_chunks":        sum(1 for c in chunks if c.is_footnote),
        "chunks_with_cross_refs": sum(1 for c in chunks if c.cross_refs),
        "unique_cross_refs":      len({r for c in chunks for r in c.cross_refs}),
        "avg_chunk_words":        sum(len(c.text.split()) for c in chunks) / max(len(chunks), 1),
        "empty_chunks":           sum(1 for c in chunks if not c.text.strip()),
    }


def print_validation(stats: dict) -> None:
    W = 58
    print("\n" + "=" * W)
    print("  CORPUS VALIDATION REPORT")
    print("=" * W)
    rows = [
        ("Total chunks",            "total_chunks",           ""),
        ("Avg chunk word count",    "avg_chunk_words",        ".0f"),
        ("Chunks with cross-refs",  "chunks_with_cross_refs", ""),
        ("Unique cross-refs found", "unique_cross_refs",      ""),
        ("Definition chunks",       "definition_chunks",      ""),
        ("Footnote chunks",         "footnote_chunks",        ""),
        ("Empty chunks",            "empty_chunks",           ""),
    ]
    for label, key, fmt in rows:
        val = stats[key]
        display = f"{val:{fmt}}" if fmt else str(val)
        print(f"  {label:<30} {display:>6}")
    print("\n  Breakdown by document:")
    for doc_id, count in sorted(stats["by_doc"].items()):
        print(f"    {doc_id:<38} {count:>4} chunks")
    print("=" * W + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Serialisation
# ─────────────────────────────────────────────────────────────────────────────

def save_corpus(chunks: list[RegulatoryChunk], path: Optional[str] = None) -> Path:
    out = Path(path) if path else (TMP / "reg_bi_corpus.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump([asdict(c) for c in chunks], fh, indent=2, ensure_ascii=False)
    log.info("Corpus saved → %s  (%d chunks)", out, len(chunks))
    return out


def load_corpus(path: Optional[str] = None) -> list[RegulatoryChunk]:
    src   = Path(path) if path else (TMP / "reg_bi_corpus.json")
    valid = {f.name for f in dc_fields(RegulatoryChunk)}
    with open(src, encoding="utf-8") as fh:
        return [RegulatoryChunk(**{k: v for k, v in d.items() if k in valid})
                for d in json.load(fh)]


# ─────────────────────────────────────────────────────────────────────────────
# Check / build
# ─────────────────────────────────────────────────────────────────────────────

def check_downloads(dl: Path) -> bool:
    """Print presence/absence of every required file. Returns True if all OK."""
    print(f"\nDownloads directory: {dl.resolve()}\n")
    all_ok = True
    for key, fname in FILE_MAP.items():
        p  = dl / fname
        ok = p.exists()
        sz = f"({p.stat().st_size // 1024} KB)" if ok else ""
        mark = "✓" if ok else "✗ MISSING"
        print(f"  {mark}  {fname:<35} {sz}")
        if not ok:
            all_ok = False
    print()
    if all_ok:
        print("All files present — run without --check to build corpus.\n")
    else:
        print("Fix missing files then re-run.\n")
    return all_ok


def build_corpus(dl: Path = DEFAULT_DOWNLOADS) -> list[RegulatoryChunk]:
    parsers = [
        ("Reg BI rule text",        parse_reg_bi_rule_text),
        ("Reg BI adopting release", parse_reg_bi_adopting_release),
        ("Form CRS",                parse_form_crs),
        ("FINRA 2111",              parse_finra_2111),
        ("FINRA 2330",              parse_finra_2330),
    ]
    all_chunks: list[RegulatoryChunk] = []
    for name, fn in parsers:
        try:
            chunks = fn(dl)
            all_chunks.extend(chunks)
            if not chunks:
                log.warning("%s produced 0 chunks — check the file", name)
        except Exception as exc:
            log.error("Parser failed for %s: %s", name, exc)

    stats = validate_corpus(all_chunks)
    print_validation(stats)
    return all_chunks


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Stage 1 — Corpus Acquisition (local-parse mode)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python stage1_corpus_acquisition.py --check
  python stage1_corpus_acquisition.py
  python stage1_corpus_acquisition.py --downloads-dir C:/Users/amol/Documents/reg_docs
  python stage1_corpus_acquisition.py --output corpus/reg_bi_corpus.json
""",
    )
    ap.add_argument("--check", action="store_true",
                    help="Verify all download files are present without parsing")
    ap.add_argument("--downloads-dir", default=str(DEFAULT_DOWNLOADS),
                    help="Folder containing the 5 downloaded files (default: ./downloads/)")
    ap.add_argument("--output", default=None,
                    help="Output JSON path (default: system temp dir)")
    args = ap.parse_args()

    dl = Path(args.downloads_dir)

    if args.check:
        check_downloads(dl)
    else:
        dl.mkdir(parents=True, exist_ok=True)
        corpus   = build_corpus(dl=dl)
        out_path = save_corpus(corpus, path=args.output)
        log.info("Stage 1 complete → %s", out_path)
        log.info("Next: python stage2_graph_schema.py --corpus %s", out_path)
