"""Multi-format text extraction for CivicLens Phase 1.

Supports:
- Plain text (.txt)
- JSON and JSONL (.json, .jsonl)
- CSV / TSV (.csv, .tsv)
- HTML (.html, .htm) via BeautifulSoup
- XML / Wikimedia XML dumps (.xml, .xml.bz2) via lxml + mwparserfromhell
- PDF (.pdf) via pypdf
- DOCX (.docx) via python-docx

Preserves document metadata (doc_id, source, domain, title) and writes
extracted plain-text JSONL + per-source plain text files for downstream analysis.
"""

from __future__ import annotations

import bz2
import csv
import json
import re
import sys
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 10_000_000))
from typing import Any, Dict, Iterator, List, Optional

import mwparserfromhell
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from lxml import etree
from pypdf import PdfReader


WIKI_MAGIC_RE = re.compile(r"__(?:TOC|NOTOC|FORCETOC|NOEDITSECTION|NEWSECTIONLINK)__")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def extract_from_html(html_text: str) -> str:
    """Strip HTML tags, scripts, styles, and navigation elements."""
    soup = BeautifulSoup(html_text, "lxml")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    return MULTI_NEWLINE_RE.sub("\n\n", text).strip()


def extract_from_wikitext(wikitext: str) -> str:
    """Convert MediaWiki markup to plain text using mwparserfromhell."""
    if not wikitext:
        return ""
    # Skip redirects
    if wikitext.lstrip().upper().startswith(("#REDIRECT", "#अनुप्रेषित")):
        return ""
    parsed = mwparserfromhell.parse(wikitext)
    # Remove templates and tags where appropriate
    text = parsed.strip_code(normalize=True, collapse=True)
    text = WIKI_MAGIC_RE.sub("", text)
    # Remove leftover wiki table syntax lines
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(("{|", "|}", "|-", "|+", "!", "|")):
            continue
        lines.append(s)
    return "\n".join(lines).strip()


def iter_wikimedia_xml_bz2(xml_bz2_path: Path, max_docs: Optional[int] = None) -> Iterator[Dict[str, Any]]:
    """Stream articles from a Wikimedia XML or XML.BZ2 dump."""
    opener = bz2.open if str(xml_bz2_path).endswith(".bz2") else open
    count = 0
    with opener(xml_bz2_path, "rb") as f:
        context = etree.iterparse(f, events=("end",), tag="{*}page")
        for _, elem in context:
            ns_elem = elem.find("{*}ns")
            ns = ns_elem.text if ns_elem is not None else ""
            if ns == "0":  # Main namespace articles only
                title_elem = elem.find("{*}title")
                id_elem = elem.find("{*}id")
                text_elem = elem.find(".//{*}revision/{*}text")
                title = title_elem.text if title_elem is not None and title_elem.text else ""
                doc_id = id_elem.text if id_elem is not None and id_elem.text else str(count)
                raw_wiki = text_elem.text if text_elem is not None and text_elem.text else ""
                plain = extract_from_wikitext(raw_wiki)
                if plain:
                    yield {
                        "doc_id": f"wikisource_{doc_id}",
                        "title": title,
                        "text": plain,
                    }
                    count += 1
                    if max_docs and count >= max_docs:
                        elem.clear()
                        break
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]


def extract_from_pdf(pdf_path: Path) -> str:
    """Extract text from a PDF file using pypdf."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(txt.strip())
    return "\n\n".join(pages)


def extract_from_docx(docx_path: Path) -> str:
    """Extract paragraph text from a DOCX file using python-docx."""
    doc = DocxDocument(str(docx_path))
    paras = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(paras)


def iter_csv_texts(csv_path: Path, text_column: str = "text", title_column: Optional[str] = None) -> Iterator[Dict[str, Any]]:
    """Stream text records from a CSV file."""
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            txt = (row.get(text_column) or "").strip()
            if txt:
                yield {
                    "doc_id": f"{csv_path.stem}_{idx}",
                    "title": (row.get(title_column) or "").strip() if title_column else "",
                    "text": txt,
                }


def iter_json_or_jsonl(path: Path, text_key: str = "text", title_key: Optional[str] = "title") -> Iterator[Dict[str, Any]]:
    """Stream text records from JSON or JSONL."""
    if path.suffix.lower() == ".jsonl":
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = (obj.get(text_key) or "").strip()
                if txt:
                    yield {
                        "doc_id": str(obj.get("doc_id", obj.get("id", f"{path.stem}_{idx}"))),
                        "title": str(obj.get(title_key, "")) if title_key else "",
                        "text": txt,
                        "source": obj.get("source", path.stem),
                        "domain": obj.get("domain", "general"),
                    }
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else [data]
        for idx, obj in enumerate(items):
            if isinstance(obj, dict):
                txt = (obj.get(text_key) or "").strip()
                if txt:
                    yield {
                        "doc_id": str(obj.get("doc_id", obj.get("id", f"{path.stem}_{idx}"))),
                        "title": str(obj.get(title_key, "")) if title_key else "",
                        "text": txt,
                        "source": obj.get("source", path.stem),
                        "domain": obj.get("domain", "general"),
                    }
