"""Corpus collection module for CivicLens Phase 1.

Downloads real, publicly available Hindi datasets (general-purpose and civic/governance)
from Hugging Face Hub and Wikimedia Dumps, preserves raw files in `data/raw/`,
and generates `data/metadata/corpus_metadata.json` and `corpus_metadata.csv`.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from datasets import load_dataset
from tqdm import tqdm

from src.utils import load_config, resolve_path, save_json, setup_logging


def _human_size(num_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1024.0:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f} TB"


def download_file_stream(url: str, dest: Path, logger) -> Path:
    """Stream-download a file with User-Agent header and progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "CivicLens-NLP-Research/1.0 (Academic Phase 1 Corpus Collection)"}
    with requests.get(url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    logger.info("Downloaded %s (%s)", dest, _human_size(dest.stat().st_size))
    return dest


def collect_hf_streaming_jsonl(
    repo_id: str,
    config_name: Optional[str],
    split: str,
    out_path: Path,
    text_extractor,
    domain: str,
    source_name: str,
    token_budget: int,
    logger,
) -> Dict[str, Any]:
    """Stream a Hugging Face dataset and save raw records as JSONL up to token_budget."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds = (
        load_dataset(repo_id, config_name, split=split, streaming=True)
        if config_name
        else load_dataset(repo_id, split=split, streaming=True)
    )

    doc_count = 0
    tok_count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(tqdm(ds, desc=f"Streaming {source_name}")):
            rec = text_extractor(row, idx)
            if not rec or not rec.get("text"):
                continue
            txt = rec["text"].strip()
            if len(txt) < 30:
                continue
            rec["source"] = source_name
            rec["domain"] = domain
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            doc_count += 1
            tok_count += len(txt.split())
            if tok_count >= token_budget:
                break

    size_bytes = out_path.stat().st_size
    logger.info(
        "Collected %s: %d docs, ~%d tokens, %s",
        source_name,
        doc_count,
        tok_count,
        _human_size(size_bytes),
    )
    return {
        "file_path": str(out_path),
        "file_size_bytes": size_bytes,
        "file_size_human": _human_size(size_bytes),
        "num_documents": doc_count,
        "approx_tokens": tok_count,
    }


def collect_hf_streaming_csv(
    repo_id: str,
    split: str,
    out_path: Path,
    text_extractor,
    domain: str,
    source_name: str,
    token_budget: int,
    logger,
) -> Dict[str, Any]:
    """Stream a Hugging Face dataset and save raw records as CSV (exercises CSV extraction)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(repo_id, split=split, streaming=True)

    doc_count = 0
    tok_count = 0
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["doc_id", "title", "text", "source", "domain"])
        writer.writeheader()
        for idx, row in enumerate(tqdm(ds, desc=f"Streaming {source_name}")):
            rec = text_extractor(row, idx)
            if not rec or not rec.get("text"):
                continue
            txt = rec["text"].strip()
            if len(txt) < 30:
                continue
            writer.writerow(
                {
                    "doc_id": rec.get("doc_id", f"{source_name}_{idx}"),
                    "title": rec.get("title", ""),
                    "text": txt,
                    "source": source_name,
                    "domain": domain,
                }
            )
            doc_count += 1
            tok_count += len(txt.split())
            if tok_count >= token_budget:
                break

    size_bytes = out_path.stat().st_size
    logger.info(
        "Collected %s (CSV): %d docs, ~%d tokens, %s",
        source_name,
        doc_count,
        tok_count,
        _human_size(size_bytes),
    )
    return {
        "file_path": str(out_path),
        "file_size_bytes": size_bytes,
        "file_size_human": _human_size(size_bytes),
        "num_documents": doc_count,
        "approx_tokens": tok_count,
    }


def collect_all_corpora(config: Dict[str, Any], force: bool = False) -> List[Dict[str, Any]]:
    """Collect general and civic-domain Hindi datasets and write metadata."""
    raw_dir = resolve_path(config["paths"]["raw_dir"])
    meta_dir = resolve_path(config["paths"]["metadata_dir"])
    logs_dir = resolve_path(config["paths"]["logs_dir"])
    logger = setup_logging("corpus_collection", logs_dir / "corpus_collection.log")

    download_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    metadata_records: List[Dict[str, Any]] = []

    # 1. AI4Bharat IndicCorpV2 (Hindi) - General Web & News
    indic_path = raw_dir / "indiccorp_v2_hi.jsonl"
    if force or not indic_path.exists():
        # Group non-empty lines into paragraphs/documents of ~5 lines or individual paragraphs
        stats = collect_hf_streaming_jsonl(
            repo_id="ai4bharat/IndicCorpV2",
            config_name="indiccorp_v2",
            split="hin_Deva",
            out_path=indic_path,
            text_extractor=lambda r, i: {"doc_id": f"indiccorp_{i}", "title": "", "text": (r.get("text") or "").strip()},
            domain="general",
            source_name="indiccorp_v2_hi",
            token_budget=3_500_000,
            logger=logger,
        )
    else:
        logger.info("Using existing %s", indic_path)
        stats = _existing_jsonl_stats(indic_path)

    metadata_records.append(
        {
            "dataset_name": "AI4Bharat IndicCorp v2 (Hindi - hin_Deva)",
            "source_url": "https://huggingface.co/datasets/ai4bharat/IndicCorpV2",
            "license": "CC0-1.0 / Public Web Crawl (AI4Bharat)",
            "download_date": download_date,
            "original_format": "JSONL (streamed from Hugging Face)",
            "file_path": str(indic_path),
            "original_file_size_bytes": stats["file_size_bytes"],
            "original_file_size": stats["file_size_human"],
            "num_documents": stats["num_documents"],
            "num_tokens_approx": stats["approx_tokens"],
            "domain": "general",
            "encoding": "UTF-8",
        }
    )

    # 2. Hindi Wikipedia (wikimedia/wikipedia 20231101.hi) - General Encyclopedic
    wiki_path = raw_dir / "wikipedia_hi.jsonl"
    if force or not wiki_path.exists():
        stats = collect_hf_streaming_jsonl(
            repo_id="wikimedia/wikipedia",
            config_name="20231101.hi",
            split="train",
            out_path=wiki_path,
            text_extractor=lambda r, i: {
                "doc_id": f"hiwiki_{r.get('id', i)}",
                "title": (r.get("title") or "").strip(),
                "text": (r.get("text") or "").strip(),
            },
            domain="general",
            source_name="wikipedia_hi",
            token_budget=2_500_000,
            logger=logger,
        )
    else:
        logger.info("Using existing %s", wiki_path)
        stats = _existing_jsonl_stats(wiki_path)

    metadata_records.append(
        {
            "dataset_name": "Hindi Wikipedia (20231101.hi)",
            "source_url": "https://huggingface.co/datasets/wikimedia/wikipedia",
            "license": "CC-BY-SA-3.0 / GFDL",
            "download_date": download_date,
            "original_format": "JSONL (streamed from Wikimedia Parquet)",
            "file_path": str(wiki_path),
            "original_file_size_bytes": stats["file_size_bytes"],
            "original_file_size": stats["file_size_human"],
            "num_documents": stats["num_documents"],
            "num_tokens_approx": stats["approx_tokens"],
            "domain": "general",
            "encoding": "UTF-8",
        }
    )

    # 3. Hindi Wikisource XML.BZ2 Dump (genuine XML + MediaWiki markup)
    ws_path = raw_dir / "hiwikisource-latest-pages-articles.xml.bz2"
    ws_url = "https://dumps.wikimedia.org/hiwikisource/latest/hiwikisource-latest-pages-articles.xml.bz2"
    if force or not ws_path.exists():
        download_file_stream(ws_url, ws_path, logger)
    else:
        logger.info("Using existing %s", ws_path)
    ws_size = ws_path.stat().st_size
    metadata_records.append(
        {
            "dataset_name": "Hindi Wikisource Dump (hiwikisource)",
            "source_url": ws_url,
            "license": "CC-BY-SA-3.0 / Public Domain",
            "download_date": download_date,
            "original_format": "XML + MediaWiki Markup (.xml.bz2)",
            "file_path": str(ws_path),
            "original_file_size_bytes": ws_size,
            "original_file_size": _human_size(ws_size),
            "num_documents": None,  # Populated during XML extraction
            "num_tokens_approx": None,
            "domain": "general",
            "encoding": "UTF-8 (bzip2 compressed XML)",
        }
    )

    # 4. Hindi News Articles (ganeshjcs/hindi-headline-article-generation) - CSV format
    news_path = raw_dir / "hindi_news.csv"
    if force or not news_path.exists():
        def _news_extractor(row, idx):
            target = (row.get("targets") or "").strip()
            if target.startswith("यह लेख है:"):
                target = target[len("यह लेख है:") :].strip()
            inp = (row.get("inputs") or "").strip()
            title = inp.split(":", 1)[-1].strip() if ":" in inp else ""
            return {"doc_id": f"hinews_{idx}", "title": title, "text": target}

        stats = collect_hf_streaming_csv(
            repo_id="ganeshjcs/hindi-headline-article-generation",
            split="train",
            out_path=news_path,
            text_extractor=_news_extractor,
            domain="general",
            source_name="hindi_news",
            token_budget=1_000_000,
            logger=logger,
        )
    else:
        logger.info("Using existing %s", news_path)
        stats = _existing_csv_stats(news_path)

    metadata_records.append(
        {
            "dataset_name": "Hindi News Articles Corpus",
            "source_url": "https://huggingface.co/datasets/ganeshjcs/hindi-headline-article-generation",
            "license": "CC-BY-SA-4.0",
            "download_date": download_date,
            "original_format": "CSV",
            "file_path": str(news_path),
            "original_file_size_bytes": stats["file_size_bytes"],
            "original_file_size": stats["file_size_human"],
            "num_documents": stats["num_documents"],
            "num_tokens_approx": stats["approx_tokens"],
            "domain": "general",
            "encoding": "UTF-8",
        }
    )

    # 5. Press Information Bureau (PIB) Hindi Government & Civic Releases
    pib_path = raw_dir / "hindi_pib_civic.jsonl"
    if force or not pib_path.exists():
        stats = collect_hf_streaming_jsonl(
            repo_id="shivam/hindi_pib_processed",
            config_name=None,
            split="train",
            out_path=pib_path,
            text_extractor=lambda r, i: {"doc_id": f"pib_{i}", "title": "", "text": (r.get("text") or "").strip()},
            domain="civic_governance",
            source_name="hindi_pib_civic",
            token_budget=3_000_000,
            logger=logger,
        )
    else:
        logger.info("Using existing %s", pib_path)
        stats = _existing_jsonl_stats(pib_path)

    metadata_records.append(
        {
            "dataset_name": "Press Information Bureau (PIB) Hindi Governance Corpus",
            "source_url": "https://huggingface.co/datasets/shivam/hindi_pib_processed",
            "license": "Government Open Data / Public Domain (PIB India)",
            "download_date": download_date,
            "original_format": "JSONL",
            "file_path": str(pib_path),
            "original_file_size_bytes": stats["file_size_bytes"],
            "original_file_size": stats["file_size_human"],
            "num_documents": stats["num_documents"],
            "num_tokens_approx": stats["approx_tokens"],
            "domain": "civic_governance",
            "encoding": "UTF-8",
        }
    )

    # Save metadata JSON & CSV
    meta_dir.mkdir(parents=True, exist_ok=True)
    save_json(metadata_records, meta_dir / "corpus_metadata.json")
    _write_metadata_csv(metadata_records, meta_dir / "corpus_metadata.csv")
    logger.info("Saved corpus metadata to %s", meta_dir)
    return metadata_records


def _existing_jsonl_stats(path: Path) -> Dict[str, Any]:
    docs = 0
    toks = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                docs += 1
                toks += len((obj.get("text") or "").split())
    sz = path.stat().st_size
    return {
        "file_path": str(path),
        "file_size_bytes": sz,
        "file_size_human": _human_size(sz),
        "num_documents": docs,
        "approx_tokens": toks,
    }


def _existing_csv_stats(path: Path) -> Dict[str, Any]:
    docs = 0
    toks = 0
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            docs += 1
            toks += len((row.get("text") or "").split())
    sz = path.stat().st_size
    return {
        "file_path": str(path),
        "file_size_bytes": sz,
        "file_size_human": _human_size(sz),
        "num_documents": docs,
        "approx_tokens": toks,
    }


def _write_metadata_csv(records: List[Dict[str, Any]], csv_path: Path) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
