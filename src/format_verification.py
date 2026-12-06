"""Format and encoding verification utilities for raw corpus files.

Inspects raw files using Unix commands (`file`, `file -I`, `wc -l`, `wc -w`, `du -h`, `head`),
detects encodings/BOM/CRLF, converts UTF-16 to UTF-8 via `iconv` where needed,
normalizes CRLF -> LF, and records all verification outputs.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import chardet


def run_unix_cmd(cmd: List[str]) -> Dict[str, Any]:
    """Run a Unix command safely and capture stdout, stderr, and return code."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        return {
            "command": " ".join(cmd),
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {
            "command": " ".join(cmd),
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
        }


def inspect_file_unix(file_path: Path) -> Dict[str, Any]:
    """Inspect a file using standard Unix utilities (`file`, `file -I`, `wc`, `du`, `head`)."""
    p = str(file_path)
    results: Dict[str, Any] = {
        "file_path": p,
        "file_name": file_path.name,
        "size_bytes": file_path.stat().st_size if file_path.exists() else 0,
        "commands": {},
    }
    if not file_path.exists():
        results["error"] = "File does not exist"
        return results

    cmds = {
        "file": ["file", p],
        "file_mime": ["file", "-I", p],
        "du_h": ["du", "-h", p],
    }
    is_text_like = file_path.suffix.lower() in {".txt", ".jsonl", ".json", ".csv", ".tsv", ".xml", ".html", ".htm", ".md"}
    if is_text_like:
        cmds["wc_l"] = ["wc", "-l", p]
        cmds["wc_w"] = ["wc", "-w", p]
        cmds["head_5"] = ["head", "-n", "5", p]

    for key, cmd in cmds.items():
        results["commands"][key] = run_unix_cmd(cmd)

    # Sample bytes for encoding/BOM/CRLF inspection
    with open(file_path, "rb") as f:
        sample = f.read(65536)

    results["has_utf8_bom"] = sample.startswith(b"\xef\xbb\xbf")
    results["has_utf16_le_bom"] = sample.startswith(b"\xff\xfe")
    results["has_utf16_be_bom"] = sample.startswith(b"\xfe\xff")
    results["has_crlf"] = b"\r\n" in sample
    if is_text_like:
        det = chardet.detect(sample)
        results["chardet"] = det
    return results


def ensure_utf8_and_lf(input_path: Path, output_path: Path) -> Dict[str, Any]:
    """Convert UTF-16 (via iconv if available) or other encodings to UTF-8 and CRLF to LF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(input_path, "rb") as f:
        sample = f.read(65536)

    stats: Dict[str, Any] = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "iconv_used": False,
        "crlf_converted": False,
        "bom_stripped": sample.startswith(b"\xef\xbb\xbf") or sample.startswith(b"\xff\xfe") or sample.startswith(b"\xfe\xff"),
        "source_encoding": "utf-8",
    }

    is_utf16 = sample.startswith(b"\xff\xfe") or sample.startswith(b"\xfe\xff")
    temp_utf8 = output_path.with_suffix(output_path.suffix + ".tmp_utf8")

    if is_utf16 and shutil.which("iconv"):
        enc = "UTF-16LE" if sample.startswith(b"\xff\xfe") else "UTF-16BE"
        stats["source_encoding"] = enc
        stats["iconv_used"] = True
        with open(temp_utf8, "wb") as out_f:
            subprocess.run(
                ["iconv", "-f", "UTF-16", "-t", "UTF-8", str(input_path)],
                stdout=out_f,
                check=True,
            )
        src_for_lf = temp_utf8
    else:
        det = chardet.detect(sample)
        detected = (det.get("encoding") or "utf-8").lower()
        if detected not in {"utf-8", "ascii"} and det.get("confidence", 0) > 0.7:
            stats["source_encoding"] = detected
        src_for_lf = input_path

    # Stream line-by-line to strip BOM and convert CRLF -> LF without loading huge files in RAM
    crlf_count = 0
    lines_count = 0
    enc_to_read = "utf-8-sig" if stats["source_encoding"].startswith("utf-8") else stats["source_encoding"]
    with open(src_for_lf, "r", encoding=enc_to_read, errors="replace", newline="") as fin, open(
        output_path, "w", encoding="utf-8", newline="\n"
    ) as fout:
        for i, line in enumerate(fin):
            if i == 0 and line.startswith("\ufeff"):
                line = line.lstrip("\ufeff")
                stats["bom_stripped"] = True
            if "\r\n" in line:
                crlf_count += 1
                line = line.replace("\r\n", "\n")
            elif "\r" in line:
                crlf_count += 1
                line = line.replace("\r", "\n")
            fout.write(line)
            lines_count += 1

    if temp_utf8.exists():
        temp_utf8.unlink()

    stats["crlf_converted"] = crlf_count > 0
    stats["crlf_lines_fixed"] = crlf_count
    stats["total_lines"] = lines_count
    return stats


def verify_utf8_file(file_path: Path) -> bool:
    """Verify that a file is valid UTF-8 by streaming it."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="strict") as f:
            for _ in f:
                pass
        return True
    except UnicodeDecodeError:
        return False
