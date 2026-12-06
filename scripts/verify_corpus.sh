#!/usr/bin/env bash
set -euo pipefail

echo "=== CivicLens Raw Corpus Format & Encoding Verification ==="
for f in data/raw/*; do
  if [ -f "$f" ] && [ "$(basename "$f")" != ".gitkeep" ]; then
    echo "--- File: $f ---"
    file "$f"
    file -I "$f"
    du -h "$f"
    if [[ "$f" == *.txt || "$f" == *.jsonl || "$f" == *.csv ]]; then
      wc -l "$f"
      wc -w "$f"
      head -n 3 "$f"
    fi
    echo ""
  fi
done
