#!/usr/bin/env python3
"""Download real public Hindi datasets for CivicLens Phase 1."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.corpus_collection import collect_all_corpora
from src.utils import ensure_dirs, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real Hindi corpora for CivicLens Phase 1.")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_dirs(config)
    records = collect_all_corpora(config, force=args.force)
    print(f"\nCollected {len(records)} datasets. Metadata saved to data/metadata/corpus_metadata.json")
    for r in records:
        print(f" - {r['dataset_name']}: {r['original_file_size']} | docs={r['num_documents']} | approx_tokens={r['num_tokens_approx']}")


if __name__ == "__main__":
    main()
