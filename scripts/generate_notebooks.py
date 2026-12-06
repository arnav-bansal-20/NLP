#!/usr/bin/env python3
"""Generate the 7 Phase 1 Jupyter Notebooks programmatically."""

from pathlib import Path
import nbformat as nbf

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)

NOTEBOOKS = [
    (
        "01_corpus_overview.ipynb",
        "01. Corpus Overview & Metadata",
        """import json, pandas as pd
from pathlib import Path
ROOT = Path("..").resolve()
meta = pd.read_json(ROOT / "data/metadata/corpus_metadata.json")
display(meta)
fmt = json.loads((ROOT / "results/json/format_verification_report.json").read_text(encoding="utf-8"))
print("Extracted docs:", fmt["extracted_docs"])""",
    ),
    (
        "02_preprocessing.ipynb",
        "02. Hindi-Specific Preprocessing & Audit",
        """import json, pandas as pd
from pathlib import Path
ROOT = Path("..").resolve()
audit = pd.read_csv(ROOT / "results/csv/preprocessing_audit.csv")
display(audit)
ba = json.loads((ROOT / "results/json/before_after_comparison.json").read_text(encoding="utf-8"))
print(json.dumps(ba, indent=2, ensure_ascii=False))""",
    ),
    (
        "03_type_token_analysis.ipynb",
        "03. Type-Token Analysis (Raw vs Cleaned)",
        """import json, pandas as pd
from pathlib import Path
ROOT = Path("..").resolve()
raw_tt = json.loads((ROOT / "results/json/raw_type_token_statistics.json").read_text(encoding="utf-8"))
cln_tt = json.loads((ROOT / "results/json/cleaned_type_token_statistics.json").read_text(encoding="utf-8"))
print("Raw:", {k: raw_tt[k] for k in ["total_tokens", "unique_types", "type_token_ratio", "hapax_legomena"]})
print("Cleaned:", {k: cln_tt[k] for k in ["total_tokens", "unique_types", "type_token_ratio", "hapax_legomena"]})
display(pd.read_csv(ROOT / "results/csv/cleaned_top_words.csv").head(25))""",
    ),
    (
        "04_coverage_analysis.ipynb",
        "04. Vocabulary Coverage Analysis",
        """import pandas as pd
from pathlib import Path
from IPython.display import Image, display
ROOT = Path("..").resolve()
display(pd.read_csv(ROOT / "results/csv/cleaned_coverage.csv"))
display(Image(filename=str(ROOT / "results/figures/coverage_raw_vs_cleaned.png")))""",
    ),
    (
        "05_sentence_analysis.ipynb",
        "05. Hindi Sentence Segmentation & Length Analysis",
        """import json, pandas as pd
from pathlib import Path
from IPython.display import Image, display
ROOT = Path("..").resolve()
eval_res = json.loads((ROOT / "results/json/sentence_segmentation_eval.json").read_text(encoding="utf-8"))
print("Segmentation Eval:", {k: eval_res[k] for k in ["precision", "recall", "f1_score"]})
display(pd.read_csv(ROOT / "results/csv/sentence_length_buckets.csv"))
display(Image(filename=str(ROOT / "results/figures/sentence_length_histogram.png")))""",
    ),
    (
        "06_word_length_analysis.ipynb",
        "06. Hindi Word Length Analysis (Code Points vs Graphemes)",
        """import json, pandas as pd
from pathlib import Path
from IPython.display import Image, display
ROOT = Path("..").resolve()
wl = json.loads((ROOT / "results/json/cleaned_word_length_stats.json").read_text(encoding="utf-8"))
print("Token Codepoints:", wl["token_codepoint_stats"])
print("Token Graphemes:", wl["token_grapheme_stats"])
display(Image(filename=str(ROOT / "results/figures/word_length_cp_vs_grapheme.png")))""",
    ),
    (
        "07_linguistic_experiments.ipynb",
        "07. Zipf's Law, Heaps' Law & Domain Comparison",
        """import json, pandas as pd
from pathlib import Path
from IPython.display import Image, display
ROOT = Path("..").resolve()
zipf = json.loads((ROOT / "results/json/cleaned_zipf_stats.json").read_text(encoding="utf-8"))
heaps = json.loads((ROOT / "results/json/cleaned_heaps_stats.json").read_text(encoding="utf-8"))
dom = json.loads((ROOT / "results/json/domain_comparison.json").read_text(encoding="utf-8"))
print("Zipf:", zipf)
print("Heaps:", heaps)
print("Domain Overlap:", dom["overlap"])
display(Image(filename=str(ROOT / "results/figures/zipf_law_cleaned.png")))
display(Image(filename=str(ROOT / "results/figures/heaps_law_cleaned.png")))
display(Image(filename=str(ROOT / "results/figures/domain_civic_keywords.png")))""",
    ),
]


def main() -> None:
    for fname, title, code in NOTEBOOKS:
        nb = nbf.v4.new_notebook()
        nb.cells = [
            nbf.v4.new_markdown_cell(f"# CivicLens Phase 1 — {title}"),
            nbf.v4.new_code_cell(code),
        ]
        nbf.write(nb, NB_DIR / fname)
    print(f"Generated {len(NOTEBOOKS)} notebooks in {NB_DIR}")


if __name__ == "__main__":
    main()
