"""Phase 2 dataset preparation: WikiAnn Hindi NER, XNLI similarity, domain splits, and annotation templates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset

from src.phase2.utils import load_phase2_config, resolve_p2_path, save_json


WIKIANN_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


def prepare_wikiann_hindi(out_dir: Path) -> Dict[str, Any]:
    """Download unimelb-nlp/wikiann (hi) and save train/val/test JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("unimelb-nlp/wikiann", "hi")
    split_counts: Dict[str, int] = {}
    for sp_name in ["train", "validation", "test"]:
        out_file = out_dir / f"{sp_name}.jsonl"
        cnt = 0
        with open(out_file, "w", encoding="utf-8") as f:
            for row in ds[sp_name]:
                tags = [WIKIANN_TAGS[t] if 0 <= t < len(WIKIANN_TAGS) else "O" for t in row["ner_tags"]]
                rec = {"tokens": row["tokens"], "tags": tags}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt += 1
        split_counts[sp_name] = cnt

    return {
        "dataset_name": "WikiAnn Hindi (PAN-X)",
        "source_url": "https://huggingface.co/datasets/unimelb-nlp/wikiann",
        "license": "ODC-BY / CC-BY-SA",
        "language": "hi",
        "domain": "general_encyclopedic_ner",
        "annotation_format": "BIO (PER, LOC, ORG)",
        "splits": split_counts,
        "total_samples": sum(split_counts.values()),
        "limitations": "Automatically derived from Wikipedia links; lacks civic-specific FACILITY/DURATION entities.",
    }


def prepare_xnli_hindi(out_dir: Path, max_samples: int = 2000) -> Dict[str, Any]:
    """Download mteb/xnli (hi) validation/test pairs for semantic similarity evaluation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("mteb/xnli", "hi", split="test")
    out_file = out_dir / "test_pairs.jsonl"
    cnt = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for row in ds:
            if cnt >= max_samples:
                break
            f.write(
                json.dumps(
                    {
                        "sentence1": row["premise"],
                        "sentence2": row["hypothesis"],
                        "label": int(row["label"]),  # 0=entailment, 1=neutral, 2=contradiction
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            cnt += 1
    return {
        "dataset_name": "XNLI Hindi (mteb/xnli)",
        "source_url": "https://huggingface.co/datasets/mteb/xnli",
        "license": "CC-BY-NC-4.0",
        "language": "hi",
        "domain": "general_nli_sentence_pairs",
        "annotation_format": "3-class NLI (0=entailment, 1=neutral, 2=contradiction)",
        "total_samples": cnt,
        "limitations": "NLI sentence pairs rather than municipal duplicate incident pairs.",
    }


def create_annotation_workflows(ann_dir: Path, cfg: Dict[str, Any]) -> None:
    """Create annotation schemas, guidelines, and templates for unavailable citizen-grievance datasets."""
    ann_dir.mkdir(parents=True, exist_ok=True)

    save_json(
        {
            "task": "Hindi Public Grievance Department Classification",
            "categories": cfg["grievance_categories"],
            "status": "AWAITING_HUMAN_ANNOTATION",
            "instructions": "Annotate genuine Hindi citizen complaints only. Do not use synthetic or news text.",
        },
        ann_dir / "grievance_classification_schema.json",
    )

    (ann_dir / "urgency_prediction_guidelines.md").write_text(
        "# Hindi Grievance Urgency Annotation Guidelines\n\n"
        "Levels: **Low**, **Moderate**, **High**, **Critical**.\n\n"
        "Criteria:\n"
        "1. Immediate risk to human life or public safety (e.g., hospital power failure, live wire, bridge collapse).\n"
        "2. Essential service disruption (water, electricity, healthcare) and duration.\n"
        "3. Vulnerable populations affected (hospitals, schools, elderly, infants).\n"
        "4. Negation & historical context: resolved or negated risks must NOT be labeled Critical.\n",
        encoding="utf-8",
    )

    (ann_dir / "duplicate_detection_guidelines.md").write_text(
        "# Hindi Semantic Duplicate Complaint Annotation Guidelines\n\n"
        "Labels: `same_incident`, `similar_different_incident`, `unrelated`, `insufficient_info`.\n\n"
        "Annotators must verify both **issue semantics** and **location/time compatibility** before marking `same_incident`.\n",
        encoding="utf-8",
    )


def prepare_all_phase2_data(config_path: Path | None = None) -> Dict[str, Any]:
    cfg = load_phase2_config(config_path)
    sup_dir = resolve_p2_path(cfg["paths"]["supervised_dir"])
    ann_dir = resolve_p2_path(cfg["paths"]["annotations_dir"])

    wikiann_meta = prepare_wikiann_hindi(sup_dir / "wikiann_hi")
    xnli_meta = prepare_xnli_hindi(sup_dir / "xnli_hi", max_samples=2000)
    create_annotation_workflows(ann_dir, cfg)

    registry = {
        "available_supervised": [wikiann_meta, xnli_meta],
        "unavailable_awaiting_annotation": [
            {
                "dataset": "Hindi Citizen Grievance Classification (8 categories)",
                "status": "BLOCKED_NO_PUBLIC_DATASET",
                "annotation_schema": str(ann_dir / "grievance_classification_schema.json"),
                "fallback_benchmark": "Real 3-way Hindi Source/Domain Classification (Wikipedia vs Hindi News vs PIB Civic) using Phase 1 splits.",
            },
            {
                "dataset": "Hindi Grievance Urgency Prediction (4 levels)",
                "status": "BLOCKED_NO_PUBLIC_DATASET",
                "annotation_guidelines": str(ann_dir / "urgency_prediction_guidelines.md"),
            },
            {
                "dataset": "Hindi Incident-Level Duplicate Complaint Pairs",
                "status": "BLOCKED_NO_PUBLIC_DATASET",
                "annotation_guidelines": str(ann_dir / "duplicate_detection_guidelines.md"),
                "proxy_evaluation": "Evaluated on real XNLI Hindi sentence pairs + curated location-contrastive unit tests.",
            },
        ],
    }
    save_json(registry, sup_dir / "dataset_registry.json")
    return registry
