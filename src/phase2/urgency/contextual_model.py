"""Context-aware Hindi Urgency Prediction: Negation-aware linguistic features + Hybrid BiLSTM."""

from __future__ import annotations

from typing import Any, Dict, List

import regex
import torch
import torch.nn as nn

from src.phase2.vocabulary import PAD_IDX


DURATION_PAT = regex.compile(r"(?:[0-9\u0966-\u096F]+|दो|तीन|चार|पाँच|पांच|सात|दस|कई)\s+(?:दिन|दिनों|सप्ताह|हफ्ते|महीने|महीनों|घंटे|घंटों)")
NEGATION_WORDS = {"नहीं", "न", "मत", "बिना", "कभी नहीं", "कोई नहीं"}
HISTORICAL_RESOLVED_CUES = {"पहले", "था", "हो गया", "ठीक हो", "सुलझ", "समाप्त", "निपटारा"}
ESSENTIAL_SERVICES = {"पानी", "पेयजल", "जल", "बिजली", "विद्युत", "अस्पताल", "चिकित्सा", "दवा", "ऑक्सीजन", "एम्बुलेंस"}
VULNERABLE_GROUPS = {"अस्पताल", "मरीज", "मरीजों", "बच्चों", "बच्चे", "स्कूल", "विद्यालय", "बुजुर्ग", "गर्भवती", "रोगी"}
SAFETY_RISK_WORDS = {"जान", "खतरे", "खतरा", "आग", "करंट", "शॉर्ट सर्किट", "गिर", "धंस", "दुर्घटना", "मौत", "महामारी"}


def extract_urgency_context_features(text: str) -> Dict[str, Any]:
    """Extract structured contextual & negation-aware linguistic features from Hindi text."""
    has_duration = bool(DURATION_PAT.search(text))
    essential_hits = [w for w in ESSENTIAL_SERVICES if w in text]
    vulnerable_hits = [w for w in VULNERABLE_GROUPS if w in text]
    safety_hits = [w for w in SAFETY_RISK_WORDS if w in text]
    negation_hits = [w for w in NEGATION_WORDS if w in text]
    historical_hits = [w for w in HISTORICAL_RESOLVED_CUES if w in text]

    # Check negated safety risk (e.g., "कोई खतरा नहीं है")
    negated_risk = bool(regex.search(r"(?:खतरा|खतरे|समस्या|दिक्कत)\s+नहीं", text))

    feature_vector = [
        float(has_duration),
        float(len(essential_hits) > 0),
        float(len(vulnerable_hits) > 0),
        float(len(safety_hits) > 0 and not negated_risk),
        float(len(negation_hits) > 0),
        float(len(historical_hits) > 0),
        float(negated_risk),
        min(1.0, len(essential_hits) / 3.0),
    ]
    return {
        "feature_vector": feature_vector,
        "has_duration": has_duration,
        "essential_services": essential_hits,
        "vulnerable_groups": vulnerable_hits,
        "safety_risk_cues": safety_hits,
        "negation_cues": negation_hits,
        "historical_or_resolved_cues": historical_hits,
        "negated_risk_detected": negated_risk,
    }


class HybridContextualUrgencyModel(nn.Module):
    """Combines BiLSTM contextual text encoding with structured linguistic features."""

    def __init__(self, vocab_size: int, num_struct_feats: int = 8, num_classes: int = 4, embed_dim: int = 100, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(embed_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim + num_struct_feats, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_ids: torch.Tensor, struct_feats: torch.Tensor) -> torch.Tensor:
        emb = self.drop(self.embedding(x_ids))
        out, _ = self.lstm(emb)
        mask = (x_ids != PAD_IDX).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        combined = torch.cat([pooled, struct_feats], dim=-1)
        return self.fc(combined)


def assess_urgency_decision_support(text: str) -> Dict[str, Any]:
    """Decision-support contextual assessment (explicitly marked as rule-assisted until supervised labels exist)."""
    feats = extract_urgency_context_features(text)
    score = 0
    if feats["essential_services"]:
        score += 1
    if feats["has_duration"]:
        score += 1
    if feats["vulnerable_groups"]:
        score += 2
    if feats["safety_risk_cues"] and not feats["negated_risk_detected"]:
        score += 2
    if feats["historical_or_resolved_cues"]:
        score -= 1

    if score >= 4:
        level = "Critical"
    elif score >= 2:
        level = "High"
    elif score >= 1:
        level = "Moderate"
    else:
        level = "Low"

    ambiguous = bool(feats["negated_risk_detected"] or feats["historical_or_resolved_cues"])
    return {
        "predicted_urgency": level,
        "mode": "RULE_ASSISTED_DECISION_SUPPORT (No public labelled Hindi urgency dataset available)",
        "manual_review_recommended": ambiguous or level in ("High", "Critical"),
        "contextual_features": feats,
    }
