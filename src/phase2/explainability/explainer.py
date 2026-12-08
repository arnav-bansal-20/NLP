"""Explainable NLP utilities: TF-IDF class feature coefficients and neural token occlusion."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from src.phase2.vocabulary import HindiVocabulary
from src.tokenizer import tokenize_general


def explain_tfidf_prediction(
    text: str,
    vectorizer: Any,
    classifier: Any,
    label_names: List[str],
    top_k: int = 8,
) -> Dict[str, Any]:
    """Return top influential TF-IDF features contributing to the predicted class."""
    X = vectorizer.transform([text])
    probs = classifier.predict_proba(X)[0] if hasattr(classifier, "predict_proba") else None
    pred_idx = int(classifier.predict(X)[0])

    feature_names = vectorizer.get_feature_names_out()
    coefs = classifier.coef_[pred_idx]
    nz_cols = X.nonzero()[1]
    contribs = []
    for col in nz_cols:
        score = float(X[0, col] * coefs[col])
        contribs.append({"feature": str(feature_names[col]), "contribution": round(score, 4)})
    contribs.sort(key=lambda x: -abs(x["contribution"]))

    return {
        "predicted_class": label_names[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4) if probs is not None else None,
        "top_influential_features": contribs[:top_k],
    }


@torch.no_grad()
def token_occlusion_attribution(
    text: str,
    model: torch.nn.Module,
    vocab: HindiVocabulary,
    target_class: int | None = None,
    device: torch.device = torch.device("cpu"),
) -> List[Dict[str, Any]]:
    """Measure drop in target class probability when each Hindi token is occluded."""
    model.eval()
    tokens = tokenize_general(text)
    if not tokens:
        return []
    ids = vocab.encode(tokens)
    x_full = torch.tensor([ids], dtype=torch.long, device=device)
    base_probs = F.softmax(model(x_full)[0], dim=-1)
    cls_idx = int(torch.argmax(base_probs).item()) if target_class is None else target_class
    base_p = float(base_probs[cls_idx].item())

    attributions = []
    for i, tok in enumerate(tokens):
        occ_ids = list(ids)
        occ_ids[i] = 1  # UNK_IDX
        x_occ = torch.tensor([occ_ids], dtype=torch.long, device=device)
        occ_p = float(F.softmax(model(x_occ)[0], dim=-1)[cls_idx].item())
        attributions.append({"token": tok, "importance": round(base_p - occ_p, 4)})
    return attributions
