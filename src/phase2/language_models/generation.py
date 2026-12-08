"""Hindi next-word prediction and text generation (Greedy, Temperature, Top-k, Top-p)."""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from src.phase2.language_models.neural import NeuralLanguageModel
from src.phase2.vocabulary import BOS_IDX, EOS_IDX, PAD_IDX, UNK_IDX, HindiVocabulary
from src.tokenizer import tokenize_general


@torch.no_grad()
def predict_next_words_neural(
    model: NeuralLanguageModel,
    vocab: HindiVocabulary,
    prompt_text: str,
    top_k: int = 5,
    device: torch.device = torch.device("cpu"),
) -> List[Dict[str, Any]]:
    """Return top-k probable next Hindi words and probabilities from a neural LM."""
    model.eval()
    tokens = tokenize_general(prompt_text)
    ids = vocab.encode(tokens, add_bos=True)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _ = model(x)
    probs = F.softmax(logits[0, -1], dim=-1)
    # Suppress special tokens
    probs[PAD_IDX] = 0.0
    probs[UNK_IDX] = 0.0
    probs[BOS_IDX] = 0.0

    vals, idxs = probs.topk(top_k)
    return [
        {"word": vocab.idx2word[int(i)], "probability": round(float(v), 5)}
        for v, i in zip(vals.cpu().tolist(), idxs.cpu().tolist())
    ]


@torch.no_grad()
def generate_hindi_text(
    model: NeuralLanguageModel,
    vocab: HindiVocabulary,
    prompt_text: str,
    max_new_tokens: int = 20,
    strategy: str = "top_k",
    temperature: float = 0.8,
    top_k: int = 10,
    top_p: float = 0.9,
    device: torch.device = torch.device("cpu"),
) -> str:
    """Generate continuation tokens using greedy, temperature, top-k, or top-p sampling."""
    model.eval()
    ids = vocab.encode(tokenize_general(prompt_text), add_bos=True)
    generated = list(ids)

    for _ in range(max_new_tokens):
        x = torch.tensor([generated[-48:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        next_logits = logits[0, -1].clone()
        next_logits[PAD_IDX] = -1e9
        next_logits[UNK_IDX] = -1e9
        next_logits[BOS_IDX] = -1e9

        if strategy == "greedy":
            next_id = int(torch.argmax(next_logits).item())
        else:
            scaled = next_logits / max(temperature, 1e-4)
            if strategy == "top_k":
                v, _ = torch.topk(scaled, min(top_k, scaled.size(0)))
                scaled[scaled < v[-1]] = -1e9
            elif strategy == "top_p":
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[1:] = remove[:-1].clone()
                remove[0] = False
                scaled[sorted_idx[remove]] = -1e9
            probs = F.softmax(scaled, dim=-1)
            next_id = int(torch.multinomial(probs, 1).item())

        if next_id == EOS_IDX:
            break
        generated.append(next_id)

    return " ".join(vocab.decode(generated))
