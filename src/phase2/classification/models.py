"""Hindi Text Classification models: Classical (NB, LogReg, LinearSVC) + Embedding/Neural (MLP, BiLSTM)."""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

from src.phase2.utils import save_checkpoint
from src.phase2.vocabulary import PAD_IDX, HindiVocabulary
from src.tokenizer import tokenize_general


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int = 100, hidden_dim: int = 128, pretrained: np.ndarray | None = None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        if pretrained is not None and pretrained.shape == (vocab_size, embed_dim):
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained))
        self.drop = nn.Dropout(0.3)
        self.lstm = nn.LSTM(embed_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.drop(self.embedding(x))
        out, _ = self.lstm(emb)
        mask = (x != PAD_IDX).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.drop(pooled))


def evaluate_predictions(y_true: List[int], y_pred: List[int], label_names: List[str], model_name: str, train_time: float) -> Dict[str, Any]:
    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "per_class": classification_report(y_true, y_pred, target_names=label_names, output_dict=True, zero_division=0),
        "training_time_sec": train_time,
    }


def docs_to_mean_embeddings(texts: List[str], vocab: HindiVocabulary, embeddings: np.ndarray) -> np.ndarray:
    """Compute average word embedding vector per document."""
    dim = embeddings.shape[1]
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        ids = [wid for wid in vocab.encode(tokenize_general(t)) if wid > 3]
        if ids:
            out[i] = embeddings[ids].mean(axis=0)
    return out


def train_classical_and_embedding_classifiers(
    x_train: List[str],
    y_train: List[int],
    x_test: List[str],
    y_test: List[int],
    label_names: List[str],
    vocab: HindiVocabulary,
    embed_general: np.ndarray | None,
    embed_civic: np.ndarray | None,
    embed_combined: np.ndarray | None,
    models_dir: Path,
) -> Tuple[List[Dict[str, Any]], Any, Any]:
    """Train MultinomialNB, LogisticRegression, LinearSVC (Word+Char TF-IDF) & Embedding MLPs."""
    models_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    # Word + Char TF-IDF union
    vec = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000, sublinear_tf=True)),
    ])
    t0 = time.time()
    X_tr = vec.fit_transform(x_train)
    X_te = vec.transform(x_test)
    vec_time = time.time() - t0

    # 1. Multinomial NB
    t1 = time.time()
    nb = MultinomialNB(alpha=0.5)
    nb.fit(X_tr, y_train)
    results.append(evaluate_predictions(y_test, nb.predict(X_te), label_names, "Multinomial NB (Word+Char TF-IDF)", round(vec_time + time.time() - t1, 2)))

    # 2. Logistic Regression (class-weighted)
    t1 = time.time()
    lr = LogisticRegression(max_iter=400, class_weight="balanced", C=1.5)
    lr.fit(X_tr, y_train)
    results.append(evaluate_predictions(y_test, lr.predict(X_te), label_names, "Logistic Regression (Word+Char TF-IDF)", round(vec_time + time.time() - t1, 2)))

    # 3. Linear SVC (class-weighted)
    t1 = time.time()
    svm = LinearSVC(class_weight="balanced", C=1.0, max_iter=2000)
    svm.fit(X_tr, y_train)
    results.append(evaluate_predictions(y_test, svm.predict(X_te), label_names, "Linear SVM (Word+Char TF-IDF)", round(vec_time + time.time() - t1, 2)))

    with open(models_dir / "tfidf_logreg.pkl", "wb") as f:
        pickle.dump({"vectorizer": vec, "classifier": lr, "labels": label_names}, f)

    # 4. Embedding-based MLP classifiers (General vs Civic vs Combined domain ablation)
    for tag, emb in [("General Emb", embed_general), ("Civic Emb", embed_civic), ("Combined Emb", embed_combined)]:
        if emb is None:
            continue
        t1 = time.time()
        E_tr = docs_to_mean_embeddings(x_train, vocab, emb)
        E_te = docs_to_mean_embeddings(x_test, vocab, emb)
        mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=25, early_stopping=True, random_state=42)
        mlp.fit(E_tr, y_train)
        results.append(evaluate_predictions(y_test, mlp.predict(E_te), label_names, f"MLP ({tag})", round(time.time() - t1, 2)))

    return results, vec, lr
