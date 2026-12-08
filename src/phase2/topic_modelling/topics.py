"""Topic Modelling and Clustering on real Civic-Domain Hindi documents (LDA, NMF, K-Means)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score

from src.preprocessing import HINDI_STOPWORDS


def run_civic_topic_modelling(
    civic_texts: List[str],
    n_topics: int = 8,
) -> Dict[str, Any]:
    """Run LDA, NMF, and K-Means on civic Hindi documents and report silhouette & top words."""
    sw = list(HINDI_STOPWORDS)
    tfidf_vec = TfidfVectorizer(max_features=8000, min_df=5, max_df=0.6, stop_words=sw)
    X_tfidf = tfidf_vec.fit_transform(civic_texts)
    terms = tfidf_vec.get_feature_names_out()

    cnt_vec = CountVectorizer(max_features=8000, min_df=5, max_df=0.6, stop_words=sw)
    X_cnt = cnt_vec.fit_transform(civic_texts)
    cnt_terms = cnt_vec.get_feature_names_out()

    # 1. NMF
    nmf = NMF(n_components=n_topics, random_state=42, max_iter=200)
    W_nmf = nmf.fit_transform(X_tfidf)
    nmf_topics = []
    for k, comp in enumerate(nmf.components_):
        top_idx = np.argsort(-comp)[:10]
        nmf_topics.append({"topic_id": k, "top_words": [str(terms[i]) for i in top_idx]})

    # 2. LDA
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=15, learning_method="online")
    W_lda = lda.fit_transform(X_cnt)
    lda_topics = []
    for k, comp in enumerate(lda.components_):
        top_idx = np.argsort(-comp)[:10]
        lda_topics.append({"topic_id": k, "top_words": [str(cnt_terms[i]) for i in top_idx]})

    # 3. K-Means
    km = KMeans(n_clusters=n_topics, random_state=42, n_init=5)
    labels = km.fit_predict(X_tfidf)
    sil = float(silhouette_score(X_tfidf, labels, sample_size=min(2000, len(civic_texts)), random_state=42))
    cluster_sizes = {str(k): int((labels == k).sum()) for k in range(n_topics)}

    return {
        "num_civic_documents": len(civic_texts),
        "n_topics": n_topics,
        "nmf_topics": nmf_topics,
        "lda_topics": lda_topics,
        "kmeans_silhouette_score": round(sil, 4),
        "kmeans_cluster_sizes": cluster_sizes,
    }
