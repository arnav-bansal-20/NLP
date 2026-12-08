"""Comprehensive unit tests for CivicLens Phase 2 modules."""

import numpy as np
import torch

from src.phase2.embeddings.cbow import CBOWDataset
from src.phase2.embeddings.fasttext import FastTextModel, extract_char_ngrams
from src.phase2.embeddings.skipgram import SkipGramDataset
from src.phase2.language_models.neural import NeuralLanguageModel, build_lm_batches
from src.phase2.language_models.ngram import StatisticalNGramLM
from src.phase2.ner.crf import evaluate_ner_spans, extract_civic_entities_rule_based, extract_spans
from src.phase2.similarity.entity_aware import compare_complaints_entity_aware
from src.phase2.uncertainty.calibration import compute_ece, fit_temperature_scaling
from src.phase2.urgency.contextual_model import assess_urgency_decision_support, extract_urgency_context_features
from src.phase2.vocabulary import BOS_IDX, EOS_IDX, PAD_IDX, UNK_IDX, HindiVocabulary


def test_vocabulary_and_oov():
    vocab = HindiVocabulary(max_size=10, min_freq=1)
    vocab.build_from_tokens([["पानी", "बिजली", "पानी", "सड़क"]])
    assert vocab.word2idx["<PAD>"] == PAD_IDX
    assert vocab.word2idx["<UNK>"] == UNK_IDX
    ids = vocab.encode(["पानी", "अज्ञातशब्द"], add_bos=True, add_eos=True)
    assert ids[0] == BOS_IDX and ids[-1] == EOS_IDX
    assert ids[2] == UNK_IDX


def test_cbow_and_skipgram_datasets():
    seqs = [[4, 5, 6, 7, 8, 9, 4, 5]]
    counts = np.array([0, 0, 0, 0, 10, 10, 10, 10, 10, 10], dtype=np.int64)
    cbow_ds = CBOWDataset(seqs, counts, window_size=2, subsample_t=1.0, max_pairs=50)
    sg_ds = SkipGramDataset(seqs, counts, window_size=2, subsample_t=1.0, max_pairs=50)
    assert len(cbow_ds) > 0
    assert len(sg_ds) > 0


def test_fasttext_subword_and_oov():
    ngs = extract_char_ngrams("बिजली", min_n=3, max_n=5)
    assert "<बि" in ngs
    model = FastTextModel(vocab_size=20, embed_dim=16, num_buckets=500)
    vec = model.encode_oov_word("विद्युतीकरण")
    assert vec.shape == (16,)
    assert float(np.linalg.norm(vec)) > 0.0


def test_ngram_lm_probability_and_perplexity():
    lm = StatisticalNGramLM(order=2, alpha=0.1)
    seqs = [[4, 5, 6], [4, 5, 7], [4, 6, 7]]
    lm.fit(seqs, vocab_size=10)
    probs = [lm.prob((4,), w) for w in range(10)]
    assert abs(sum(probs) - 1.0) < 1e-4
    ev = lm.evaluate([[4, 5, 6]])
    assert ev["perplexity"] >= 1.0


def test_neural_lm_output_dimensions():
    tr_x, tr_y = build_lm_batches([[4, 5, 6, 7, 8, 9]], seq_len=5)
    model = NeuralLanguageModel(vocab_size=15, embed_dim=16, hidden_dim=32, arch="lstm")
    logits, _ = model(tr_x)
    assert logits.shape == (tr_x.size(0), 5, 15)


def test_ner_spans_and_civic_rules():
    toks = ["दिल्ली", "में", "राम", "कुमार", "गए"]
    gold = ["B-LOC", "O", "B-PER", "I-PER", "O"]
    spans = extract_spans(toks, gold)
    assert (0, 1, "LOC") in spans
    assert (2, 4, "PER") in spans
    ev = evaluate_ner_spans([toks], [gold], [gold])
    assert ev["f1"] == 1.0
    rule_ents = extract_civic_entities_rule_based("अस्पताल में पिछले तीन दिनों से पानी नहीं है।")
    types = {e["type"] for e in rule_ents}
    assert "DURATION" in types and "FACILITY" in types


def test_urgency_negation_and_context():
    f_crit = extract_urgency_context_features("अस्पताल में बिजली नहीं आ रही है और मरीजों की जान खतरे में है।")
    f_neg = extract_urgency_context_features("सड़क की मरम्मत हो चुकी है, अब कोई खतरा नहीं है।")
    assert f_crit["negated_risk_detected"] is False
    assert f_neg["negated_risk_detected"] is True
    assert assess_urgency_decision_support("अस्पताल में बिजली नहीं आ रही है और मरीजों की जान खतरे में है।")["predicted_urgency"] == "Critical"


def test_entity_aware_similarity_location_contrast():
    s1 = "रोहिणी सेक्टर 5 में पानी नहीं आ रहा है।"
    s_same = "रोहिणी के सेक्टर पाँच में जल आपूर्ति बंद है।"
    s_diff = "मुंबई के अंधेरी क्षेत्र में पानी नहीं आ रहा है।"
    res_same = compare_complaints_entity_aware(s1, s_same)
    res_diff = compare_complaints_entity_aware(s1, s_diff)
    assert res_same["location_compatibility"] == "compatible"
    assert res_diff["location_compatibility"] == "conflict"
    assert res_same["entity_aware_score"] > res_diff["entity_aware_score"]


def test_duplicate_domain_mismatch_and_sector_numbers():
    w1 = "रोहिणी के सेक्टर पाँच में नलों से पानी नहीं आ रहा है।"
    w_same_sector = "दिल्ली के रोहिणी सेक्टर 5 में पानी की आपूर्ति बंद है।"
    w_diff_sector = "दिल्ली के रोहिणी सेक्टर 11 में पानी की आपूर्ति बंद है।"
    e_elec = "रोहिणी सेक्टर 5 में सुबह से बिजली नहीं आ रही है।"
    w_resolved = "रोहिणी सेक्टर 5 में पानी की समस्या का समाधान हो गया।"

    assert compare_complaints_entity_aware(w1, w_same_sector)["location_compatibility"] == "compatible"
    assert compare_complaints_entity_aware(w1, w_diff_sector)["location_compatibility"] == "conflict"
    assert compare_complaints_entity_aware(w1, e_elec)["status"] == "unrelated_or_distinct"
    assert compare_complaints_entity_aware(w1, w_resolved)["status"] == "unrelated_or_distinct"


def test_calibration_ece_and_temperature():
    logits = np.array([[3.0, 0.5, 0.1], [0.2, 2.5, 0.3], [0.1, 0.2, 2.0]])
    labels = np.array([0, 1, 2])
    temp = fit_temperature_scaling(logits, labels)
    assert 0.1 <= temp <= 10.0
    ece = compute_ece(np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]), labels)
    assert 0.0 <= ece <= 1.0
