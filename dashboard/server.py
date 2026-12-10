"""CivicLens Local Web Server (Starlette + Uvicorn) on 127.0.0.1:8888."""

from __future__ import annotations

import csv
import io
import json
import pickle
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.auth import authenticate_authority, create_jwt, init_authority_users, register_authority_user, verify_jwt
from dashboard.db import clear_all_complaints, init_db, insert_complaint, list_complaints, save_validated_annotation
from src.phase2.embeddings.evaluation import nearest_neighbors
from src.phase2.language_models.generation import predict_next_words_neural
from src.phase2.language_models.neural import NeuralLanguageModel
from src.phase2.ner.crf import extract_civic_entities_rule_based, extract_spans, word2features
from src.phase2.similarity.entity_aware import compare_complaints_entity_aware, infer_civic_category
from src.phase2.urgency.contextual_model import assess_urgency_decision_support
from src.phase2.utils import load_checkpoint
from src.phase2.vocabulary import HindiVocabulary
from src.preprocessing import clean_unicode_and_formatting, remove_web_noise_and_emojis
from src.sentence_segmentation import segment_hindi_sentences
from src.tokenizer import devanagari_char_ratio, tokenize_general

P1_JSON = ROOT / "results" / "json"
P2_JSON = ROOT / "results" / "phase2" / "json"
MODELS_DIR = ROOT / "models"


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_vocab() -> HindiVocabulary | None:
    p = MODELS_DIR / "vocab_20k.json"
    return HindiVocabulary.load(p) if p.exists() else None


@lru_cache(maxsize=4)
def get_emb(name: str) -> np.ndarray | None:
    p = MODELS_DIR / "embeddings" / name
    return np.load(p) if p.exists() else None


@lru_cache(maxsize=1)
def get_crf() -> Any:
    p = MODELS_DIR / "ner" / "crf_wikiann.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def get_neural_lm() -> NeuralLanguageModel | None:
    p = MODELS_DIR / "language_models" / "lstm_skipgram.pt"
    if not p.exists():
        return None
    ckpt = load_checkpoint(p, map_location="cpu")
    m = NeuralLanguageModel(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        arch=ckpt["arch"],
    )
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def _run_full_pipeline_trace(text: str, ward: str = "") -> Dict[str, Any]:
    full_text = f"{text} ({ward})" if ward else text
    s1 = clean_unicode_and_formatting(full_text)
    s2 = remove_web_noise_and_emojis(s1)
    toks = tokenize_general(s2)
    sents = segment_hindi_sentences(s2)
    deva_ratio = round(devanagari_char_ratio(s2), 4)
    urg = assess_urgency_decision_support(s2)

    crf = get_crf()
    crf_tags = []
    learned_ents = []
    if crf is not None and toks:
        crf_tags = crf.predict_single([word2features(toks, i) for i in range(len(toks))])
        learned_ents = [{"text": " ".join(toks[s:e]), "type": t, "source": "CRF"} for s, e, t in sorted(extract_spans(toks, crf_tags))]
    rule_ents = extract_civic_entities_rule_based(s2)
    entities = learned_ents + rule_ents

    return {
        "cleaned_text": s2,
        "devanagari_ratio": deva_ratio,
        "tokens": toks,
        "sentences": sents,
        "bio_tags": list(zip(toks, crf_tags)) if crf_tags else [],
        "entities": entities,
        "urgency": urg,
    }


def require_authority(request: Request) -> Dict[str, Any] | None:
    auth_hdr = request.headers.get("authorization") or ""
    token = ""
    if auth_hdr.lower().startswith("bearer "):
        token = auth_hdr[7:].strip()
    elif request.query_params.get("token"):
        token = request.query_params["token"].strip()
    return verify_jwt(token) if token else None


async def api_login(request: Request) -> JSONResponse:
    body = await request.json()
    email = (body.get("email") or body.get("username") or "").strip()
    password = body.get("password") or ""
    user = authenticate_authority(email, password)
    if not user:
        return JSONResponse({"error": "Invalid email or password"}, status_code=401)
    token = create_jwt(user["email"], role=user["role"])
    return JSONResponse({"access_token": token, "token_type": "Bearer", "user": user})


async def api_register(request: Request) -> JSONResponse:
    body = await request.json()
    email = (body.get("email") or body.get("username") or "").strip()
    password = body.get("password") or ""
    display_name = (body.get("display_name") or "").strip()
    try:
        user = register_authority_user(email, password, display_name)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    token = create_jwt(user["email"], role=user["role"])
    return JSONResponse({"access_token": token, "token_type": "Bearer", "user": user}, status_code=201)


async def api_me(request: Request) -> JSONResponse:
    claims = require_authority(request)
    if not claims:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return JSONResponse({"email": claims["sub"], "role": claims["role"]})


async def index(request: Request) -> FileResponse:
    return FileResponse(Path(__file__).parent / "index.html")


async def api_overview(request: Request) -> JSONResponse:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return JSONResponse(
        {
            "phase1": {
                "raw": _read_json(P1_JSON / "raw_type_token_statistics.json"),
                "cleaned": _read_json(P1_JSON / "cleaned_type_token_statistics.json"),
                "coverage": _read_json(P1_JSON / "cleaned_coverage.json"),
                "audit": _read_json(P1_JSON / "preprocessing_audit.json"),
                "zipf": _read_json(P1_JSON / "cleaned_zipf_stats.json"),
                "heaps": _read_json(P1_JSON / "cleaned_heaps_stats.json"),
                "sentences": _read_json(P1_JSON / "sentence_length_stats.json"),
                "seg_eval": _read_json(P1_JSON / "sentence_segmentation_eval.json"),
                "word_length": _read_json(P1_JSON / "cleaned_word_length_stats.json"),
                "domain_matched": _read_json(P1_JSON / "domain_comparison_size_matched.json"),
                "corpus_size": _read_json(P1_JSON / "corpus_size_experiment.json"),
            },
            "phase2": {
                "vocab": _read_json(P2_JSON / "vocabulary_analysis.json"),
                "embeddings": _read_json(P2_JSON / "embedding_evaluation.json"),
                "lms": _read_json(P2_JSON / "language_model_evaluation.json"),
                "ner": _read_json(P2_JSON / "ner_evaluation.json"),
                "classification": _read_json(P2_JSON / "classification_evaluation.json"),
                "similarity": _read_json(P2_JSON / "similarity_evaluation.json"),
                "topics": _read_json(P2_JSON / "topic_modelling.json"),
                "observations": _read_json(P2_JSON / "phase2_observations.json"),
            },
        }
    )


async def api_figure(request: Request) -> Response:
    claims = require_authority(request)
    if not claims or claims.get("role") != "admin":
        return JSONResponse({"error": "Admin access required"}, status_code=403)
    phase = request.path_params["phase"]
    fname = Path(request.path_params["fname"]).name
    base = (ROOT / "results" / "figures") if phase == "p1" else (ROOT / "results" / "phase2" / "figures")
    fpath = base / fname
    if not fpath.exists():
        return JSONResponse({"error": "Figure not found"}, status_code=404)
    return FileResponse(fpath)


async def api_analyse(request: Request) -> JSONResponse:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    body = await request.json()
    text = (body.get("text") or "").strip()
    ward = (body.get("ward") or "").strip()
    if not text:
        return JSONResponse({"error": "Empty complaint text"}, status_code=400)

    trace = _run_full_pipeline_trace(text, ward)
    urg = trace["urgency"]
    rec = insert_complaint(
        text=text,
        ward=ward,
        urgency=urg["predicted_urgency"],
        manual_review=urg["manual_review_recommended"],
        negated_risk=urg["contextual_features"]["negated_risk_detected"],
        entities=trace["entities"],
        source_file="manual_input",
    )
    return JSONResponse(
        {
            "id": rec["id"],
            "public_id": rec["public_id"],
            "text": text,
            "ward": ward,
            "urgency": urg,
            "entities": trace["entities"],
            "pipeline_trace": trace,
        }
    )


def _analyze_and_store_rows(rows_in: List[Dict[str, str]], source_file: str) -> List[Dict[str, Any]]:
    results = []
    for item in rows_in:
        line = item["text"].strip()
        ward = item.get("ward", "").strip()
        if not line:
            continue
        trace = _run_full_pipeline_trace(line, ward)
        urg = trace["urgency"]
        rec = insert_complaint(
            text=line,
            ward=ward,
            urgency=urg["predicted_urgency"],
            manual_review=urg["manual_review_recommended"],
            negated_risk=urg["contextual_features"]["negated_risk_detected"],
            entities=trace["entities"],
            source_file=source_file,
        )
        results.append(
            {
                "id": rec["id"],
                "public_id": rec["public_id"],
                "text": line,
                "ward": ward,
                "urgency": urg["predicted_urgency"],
                "manual_review": urg["manual_review_recommended"],
                "negated_risk": urg["contextual_features"]["negated_risk_detected"],
                "entities": trace["entities"],
            }
        )
    return results


async def api_upload(request: Request) -> JSONResponse:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    form = await request.form()
    up_file = form.get("file")
    if up_file is None:
        return JSONResponse({"error": "No file uploaded"}, status_code=400)
    raw_bytes = await up_file.read()
    content = raw_bytes.decode("utf-8", errors="replace")
    fname = getattr(up_file, "filename", "uploaded.txt") or "uploaded.txt"

    rows_in: List[Dict[str, str]] = []
    if fname.lower().endswith(".csv"):
        reader = csv.DictReader(io.StringIO(content))
        for row in reader:
            txt = (row.get("text") or row.get("complaint") or (list(row.values())[0] if row else "") or "").strip()
            ward = (row.get("ward") or row.get("location") or "").strip()
            if txt:
                rows_in.append({"text": txt, "ward": ward})
    elif fname.lower().endswith(".jsonl"):
        for line in content.splitlines():
            if line.strip():
                obj = json.loads(line)
                txt = (obj.get("text") or obj.get("complaint") or "").strip()
                ward = (obj.get("ward") or obj.get("location") or "").strip()
                if txt:
                    rows_in.append({"text": txt, "ward": ward})
    else:
        for line in content.splitlines():
            if line.strip():
                rows_in.append({"text": line.strip(), "ward": ""})

    results = _analyze_and_store_rows(rows_in[:200], source_file=fname)
    return JSONResponse({"filename": fname, "stored_count": len(results), "results": results})


async def api_complaints(request: Request) -> JSONResponse:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    only_pending = request.query_params.get("pending") == "1"
    return JSONResponse({"complaints": list_complaints(limit=500, only_pending_review=only_pending)})


async def api_clear_complaints(request: Request) -> JSONResponse:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    clear_all_complaints()
    return JSONResponse({"ok": True})


async def api_save_label(request: Request) -> JSONResponse:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    body = await request.json()
    save_validated_annotation(int(body["id"]), body.get("category", ""), body.get("urgency", ""))
    return JSONResponse({"ok": True})


async def api_export_annotations(request: Request) -> Response:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    items = [c for c in list_complaints(limit=1000) if c.get("review_status") == "reviewed"]
    buf = io.StringIO()
    for c in items:
        buf.write(json.dumps({"public_id": c["public_id"], "text": c["text"], "validated_category": c["validated_category"], "validated_urgency": c["validated_urgency"]}, ensure_ascii=False) + "\n")
    return Response(buf.getvalue(), media_type="application/jsonl", headers={"Content-Disposition": "attachment; filename=validated_annotations.jsonl"})


DEPT_LABELS = {
    "water_supply": "जल आपूर्ति (Water Supply)",
    "electricity": "विद्युत (Electricity)",
    "roads_infrastructure": "सड़क एवं परिवहन (Roads)",
    "sanitation": "स्वच्छता (Sanitation)",
    "healthcare": "स्वास्थ्य (Healthcare)",
    None: "अन्य (Other)",
}


def _resolve_department(item: Dict[str, Any]) -> str:
    if item.get("validated_category"):
        return item["validated_category"]
    cat = infer_civic_category(item["text"])
    return DEPT_LABELS.get(cat, "अन्य (Other)")


async def api_emerging_summary(request: Request) -> JSONResponse:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    status_f = request.query_params.get("status", "all")
    loc_f = (request.query_params.get("location") or "").strip()
    dept_f = request.query_params.get("department", "all")
    urg_f = request.query_params.get("urgency", "all")

    items = list_complaints(limit=500)
    for it in items:
        it["_dept"] = _resolve_department(it)

    if status_f == "pending":
        items = [x for x in items if x["review_status"] == "pending"]
    elif status_f == "reviewed":
        items = [x for x in items if x["review_status"] == "reviewed"]
    if loc_f:
        items = [x for x in items if loc_f in (x.get("ward") or "") or loc_f in x["text"]]
    if dept_f != "all":
        items = [x for x in items if x["_dept"] == dept_f]
    if urg_f != "all":
        items = [x for x in items if x["urgency"] == urg_f]

    urg_counts = Counter(x["urgency"] for x in items)
    dept_counts = Counter(x["_dept"] for x in items)
    loc_counts = Counter(x["ward"] for x in items if x.get("ward"))
    ent_counts = Counter(e["type"] for x in items for e in x.get("entities", []))
    crit_high = urg_counts.get("Critical", 0) + urg_counts.get("High", 0)

    return JSONResponse(
        {
            "total_reports": len(items),
            "pending_count": sum(1 for x in items if x["review_status"] == "pending"),
            "reviewed_count": sum(1 for x in items if x["review_status"] == "reviewed"),
            "critical_high": crit_high,
            "most_frequent_department": dept_counts.most_common(1)[0][0] if dept_counts else "N/A",
            "top_location": loc_counts.most_common(1)[0][0] if loc_counts else "N/A",
            "department_distribution": dict(dept_counts.most_common()),
            "urgency_distribution": dict(urg_counts),
            "location_distribution": dict(loc_counts.most_common(8)),
            "entity_distribution": dict(ent_counts.most_common(8)),
            "critical_items": [x["text"][:90] for x in items if x["urgency"] in ("Critical", "High")][:5],
        }
    )


async def api_duplicate_search(request: Request) -> JSONResponse:
    if not require_authority(request):
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    body = await request.json()
    query_text = (body.get("text") or "").strip()
    if not query_text:
        return JSONResponse({"error": "Complaint text required"}, status_code=400)

    vocab = get_vocab()
    emb = get_emb("skipgram_combined.npy")
    stored = list_complaints(limit=500)
    matches = []
    for item in stored:
        stored_full = f"{item['text']} ({item['ward']})" if item.get("ward") else item["text"]
        comp = compare_complaints_entity_aware(query_text, stored_full, vocab, emb)
        # Only return genuine duplicate candidates or related civic issues (never unrelated_or_distinct)
        if comp["status"] in ("potential_duplicate_incident", "related_insufficient_location"):
            matches.append(
                {
                    "id": item["id"],
                    "public_id": item["public_id"],
                    "text": item["text"],
                    "category_a": comp["category_a"],
                    "category_b": comp["category_b"],
                    "entity_aware_score": comp["entity_aware_score"],
                    "semantic_embedding_similarity": comp["semantic_embedding_similarity"],
                    "location_compatibility": comp["location_compatibility"],
                    "status": comp["status"],
                }
            )
    matches.sort(key=lambda x: -x["entity_aware_score"])
    return JSONResponse({"total_searched": len(stored), "matches": matches})


init_db()
init_authority_users()

async def api_health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/health", api_health),
        Route("/api/login", api_login, methods=["POST"]),
        Route("/api/register", api_register, methods=["POST"]),
        Route("/api/me", api_me),
        Route("/api/overview", api_overview),
        Route("/api/figure/{phase}/{fname}", api_figure),
        Route("/api/analyse", api_analyse, methods=["POST"]),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/api/complaints", api_complaints),
        Route("/api/complaints/clear", api_clear_complaints, methods=["POST"]),
        Route("/api/review", api_save_label, methods=["POST"]),
        Route("/api/annotations/export", api_export_annotations),
        Route("/api/emerging", api_emerging_summary),
        Route("/api/duplicate_search", api_duplicate_search, methods=["POST"]),
    ]
)

if __name__ == "__main__":
    host = os.environ.get("CIVICLENS_HOST", "127.0.0.1")
    port = int(os.environ.get("CIVICLENS_PORT", "8888"))
    uvicorn.run(app, host=host, port=port, log_level="info")
