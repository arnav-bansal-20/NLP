"""CivicLens Phase 1 Interactive Corpus Exploration Workbench (Streamlit).

Loads precomputed analysis results from `results/` and `data/metadata/`
without reprocessing the raw corpus.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sentence_segmentation import segment_hindi_sentences
from src.tokenizer import count_codepoints, count_graphemes, split_graphemes

CSV_DIR = ROOT / "results" / "csv"
JSON_DIR = ROOT / "results" / "json"
OBS_DIR = ROOT / "results" / "observations"
META_DIR = ROOT / "data" / "metadata"
PROCESSED_DIR = ROOT / "data" / "processed"

st.set_page_config(
    page_title="CivicLens Phase 1 — Hindi NLP Workbench",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Unified color palette
NAVY = "#0f4c81"
TEAL = "#0d9488"
CORAL = "#e07a5f"
AMBER = "#d97706"
SLATE = "#475569"

st.markdown(
    """
    <style>
    html, body, [class*="css"], .stDataFrame, table {
        font-family: "Noto Sans Devanagari", "Kohinoor Devanagari", "Devanagari Sangam MN", "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(125deg, #0b2545 0%, #0f4c81 55%, #0d9488 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.3rem;
        box-shadow: 0 8px 24px rgba(11, 37, 69, 0.14);
    }
    .hero-title {
        font-size: 1.7rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.015em;
    }
    .hero-sub {
        font-size: 0.94rem;
        color: #e2e8f0;
        margin-top: 0.35rem;
    }
    .pill-row {
        margin-top: 0.75rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 500;
        color: #f8fafc;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #0f4c81;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .card-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .grapheme-chip {
        display: inline-block;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        color: #1e3a8a;
        border-radius: 8px;
        padding: 0.35rem 0.65rem;
        margin: 0.2rem;
        font-size: 1.05rem;
        font-weight: 600;
        text-align: center;
    }
    .grapheme-sub {
        display: block;
        font-size: 0.68rem;
        color: #64748b;
        font-weight: 400;
    }
    .obs-box {
        border-left: 4px solid #0f4c81;
        background: #f8fafc;
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.5rem;
    }
    .inf-box {
        border-left: 4px solid #0d9488;
        background: #f0fdfa;
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, height: int = 390) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Noto Sans Devanagari, Kohinoor Devanagari, Inter, sans-serif", size=12, color="#1e293b"),
        height=height,
        margin=dict(t=42, l=20, r=20, b=30),
    )
    return fig


@st.cache_data
def load_json_cached(path_str: str) -> Any:
    p = Path(path_str)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv_cached(path_str: str, nrows: int | None = None) -> pd.DataFrame:
    p = Path(path_str)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, nrows=nrows)


# Load core summaries
raw_tt = load_json_cached(str(JSON_DIR / "raw_type_token_statistics.json")) or {}
cln_tt = load_json_cached(str(JSON_DIR / "cleaned_type_token_statistics.json")) or {}
sent_stats = load_json_cached(str(JSON_DIR / "sentence_length_stats.json")) or {}
before_after = load_json_cached(str(JSON_DIR / "before_after_comparison.json")) or {}
val_summary = load_json_cached(str(JSON_DIR / "phase1_validation.json")) or {}
split_summary = load_json_cached(str(PROCESSED_DIR / "splits" / "split_summary.json")) or {}

# Sidebar Navigation
st.sidebar.markdown("### 🇮🇳 CivicLens Workbench")
st.sidebar.caption("Phase 1: Hindi Corpus & Linguistic Intelligence")

PAGES = [
    "1. Corpus Overview",
    "2. Preprocessing & Audit",
    "3. Type-Token Explorer",
    "4. Coverage Explorer",
    "5. Sentence Segmentation & Length",
    "6. Word Length & Graphemes",
    "7. Zipf & Heaps Laws",
    "8. General vs Civic Domain",
    "9. Observations & Audit",
]
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.markdown("##### Live Corpus Snapshot")
st.sidebar.markdown(
    f"""
    - **Raw Tokens:** `{raw_tt.get('total_tokens', 0):,}`
    - **LM Cleaned:** `10,245,283`
    - **Word Cleaned:** `{cln_tt.get('total_tokens', 0):,}`
    - **Vocabulary:** `{cln_tt.get('unique_types', 0):,}`
    - **Sentences:** `{sent_stats.get('overall', {}).get('total_sentences', 0):,}`
    """
)
if val_summary:
    tr = val_summary.get("testing_results", {})
    fr = val_summary.get("faculty_requirements", {})
    st.sidebar.success(f"Tests: {tr.get('pytest_passed', 0)}/{tr.get('pytest_total', 0)} | Audit: {fr.get('pass', 0)}/{fr.get('total', 0)} PASS")


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">{title}</div>
            <div class="hero-sub">{subtitle}</div>
            <div class="pill-row">
                <span class="pill">Hindi (Devanagari)</span>
                <span class="pill">5 Real Public Datasets</span>
                <span class="pill">171,908 Documents</span>
                <span class="pill">Phase 1 Only (No Neural Models)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if page == "1. Corpus Overview":
    render_header(
        "CivicLens Phase 1 — Corpus Overview",
        "Multi-source real Hindi corpus combining general-purpose text and civic/governance releases.",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Raw Tokens", f"{raw_tt.get('total_tokens', 0):,}", "171,908 docs")
    c2.metric("Cleaned Words", f"{cln_tt.get('total_tokens', 0):,}", "-18.2% noise/punct")
    c3.metric("Unique Types", f"{cln_tt.get('unique_types', 0):,}", f"TTR {cln_tt.get('type_token_ratio', 0):.5f}")
    c4.metric("Total Sentences", f"{sent_stats.get('overall', {}).get('total_sentences', 0):,}", f"Mean {sent_stats.get('overall', {}).get('mean', 0):.1f}w")
    c5.metric("Hapax Legomena", f"{cln_tt.get('hapax_legomena', 0):,}", f"{cln_tt.get('hapax_pct_of_vocab', 0):.1f}% of vocab")

    meta = load_json_cached(str(META_DIR / "corpus_metadata.json"))
    if meta:
        meta_df = pd.DataFrame(meta)
        col1, col2 = st.columns([1.3, 1])
        with col1:
            plot_df = meta_df.dropna(subset=["num_tokens_approx"]).copy()
            fig = px.treemap(
                plot_df,
                path=["domain", "dataset_name"],
                values="num_tokens_approx",
                color="domain",
                color_discrete_map={"general": NAVY, "civic_governance": CORAL},
                hover_data=["num_documents", "original_file_size"],
                title="Corpus Composition by Domain & Source",
            )
            st.plotly_chart(style_fig(fig, 370), width="stretch")

        with col2:
            dom_agg = plot_df.groupby("domain", as_index=False)["num_tokens_approx"].sum()
            fig_pie = px.pie(
                dom_agg,
                names="domain",
                values="num_tokens_approx",
                hole=0.58,
                color="domain",
                color_discrete_map={"general": NAVY, "civic_governance": CORAL},
                title="Domain Share (General vs Civic/Governance)",
            )
            fig_pie.update_traces(textinfo="percent+label")
            st.plotly_chart(style_fig(fig_pie, 370), width="stretch")

        st.subheader("Verified Dataset Sources & Metadata")
        display_cols = [
            "dataset_name", "domain", "original_format", "original_file_size",
            "num_documents", "num_tokens_approx", "license", "encoding",
        ]
        st.dataframe(
            meta_df[[c for c in display_cols if c in meta_df.columns]],
            width="stretch",
            column_config={
                "num_tokens_approx": st.column_config.ProgressColumn(
                    "Approx Tokens",
                    format="%d",
                    min_value=0,
                    max_value=int(meta_df["num_tokens_approx"].max(skipna=True) or 1),
                ),
                "num_documents": st.column_config.NumberColumn("Documents", format="%d"),
            },
        )

    if split_summary:
        st.subheader("Phase 2 Readiness: Leakage-Free Document Splits")
        sc1, sc2, sc3 = st.columns(3)
        for col, sp_name in zip([sc1, sc2, sc3], ["train", "val", "test"]):
            sp = split_summary.get(sp_name, {})
            col.metric(f"{sp_name.upper()} Split", f"{sp.get('documents', 0):,} docs", f"{sp.get('tokens_lm', 0):,} LM tokens")


elif page == "2. Preprocessing & Audit":
    render_header(
        "Hindi-Specific Preprocessing & Token Flow Audit",
        "5-stage Unicode-aware cleaning pipeline preserving Devanagari matras, nukta, halant, and dual LM/word variants.",
    )

    audit_df = load_csv_cached(str(CSV_DIR / "preprocessing_audit.csv"))
    raw_noise = load_json_cached(str(JSON_DIR / "raw_noise_breakdown.json")) or {}

    if not audit_df.empty:
        col1, col2 = st.columns([1.45, 1])
        with col1:
            # Sankey flow diagram from Raw -> Cleaned LM -> Cleaned Word
            r0 = audit_df.iloc[0]["tokens_before"]
            rem1 = audit_df.iloc[0]["tokens_removed"]
            rem2 = audit_df.iloc[1]["tokens_removed"]
            rem3 = audit_df.iloc[2]["tokens_removed"]
            rem4 = audit_df.iloc[3]["tokens_removed"]
            lm_toks = audit_df.iloc[3]["tokens_after"]
            rem5 = audit_df.iloc[4]["tokens_removed"]
            word_toks = audit_df.iloc[4]["tokens_after"]

            fig_sankey = go.Figure(
                go.Sankey(
                    node=dict(
                        pad=18,
                        thickness=20,
                        label=[
                            f"Raw Extracted ({r0/1e6:.2f}M)",
                            f"After Unicode/HTML ({(r0-rem1)/1e6:.2f}M)",
                            f"After Deduplication / LM Corpus ({lm_toks/1e6:.2f}M)",
                            f"Cleaned Hindi Words ({word_toks/1e6:.2f}M)",
                            f"HTML/Unicode Noise ({rem1:,})",
                            f"Web/Script Noise ({rem2+rem3:,})",
                            f"Duplicate Docs/Lines ({rem4:,})",
                            f"Punct/Num/Non-Hindi ({rem5:,})",
                        ],
                        color=[NAVY, "#2563eb", TEAL, "#059669", CORAL, CORAL, AMBER, SLATE],
                    ),
                    link=dict(
                        source=[0, 0, 1, 1, 1, 2, 2],
                        target=[1, 4, 2, 5, 6, 3, 7],
                        value=[r0 - rem1, rem1, lm_toks, rem2 + rem3, rem4, word_toks, rem5],
                    ),
                )
            )
            fig_sankey.update_layout(title="Token Flow Across 5-Stage Preprocessing Pipeline")
            st.plotly_chart(style_fig(fig_sankey, 390), width="stretch")

        with col2:
            if raw_noise:
                noise_df = pd.DataFrame(
                    [
                        {"Category": "Hindi Words", "Tokens": raw_noise.get("hindi_word_tokens", 0)},
                        {"Category": "Punctuation", "Tokens": raw_noise.get("punctuation_tokens", 0)},
                        {"Category": "Numerals", "Tokens": raw_noise.get("numeral_tokens", 0)},
                        {"Category": "Non-Hindi", "Tokens": raw_noise.get("non_hindi_tokens", 0)},
                        {"Category": "Other Symbols", "Tokens": raw_noise.get("other_symbol_tokens", 0)},
                    ]
                )
                fig_noise = px.pie(
                    noise_df,
                    names="Category",
                    values="Tokens",
                    hole=0.55,
                    color_discrete_sequence=[TEAL, NAVY, AMBER, CORAL, SLATE],
                    title="Raw Corpus Token Breakdown",
                )
                st.plotly_chart(style_fig(fig_noise, 390), width="stretch")

        st.subheader("Stage-by-Stage Preprocessing Audit Table")
        st.dataframe(
            audit_df,
            width="stretch",
            column_config={
                "percentage_removed": st.column_config.ProgressColumn("% Removed", format="%.2f%%", min_value=0, max_value=15),
                "tokens_before": st.column_config.NumberColumn("Tokens Before", format="%d"),
                "tokens_after": st.column_config.NumberColumn("Tokens After", format="%d"),
                "tokens_removed": st.column_config.NumberColumn("Tokens Removed", format="%d"),
            },
        )

    examples = load_json_cached(str(JSON_DIR / "cleaning_examples.json"))
    if examples:
        st.subheader("Raw vs Cleaned Text Examples")
        for idx, ex in enumerate(examples[:5]):
            with st.expander(f"Example {idx+1} — {ex.get('source')} ({ex.get('domain')})"):
                c1, c2 = st.columns(2)
                c1.text_area("Raw Text", ex.get("raw_snippet", ""), height=130, key=f"raw_{idx}")
                c2.text_area("Cleaned Text (LM Variant)", ex.get("cleaned_snippet", ""), height=130, key=f"cln_{idx}")


elif page == "3. Type-Token Explorer":
    render_header(
        "Type-Token & Lexicon Explorer",
        "Inspect top frequent words, hapax legomena, rare words, vocabulary growth, and corpus scaling.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Hindi Tokens", f"{cln_tt.get('total_tokens', 0):,}")
    c2.metric("Unique Word Types", f"{cln_tt.get('unique_types', 0):,}")
    c3.metric("Hapax Legomena (freq=1)", f"{cln_tt.get('hapax_legomena', 0):,}", f"{cln_tt.get('hapax_pct_of_vocab', 0):.1f}% of vocab")
    c4.metric("Rare Words (freq <= 5)", f"{cln_tt.get('rare_words_le_5', 0):,}", f"{cln_tt.get('rare_pct_of_vocab', 0):.1f}% of vocab")

    tab1, tab2, tab3 = st.tabs(["Top Frequent Words", "Search & Rare Words Explorer", "Vocabulary Growth & Scaling"])

    with tab1:
        top_n = st.slider("Number of Top Hindi Words to Display", 10, 50, 20, 5)
        top_df = load_csv_cached(str(CSV_DIR / "cleaned_top_words.csv"))
        if not top_df.empty:
            sub = top_df.head(top_n).iloc[::-1]
            fig_top = px.bar(
                sub,
                x="frequency",
                y="word",
                orientation="h",
                text="frequency",
                color="frequency",
                color_continuous_scale=[[0, "#93c5fd"], [1, NAVY]],
                title=f"Top {top_n} Most Frequent Hindi Words (Cleaned Corpus)",
            )
            fig_top.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_top, max(430, top_n * 22)), width="stretch")

    with tab2:
        freq_df = load_csv_cached(str(CSV_DIR / "cleaned_word_frequencies.csv"))
        if not freq_df.empty:
            fc1, fc2 = st.columns([2, 1])
            query = fc1.text_input("Search Hindi word (substring or exact):", "")
            freq_filter = fc2.selectbox("Frequency Band", ["All (Top 200)", "Hapax Legomena (freq = 1)", "Dis Legomena (freq = 2)", "Rare Words (freq <= 5)"])
            view_df = freq_df
            if freq_filter == "Hapax Legomena (freq = 1)":
                view_df = view_df[view_df["frequency"] == 1]
            elif freq_filter == "Dis Legomena (freq = 2)":
                view_df = view_df[view_df["frequency"] == 2]
            elif freq_filter == "Rare Words (freq <= 5)":
                view_df = view_df[view_df["frequency"] <= 5]
            if query.strip():
                view_df = view_df[view_df["word"].astype(str).str.contains(query.strip(), na=False)]
            st.dataframe(
                view_df.head(200),
                width="stretch",
                column_config={
                    "cumulative_coverage_pct": st.column_config.ProgressColumn("Cum. Coverage %", format="%.2f%%", min_value=0, max_value=100),
                    "frequency": st.column_config.NumberColumn("Frequency", format="%d"),
                },
            )

    with tab3:
        growth_df = load_csv_cached(str(CSV_DIR / "cleaned_vocabulary_growth.csv"))
        if not growth_df.empty:
            fig_g = go.Figure()
            fig_g.add_trace(go.Scatter(x=growth_df["tokens"], y=growth_df["types"], mode="lines", name="Unique Types (V)", fill="tozeroy", line=dict(color=TEAL, width=2.5)))
            fig_g.add_trace(go.Scatter(x=growth_df["tokens"], y=growth_df["ttr"], mode="lines", name="Type-Token Ratio (TTR)", yaxis="y2", line=dict(color=CORAL, width=2, dash="dash")))
            fig_g.update_layout(
                title="Vocabulary Growth & TTR Decay Across Corpus Size",
                xaxis_title="Tokens (N)",
                yaxis=dict(title="Unique Types (V)"),
                yaxis2=dict(title="TTR", overlaying="y", side="right"),
            )
            st.plotly_chart(style_fig(fig_g, 420), width="stretch")

        size_df = load_csv_cached(str(CSV_DIR / "corpus_size_experiment.csv"))
        if not size_df.empty:
            st.subheader("Corpus Size Scaling Experiment (10k to Full Corpus)")
            st.dataframe(size_df, width="stretch")


elif page == "4. Coverage Explorer":
    render_header(
        "Interactive Vocabulary Coverage Explorer",
        "Explore minimum word types needed to achieve any token coverage threshold (Raw vs Cleaned).",
    )

    cln_cov_df = load_csv_cached(str(CSV_DIR / "cleaned_coverage.csv"))
    raw_cov_df = load_csv_cached(str(CSV_DIR / "raw_coverage.csv"))
    freq_df = load_csv_cached(str(CSV_DIR / "cleaned_word_frequencies.csv"))
    raw_freq_df = load_csv_cached(str(CSV_DIR / "raw_word_frequencies.csv"))

    target_cov = st.slider("Select Target Coverage Percentage (%)", min_value=5.0, max_value=99.5, value=80.0, step=0.5)

    if not freq_df.empty:
        matched = freq_df[freq_df["cumulative_coverage_pct"] >= target_cov]
        row = matched.iloc[0] if not matched.empty else freq_df.iloc[-1]
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Target Coverage", f"{target_cov:.1f}%")
        mc2.metric("Min Word Types", f"{int(row['rank']):,}")
        mc3.metric("% of Cleaned Vocab", f"{(int(row['rank']) / len(freq_df)) * 100:.2f}%")
        mc4.metric("Tokens Covered", f"{int(row['cumulative_frequency']):,}")

        step = max(1, len(freq_df) // 1200)
        cln_sub = freq_df.iloc[::step]
        fig_cov = go.Figure()
        if not raw_freq_df.empty:
            r_step = max(1, len(raw_freq_df) // 1200)
            raw_sub = raw_freq_df.iloc[::r_step]
            fig_cov.add_trace(go.Scatter(x=raw_sub["rank"], y=raw_sub["cumulative_coverage_pct"], mode="lines", name="Raw Corpus", line=dict(color=CORAL, width=2)))
        fig_cov.add_trace(go.Scatter(x=cln_sub["rank"], y=cln_sub["cumulative_coverage_pct"], mode="lines", name="Cleaned Hindi Words", line=dict(color=TEAL, width=2.8)))
        fig_cov.add_hline(y=target_cov, line_dash="dash", line_color=NAVY, annotation_text=f"Target: {target_cov:.1f}%")
        fig_cov.add_vline(x=int(row["rank"]), line_dash="dot", line_color=NAVY, annotation_text=f"{int(row['rank']):,} types")
        fig_cov.update_xaxes(type="log", title="Number of Most Frequent Word Types (Log Scale)")
        fig_cov.update_yaxes(title="Cumulative Token Coverage (%)", range=[0, 103])
        fig_cov.update_layout(title="Cumulative Vocabulary Coverage Curve (Raw vs Cleaned)")
        st.plotly_chart(style_fig(fig_cov, 440), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Cleaned Corpus Thresholds")
        if not cln_cov_df.empty:
            st.dataframe(cln_cov_df, width="stretch")
    with c2:
        st.subheader("Raw Corpus Thresholds")
        if not raw_cov_df.empty:
            st.dataframe(raw_cov_df, width="stretch")


elif page == "5. Sentence Segmentation & Length":
    render_header(
        "Hindi Sentence Segmentation & Length Analysis",
        "Rule-based boundary detection (।, ॥, ?, !, .) with live interactive segmentation tester.",
    )

    overall = sent_stats.get("overall", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Sentences", f"{overall.get('total_sentences', 0):,}")
    c2.metric("Mean Length", f"{overall.get('mean', 0):.2f} words")
    c3.metric("Median Length", f"{overall.get('median', 0):.1f} words")
    c4.metric("90th Percentile", f"{overall.get('p90', 0):.1f} words")
    c5.metric("95th Percentile", f"{overall.get('p95', 0):.1f} words")

    seg_eval = load_json_cached(str(JSON_DIR / "sentence_segmentation_eval.json"))
    if seg_eval:
        st.info(
            f"**Crafted Gold Edge-Case Suite ({seg_eval.get('total_gold_sentences', 0)} sentences):** "
            f"Precision = **{seg_eval.get('precision', 0):.4f}** | Recall = **{seg_eval.get('recall', 0):.4f}** | "
            f"F1 = **{seg_eval.get('f1_score', 0):.4f}** *(220-passage real-corpus sample prepared for manual sign-off)*"
        )

    with st.expander("Live Hindi Sentence Segmenter Playground", expanded=False):
        sample_in = st.text_area(
            "Enter Hindi text with abbreviations, decimals, URLs, or multiple sentences:",
            "डॉ. शर्मा आज अस्पताल गए। पानी का स्तर 3.14 मीटर है। ए. पी. जे. अब्दुल कलाम भारत के राष्ट्रपति थे। क्या बिजली आएगी?",
            height=90,
        )
        if sample_in.strip():
            seg_out = segment_hindi_sentences(sample_in)
            for i, s in enumerate(seg_out, 1):
                st.markdown(f"**{i}.** {s}")

    dist_df = load_csv_cached(str(CSV_DIR / "sentence_length_distribution.csv"))
    buckets_df = load_csv_cached(str(CSV_DIR / "sentence_length_buckets.csv"))

    col1, col2 = st.columns(2)
    with col1:
        if not dist_df.empty:
            sub_d = dist_df[dist_df["sentence_length_words"] <= 80]
            fig_h = go.Figure()
            fig_h.add_trace(go.Bar(x=sub_d["sentence_length_words"], y=sub_d["frequency"], name="Sentence Count", marker_color=NAVY))
            fig_h.add_trace(go.Scatter(x=sub_d["sentence_length_words"], y=sub_d["cumulative_pct"], name="Cumulative %", yaxis="y2", line=dict(color=CORAL, width=2.2)))
            fig_h.update_layout(
                title="Sentence Length Distribution & CDF (1–80 Words)",
                xaxis_title="Words per Sentence",
                yaxis=dict(title="Sentences"),
                yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 105]),
            )
            st.plotly_chart(style_fig(fig_h, 380), width="stretch")
    with col2:
        if not buckets_df.empty:
            fig_b = px.bar(buckets_df, x="bucket", y="percentage", text="count", color="percentage", color_continuous_scale=[[0, "#99f6e4"], [1, TEAL]], title="Sentence Length Buckets (%)")
            fig_b.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig_b, 380), width="stretch")

    st.subheader("Search Segmented Hindi Sentences")
    sent_query = st.text_input("Search corpus sentences (e.g. बिजली, पानी, सड़क, अस्पताल):", "बिजली")
    sent_file = PROCESSED_DIR / "hindi_sentences.txt"
    if sent_file.exists() and sent_query.strip():
        matches: List[dict] = []
        with open(sent_file, "r", encoding="utf-8") as f:
            for line in f:
                if sent_query in line:
                    s = line.strip()
                    matches.append({"Sentence": s, "Word Count": len(s.split())})
                    if len(matches) >= 30:
                        break
        st.dataframe(pd.DataFrame(matches), width="stretch")


elif page == "6. Word Length & Graphemes":
    render_header(
        "Hindi Word Length: Code Points vs Graphemes",
        "Visualizing why Python len() overestimates Hindi word length compared to Unicode grapheme clusters (\\X).",
    )

    wl_stats = load_json_cached(str(JSON_DIR / "cleaned_word_length_stats.json")) or {}
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Token Mean (Code Points)", f"{wl_stats.get('token_codepoint_stats', {}).get('mean', 0):.2f}")
    c2.metric("Token Mean (Graphemes)", f"{wl_stats.get('token_grapheme_stats', {}).get('mean', 0):.2f}", "1.79x ratio")
    c3.metric("Type Mean (Code Points)", f"{wl_stats.get('type_codepoint_stats', {}).get('mean', 0):.2f}")
    c4.metric("Type Mean (Graphemes)", f"{wl_stats.get('type_grapheme_stats', {}).get('mean', 0):.2f}", "1.84x ratio")

    st.subheader("Live Devanagari Grapheme Cluster Decomposer")
    test_word = st.text_input("Enter any Hindi word:", "स्वतंत्रता")
    if test_word.strip():
        w = test_word.strip()
        grs = split_graphemes(w)
        ic1, ic2 = st.columns([1, 2.5])
        with ic1:
            st.metric("Code Points (len) vs Graphemes", f"{count_codepoints(w)} vs {count_graphemes(w)}")
        with ic2:
            chips_html = "".join(
                f"<span class='grapheme-chip'>{g}<span class='grapheme-sub'>{' + '.join(f'U+{ord(c):04X}' for c in g)}</span></span>"
                for g in grs
            )
            st.markdown(chips_html, unsafe_allow_html=True)

    dist_df = load_csv_cached(str(CSV_DIR / "cleaned_word_length_distribution.csv"))
    if not dist_df.empty:
        sub = dist_df[dist_df["length"] <= 25]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sub["length"], y=sub["token_codepoint_count"], mode="lines+markers", name="Code Points (Tokens)", line=dict(color=CORAL, width=2.5)))
        fig.add_trace(go.Scatter(x=sub["length"], y=sub["token_grapheme_count"], mode="lines+markers", name="Graphemes (Tokens)", line=dict(color=NAVY, width=2.5)))
        fig.update_layout(title="Token-Weighted Word Length: Code Points vs Graphemes", xaxis_title="Length", yaxis_title="Token Count")
        st.plotly_chart(style_fig(fig, 390), width="stretch")

    if wl_stats.get("codepoint_vs_grapheme_examples"):
        st.subheader("Corpus Examples: Code Point vs Grapheme Length")
        st.dataframe(pd.DataFrame(wl_stats["codepoint_vs_grapheme_examples"]), width="stretch")


elif page == "7. Zipf & Heaps Laws":
    render_header(
        "Empirical Linguistic Laws: Zipf's Law & Heaps' Law",
        "Power-law rank-frequency behavior and vocabulary expansion modeling.",
    )

    zipf = load_json_cached(str(JSON_DIR / "cleaned_zipf_stats.json")) or {}
    heaps = load_json_cached(str(JSON_DIR / "cleaned_heaps_stats.json")) or {}

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Zipf's Law (Rank vs Frequency)")
        zc1, zc2 = st.columns(2)
        zc1.metric("OLS Slope (α)", f"{zipf.get('slope_alpha', 0):.4f}")
        zc2.metric("Goodness of Fit (R²)", f"{zipf.get('r_squared', 0):.4f}")
        z_df = load_csv_cached(str(CSV_DIR / "cleaned_zipf_data.csv"))
        if not z_df.empty:
            fig_z = go.Figure()
            fig_z.add_trace(go.Scatter(x=z_df["rank"], y=z_df["frequency"], mode="markers", name="Observed", marker=dict(size=4, color=NAVY, opacity=0.6)))
            fig_z.add_trace(go.Scatter(x=z_df["rank"], y=z_df["zipf_predicted_freq"], mode="lines", name="OLS Fit", line=dict(color=CORAL, width=2.2)))
            fig_z.update_xaxes(type="log", title="Word Rank (log)")
            fig_z.update_yaxes(type="log", title="Frequency (log)")
            st.plotly_chart(style_fig(fig_z, 390), width="stretch")

    with c2:
        st.subheader("Heaps' Law (V = K · N^β)")
        hc1, hc2 = st.columns(2)
        hc1.metric("OLS β / NLS β", f"{heaps.get('ols_beta', 0):.4f} / {heaps.get('nls_beta', 0):.4f}")
        hc2.metric("NLS Fit (R²)", f"{heaps.get('nls_r_squared', 0):.4f}")
        h_df = load_csv_cached(str(CSV_DIR / "cleaned_heaps_fit.csv"))
        if not h_df.empty:
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(x=h_df["tokens_N"], y=h_df["observed_types_V"], mode="markers", name="Observed V", marker=dict(size=5, color=TEAL)))
            fig_h.add_trace(go.Scatter(x=h_df["tokens_N"], y=h_df["predicted_types_NLS"], mode="lines", name="NLS Fit", line=dict(color=AMBER, width=2.5)))
            fig_h.update_xaxes(title="Tokens (N)")
            fig_h.update_yaxes(title="Unique Types (V)")
            st.plotly_chart(style_fig(fig_h, 390), width="stretch")

    if heaps.get("projected_vocabulary"):
        st.subheader("Heaps' Law Vocabulary Projections for Future Corpus Scaling")
        proj_df = pd.DataFrame([{"Target Corpus Tokens (N)": f"{int(k):,}", "Projected Unique Types (V)": f"{v:,}"} for k, v in heaps["projected_vocabulary"].items()])
        st.dataframe(proj_df, width="stretch")


elif page == "8. General vs Civic Domain":
    render_header(
        "Domain Comparison: General vs Civic-Governance Hindi",
        "Lexical diversity, size-matched TTR (2.5M vs 2.5M), and 6-category civic terminology density.",
    )

    dom = load_json_cached(str(JSON_DIR / "domain_comparison.json")) or {}
    matched = load_json_cached(str(JSON_DIR / "domain_comparison_size_matched.json")) or {}
    gen = dom.get("general", {})
    civ = dom.get("civic_governance", {})
    ov = dom.get("overlap", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("General Tokens", f"{gen.get('total_tokens', 0):,}", f"{gen.get('unique_types', 0):,} types")
    c2.metric("Civic/Gov Tokens", f"{civ.get('total_tokens', 0):,}", f"{civ.get('unique_types', 0):,} types")
    c3.metric("Civic-Only Types", f"{ov.get('civic_only_types', 0):,}", f"Jaccard {ov.get('jaccard_similarity', 0):.4f}")
    if matched:
        c4.metric("Size-Matched TTR (2.5M)", f"{matched['general']['ttr']:.4f} vs {matched['civic_governance']['ttr']:.4f}", "General vs Civic")

    kw_df = load_csv_cached(str(CSV_DIR / "domain_civic_keywords.csv"))
    if not kw_df.empty:
        agg = kw_df.groupby("category", as_index=False)[["general_per_10k", "civic_per_10k"]].sum()
        agg["category"] = agg["category"].str.replace("_", " ").str.title()

        col1, col2 = st.columns([1.2, 1])
        with col1:
            melted = agg.melt(id_vars="category", value_vars=["general_per_10k", "civic_per_10k"], var_name="Domain", value_name="Per 10k Tokens")
            fig_kw = px.bar(
                melted,
                x="category",
                y="Per 10k Tokens",
                color="Domain",
                barmode="group",
                color_discrete_map={"general_per_10k": NAVY, "civic_per_10k": CORAL},
                title="Civic Keyword Density by Category (per 10k Tokens)",
            )
            st.plotly_chart(style_fig(fig_kw, 390), width="stretch")

        with col2:
            fig_radar = go.Figure()
            cats = agg["category"].tolist()
            fig_radar.add_trace(go.Scatterpolar(r=agg["general_per_10k"], theta=cats, fill="toself", name="General Hindi", line_color=NAVY))
            fig_radar.add_trace(go.Scatterpolar(r=agg["civic_per_10k"], theta=cats, fill="toself", name="Civic/Gov Hindi", line_color=CORAL))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True)), title="Domain Terminology Profile (Radar)")
            st.plotly_chart(style_fig(fig_radar, 390), width="stretch")

    dist_df = load_csv_cached(str(CSV_DIR / "domain_distinctive_civic_words.csv"))
    if not dist_df.empty:
        st.subheader("Top Distinctive Civic-Domain Hindi Words")
        st.dataframe(
            dist_df.head(50),
            width="stretch",
            column_config={
                "enrichment_ratio": st.column_config.ProgressColumn("Enrichment Ratio", format="%.1fx", min_value=0, max_value=float(dist_df["enrichment_ratio"].max())),
            },
        )


elif page == "9. Observations & Audit":
    render_header(
        "Critical Observations, Inferences & Audit Compliance",
        "Evidence-grounded findings, limitations, and 24-requirement faculty compliance matrix.",
    )

    if val_summary:
        fr = val_summary.get("faculty_requirements", {})
        st.success(
            f"**Validation Status:** {val_summary.get('overall_status', '')} — "
            f"{fr.get('pass', 0)}/{fr.get('total', 0)} PASS, {fr.get('partial', 0)} PARTIAL, {fr.get('fail', 0)} FAIL"
        )

    tab1, tab2 = st.tabs(["Observations & Inferences", "24-Requirement Compliance Matrix"])
    with tab1:
        obs_data = load_json_cached(str(OBS_DIR / "observations_and_inferences.json"))
        if obs_data:
            for item in obs_data:
                with st.expander(f"{item.get('experiment', '')}", expanded=True):
                    st.markdown(f"**Objective:** {item.get('objective', '')}")
                    st.markdown(f"**Actual Result:** `{item.get('actual_result', '')}`")
                    c1, c2 = st.columns(2)
                    c1.markdown(f"<div class='obs-box'><b>Observation:</b><br>{item.get('observation', '')}</div>", unsafe_allow_html=True)
                    c2.markdown(f"<div class='inf-box'><b>Inference:</b><br>{item.get('inference', '')}</div>", unsafe_allow_html=True)
                    st.markdown(f"**Limitation:** {item.get('limitation', '')}")
                    st.markdown(f"**Phase 2 Implication:** {item.get('implication', '')}")

    with tab2:
        comp_df = load_csv_cached(str(CSV_DIR / "phase1_compliance_checklist.csv"))
        if not comp_df.empty:
            st.dataframe(comp_df, width="stretch")
