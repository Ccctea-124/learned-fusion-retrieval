"""Live demo: compare BM25, Dense, RRF and Learned Fusion on one claim.

    streamlit run code/app.py

The demo reuses the exact artifacts produced by `evaluate.py`: the frozen
MiniLM encoder, the cached document vectors, and the fitted fusion weights read
back from `results/fusion_weights.csv`. Nothing is re-trained here, so the page
starts in seconds and every number matches the committed results.
"""
import csv
import json
import sys
from pathlib import Path

# Make the project root importable, then import the local modules the same way
# evaluate.py does. streamlit runs the script from the project root, but being
# explicit here keeps it working from any cwd.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np

import config
import data as dataset
import dense
import fusion


# --------------------------------------------------------------------------- #
#  Helpers (identical math to evaluate.py, kept local so the demo never drifts)
# --------------------------------------------------------------------------- #
@np.errstate(invalid="ignore")
def _z(values):
    spread = values.std()
    return (values - values.mean()) / (spread if spread > 1e-9 else 1.0)


def load_fusion_weights(path):
    """Read the fitted coefficients back from the committed CSV."""
    weights = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            weights[row["feature"]] = float(row["weight"])
    return weights


def logistic_score(features, weights, intercept):
    """Sigmoid of w·x + b, matching sklearn's predict_proba column 1."""
    z = features @ np.array([weights[n] for n in fusion.FEATURE_NAMES]) + intercept
    return 1.0 / (1.0 + np.exp(-z))


@np.errstate(invalid="ignore")
def rank_fusion(bm25_scores, dense_scores, ranks_bm25, ranks_dense, weights, intercept):
    candidates = fusion.FusionHead.candidates(ranks_bm25, ranks_dense)
    feats = np.column_stack(
        [
            _z(bm25_scores[candidates]),
            _z(dense_scores[candidates]),
            ranks_bm25[candidates] / config.DEPTH,
            ranks_dense[candidates] / config.DEPTH,
        ]
    ).astype(np.float32)
    probs = logistic_score(feats, weights, intercept)
    order = np.argsort(-probs)[: config.DEPTH]
    return candidates[order], probs, candidates


@np.errstate(invalid="ignore")
def ranks_of(scores):
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[np.argsort(-scores)] = np.arange(len(scores))
    return ranks


def build_titles():
    """Read title and abstract separately so the cards can render them nicely."""
    titles, abstracts = [], []
    with open(config.CORPUS_FILE, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            titles.append(row.get("title", ""))
            abstracts.append(row.get("text", ""))
    return titles, abstracts


def truncate(text, limit=220):
    """Short preview; the full text lives inside a <details> block."""
    text = text.strip()
    if len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + "…", True


# Overall test nDCG@10 (from the committed results; quoted verbatim in the report)
OVERALL_NDCG = {"BM25": 0.6635, "Dense": 0.6451, "RRF": 0.6897, "Fusion": 0.7236}


# --------------------------------------------------------------------------- #
#  Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
/* Page background and typography */
.main .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
h1 { font-weight: 700; letter-spacing: -0.5px; }
.claim-box {
    background: #f7f9fc; border-left: 4px solid #2e7ee6;
    padding: 14px 18px; border-radius: 6px; margin: 6px 0 4px 0;
    font-size: 1.02rem; line-height: 1.55; color: #1a1f2e;
}
/* Metric cards */
div[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid #e6e9f0; border-radius: 10px;
    padding: 12px 16px; box-shadow: 0 1px 3px rgba(20,40,80,.05);
}
div[data-testid="stMetric"] label { font-size: 0.9rem; color: #5a6478; }
/* Highlight the fusion metric */
.fusion-metric div[data-testid="stMetric"] {
    border: 2px solid #2e7ee6; background: #f0f6ff;
}
/* Document cards */
.doc-card {
    border: 1px solid #e6e9f0; border-radius: 8px; padding: 10px 12px;
    margin-bottom: 8px; background: #ffffff;
    box-shadow: 0 1px 2px rgba(20,40,80,.04);
}
.doc-card .rank { font-weight: 700; color: #2e7ee6; margin-right: 6px; }
.doc-card .docid { color: #8a93a6; font-family: ui-monospace, monospace; font-size: 0.8rem; }
.doc-card .title { font-weight: 600; margin: 4px 0; color: #1a1f2e; }
.doc-card .abstract { font-size: 0.88rem; color: #3d4557; line-height: 1.5; }
.doc-card .abstract.full { margin-top: 6px; padding-top: 6px; border-top: 1px dashed #dfe3ec; }
.doc-card .score { font-size: 0.78rem; color: #6b7488; margin-top: 4px; }
/* Expandable abstract */
.doc-card details.abs-details summary { cursor: pointer; list-style: none; }
.doc-card details.abs-details summary::-webkit-details-marker { display: none; }
.doc-card .expand-hint {
    display: inline-block; margin-left: 6px; color: #2e7ee6; font-size: 0.75rem;
    border-bottom: 1px dashed #2e7ee6; user-select: none;
}
/* collapsed: show "Read more", hide "Show less" */
.doc-card details.abs-details:not([open]) .expand-hint.less { display: none; }
/* expanded: show "Show less", hide "Read more" */
.doc-card details.abs-details[open] .expand-hint.more { display: none; }
.doc-card.relevant {
    border: 2px solid #0f9d58; background: #f2fbf6;
    box-shadow: 0 0 0 1px #0f9d58 inset;
}
.doc-card.relevant .rank { color: #0f9d58; }
.relevant-badge {
    display: inline-block; background: #0f9d58; color: #fff; font-size: 0.72rem;
    padding: 1px 8px; border-radius: 10px; margin-left: 6px; font-weight: 600;
}
/* Column headers */
.col-head { font-size: 1.02rem; font-weight: 700; margin-bottom: 8px; }
.col-head .sub { display: block; font-size: 0.78rem; font-weight: 400; color: #6b7488; }
/* Feature bars */
.feat-row { display: flex; align-items: center; margin: 7px 0; }
.feat-name { width: 118px; font-size: 0.85rem; color: #3d4557; }
.feat-track { flex: 1; height: 20px; background: #eef1f6; border-radius: 4px; position: relative; overflow: hidden; }
.feat-fill { display: inline-block; height: 20px; border-radius: 4px; vertical-align: top; }
.feat-val { width: 90px; font-size: 0.8rem; text-align: right; color: #5a6478; font-family: ui-monospace, monospace; }
.section-label { font-size: 0.78rem; letter-spacing: 1px; text-transform: uppercase; color: #8a93a6; margin-bottom: 6px; font-weight: 600; }
</style>
"""


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    import streamlit as st

    st.set_page_config(page_title="Learned Fusion Demo", layout="wide", page_icon="🔎")
    st.markdown(CSS, unsafe_allow_html=True)

    # ---- one-time artefacts -------------------------------------------------
    @st.cache_resource(show_spinner="Loading index, encoder and vectors…")
    def load_artefacts():
        doc_ids, texts, qtext, qrels = dataset.load()
        index = __import__("bm25").build(texts, verbose=False)
        encoder = dense.Encoder()
        doc_vectors = dense.encode_documents(encoder, texts, config.CACHE_DIR, verbose=False)
        titles, abstracts = build_titles()
        return doc_ids, texts, qtext, qrels, index, encoder, doc_vectors, titles, abstracts

    (doc_ids, texts, qtext, qrels, index, encoder, doc_vectors,
     titles, abstracts) = load_artefacts()

    weights = load_fusion_weights(config.RESULTS_DIR / "fusion_weights.csv")
    intercept = weights.pop("intercept")

    # ---- header -------------------------------------------------------------
    st.title("Learned Fusion of Lexical and Semantic Retrieval")
    st.caption(
        "Evidence retrieval on the BEIR SciFact corpus — lexical BM25 · frozen MiniLM · "
        "reciprocal-rank fusion · a learned logistic fusion head on top of both."
    )

    # ---- overall result metric cards ---------------------------------------
    st.markdown('<div class="section-label">Overall test nDCG@10 (committed results)</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("BM25 (lexical)", f"{OVERALL_NDCG['BM25']:.4f}")
    with m2:
        st.metric("Dense (MiniLM)", f"{OVERALL_NDCG['Dense']:.4f}")
    with m3:
        st.metric("RRF", f"{OVERALL_NDCG['RRF']:.4f}")
    with m4:
        st.markdown('<div class="fusion-metric">', unsafe_allow_html=True)
        st.metric("Learned Fusion", f"{OVERALL_NDCG['Fusion']:.4f}", delta="+0.060 vs BM25")
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    # ---- learned weights explainer -----------------------------------------
    left, right = st.columns([1.4, 1.0])
    with left:
        st.markdown('<div class="section-label">Learned fusion head — fitted weights</div>', unsafe_allow_html=True)
        feat_labels = {
            "bm25_z": "z-score(BM25)",
            "dense_z": "z-score(Dense)",
            "bm25_rank": "rank(BM25)/100",
            "dense_rank": "rank(Dense)/100",
        }
        for name in fusion.FEATURE_NAMES:
            w = weights[name]
            width = min(abs(w) / 1.8 * 100, 100)
            color = "#2e7ee6" if w >= 0 else "#e66a5a"
            st.markdown(
                f'<div class="feat-row">'
                f'<span class="feat-name">{feat_labels[name]}</span>'
                f'<span class="feat-track"><span class="feat-fill" style="width:{width}%;background:{color};"></span></span>'
                f'<span class="feat-val">{w:+.4f}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f"<div style='font-size:.82rem;color:#6b7488;margin-top:8px;'>"
            f"Intercept {intercept:+.4f} · logistic head, trained on the 809 training queries only. "
            f"The dense score carries more weight than BM25, so the head leans on semantics "
            f"where keyword overlap is weak.</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown('<div class="section-label">Reading the cards</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="doc-card relevant" style="margin-bottom:10px;">'
            '<span class="rank">#1</span><span class="docid">10300888</span>'
            '<span class="relevant-badge">✓ gold evidence</span>'
            '<div class="title">Domestication and Divergence of Saccharomyces cerevisiae Beer Yeasts</div>'
            '<div class="abstract">The green badge marks the abstract the query is actually judged '
            'relevant to. The goal of every arm is to pull this card to the top.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div style='font-size:.82rem;color:#6b7488;'>Below the four arms rank the same "
            "abstracts for one claim. Compare where the green card lands in each column.</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    st.divider()

    # ---- sidebar input ------------------------------------------------------
    presets = {
        "575 — fusion recovers what BM25 misses": "575",
        "993 — both arms tie, fusion reaches the top": "993",
        "784 — fusion improves the ranking": "784",
    }
    with st.sidebar:
        st.header("Query")
        choice = st.selectbox("Pick a preset claim", list(presets))
        claim = st.text_area(
            "Or type a claim", value=qtext[presets[choice]], height=120,
            help="Typing your own claim re-ranks the corpus on the fly.",
        )
        top_n = st.slider("Results shown per arm", 3, 10, 5)
        show_scores = st.toggle("Show raw scores", value=True)
        st.divider()
        st.caption("Gold evidence for this claim is highlighted green in the cards.")

    # ---- score the claim ----------------------------------------------------
    qvec = encoder.encode([claim])[0]

    bm25_scores = index.score(claim)
    dense_scores = doc_vectors @ qvec
    r_bm25 = ranks_of(bm25_scores)
    r_dense = ranks_of(dense_scores)

    top_bm25 = np.argsort(-bm25_scores)[: top_n]
    top_dense = np.argsort(-dense_scores)[: top_n]
    top_rrf = fusion.reciprocal_rank_fusion(top_bm25, top_dense)[: top_n]
    top_fusion, fusion_probs, fusion_cands = rank_fusion(
        bm25_scores, dense_scores, r_bm25, r_dense, weights, intercept
    )
    top_fusion = top_fusion[: top_n]

    # gold evidence ids for this query (best-effort: match typed claim to presets)
    query_id = presets[choice]
    gold = qrels["test"].get(query_id, set())

    def score_of(j, arm):
        if arm == "bm25":
            return bm25_scores[j]
        if arm == "dense":
            return dense_scores[j]
        if arm == "fusion":
            # find probability among the candidate set
            idx = np.where(fusion_cands == j)[0]
            return float(fusion_probs[idx[0]]) if len(idx) else 0.0
        return 0.0

    def render_card(i, j, arm):
        is_gold = str(doc_ids[j]) in gold
        badge = '<span class="relevant-badge">✓ gold evidence</span>' if is_gold else ""
        cls = "doc-card relevant" if is_gold else "doc-card"
        score_html = ""
        if show_scores and arm != "rrf":
            score_html = f'<div class="score">score {score_of(j, arm):.4f}</div>'
        preview, has_more = truncate(abstracts[j])
        if has_more:
            abstract_html = (
                f'<details class="abs-details"><summary><span class="abstract">{preview}'
                f'<span class="expand-hint more">Read more</span>'
                f'<span class="expand-hint less">Show less</span></span></summary>'
                f'<div class="abstract full">{abstracts[j]}</div></details>'
            )
        else:
            abstract_html = f'<div class="abstract">{abstracts[j]}</div>'
        return (
            f'<div class="{cls}">'
            f'<span class="rank">#{i}</span><span class="docid">{doc_ids[j]}</span>{badge}'
            f'<div class="title">{titles[j]}</div>'
            f'{abstract_html}'
            f'{score_html}</div>'
        )

    # ---- claim display ------------------------------------------------------
    st.markdown('<div class="section-label">Current claim</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="claim-box">{claim}</div>', unsafe_allow_html=True)
    st.write("")

    # ---- four columns -------------------------------------------------------
    c1, c2, c3, c4 = st.columns(4)
    arms = [
        (c1, "BM25", "lexical overlap only", top_bm25, "bm25"),
        (c2, "Dense", "frozen MiniLM · cosine", top_dense, "dense"),
        (c3, "RRF", "untrained 1/(k+rank)", top_rrf, "rrf"),
        (c4, "Learned Fusion", "logistic head", top_fusion, "fusion"),
    ]
    for col, name, sub, ranked, arm in arms:
        with col:
            st.markdown(
                f'<div class="col-head">{name}<span class="sub">{sub}</span></div>',
                unsafe_allow_html=True,
            )
            for i, j in enumerate(ranked, 1):
                st.markdown(render_card(i, j, arm), unsafe_allow_html=True)

    # ---- closing caption -----------------------------------------------------
    st.caption(
        "Abstract-retrieval demo only — it ranks evidence abstracts, it does not judge "
        "whether a claim is true. Vectors are precomputed; the query is encoded on the fly. "
        "Gold badges come from the SciFact test qrels."
    )


if __name__ == "__main__":
    main()
