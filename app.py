from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# =========================================================
# 1. APP CONFIGURATION
# =========================================================
load_dotenv()

st.set_page_config(
    page_title="Mizan Legal AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile",
)

CASES_PATH = APP_DIR / "legal_cases_rag_ready.xlsx"

METADATA_PATH = APP_DIR / "legal_chunks_metadata.xlsx"

EMBEDDINGS_PATH = APP_DIR / "legal_embeddings.npy"

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

DISCLAIMER = (
    "هذا التحليل مبدئي ومساعد للمراجعة القانونية البشرية، "
    "ولا يُعد حكمًا قضائيًا أو استشارة قانونية نهائية."
)
# =========================================================
# 2. PREMIUM UI
# =========================================================

def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url(
          'https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap'
        );

        :root {
            --olive: #7D9D45;
            --olive-light: #A8C66C;
            --olive-hover: #91B455;
            --deep-bg: #080A08;
            --main-bg: #0E110E;
            --sidebar: #090B09;
            --surface: #151915;
            --surface-2: #1B201A;
            --card: #1E241D;
            --border: #30382E;
            --border-strong: #465240;
            --text: #F7F8F5;
            --secondary: #C4C9C0;
            --muted: #8E9788;
            --warning: #D8AD55;
            --danger: #D0615C;
        }

        html, body, [class*="css"] {
            font-family: "IBM Plex Sans Arabic", "Inter", sans-serif;
        }

        .stApp {
            direction: rtl;
            background:
                radial-gradient(
                    circle at 88% 4%,
                    rgba(125, 157, 69, 0.15),
                    transparent 28%
                ),
                radial-gradient(
                    circle at 8% 90%,
                    rgba(125, 157, 69, 0.07),
                    transparent 30%
                ),
                linear-gradient(
                    180deg,
                    var(--deep-bg) 0%,
                    var(--main-bg) 100%
                );
            color: var(--text);
        }

        .block-container {
            max-width: 1500px;
            padding-top: 1.7rem;
            padding-bottom: 4rem;
        }

        [data-testid="stSidebar"] {
            direction: rtl;
            background:
                linear-gradient(
                    180deg,
                    var(--sidebar) 0%,
                    #101410 100%
                );
            border-left: 1px solid var(--border);
            box-shadow: -18px 0 45px rgba(0, 0, 0, 0.16);
        }

        [data-testid="stSidebar"] * {
            text-align: right;
        }

        .brand-box {
            padding: 20px;
            border: 1px solid rgba(125, 157, 69, 0.34);
            border-radius: 20px;
            background:
                linear-gradient(
                    145deg,
                    rgba(125, 157, 69, 0.16),
                    rgba(27, 32, 26, 0.96)
                );
            box-shadow:
                inset 0 1px 0 rgba(255,255,255,0.035),
                0 14px 34px rgba(0, 0, 0, 0.23);
            margin-bottom: 16px;
        }

        .brand-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: var(--text);
        }

        .brand-subtitle {
            color: var(--secondary);
            font-size: 0.84rem;
            margin-top: 5px;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            margin-top: 13px;
            padding: 7px 12px;
            border-radius: 999px;
            background: rgba(125, 157, 69, 0.13);
            border: 1px solid rgba(125, 157, 69, 0.34);
            color: var(--olive-light);
            font-size: 0.82rem;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--olive-light);
            box-shadow: 0 0 14px rgba(168, 198, 108, 0.82);
        }

        .hero {
            padding: 32px;
            border: 1px solid rgba(125, 157, 69, 0.32);
            border-radius: 24px;
            background:
                linear-gradient(
                    135deg,
                    rgba(125, 157, 69, 0.17),
                    rgba(27, 32, 26, 0.96)
                ),
                radial-gradient(
                    circle at left top,
                    rgba(255, 255, 255, 0.045),
                    transparent 44%
                );
            box-shadow:
                inset 0 1px 0 rgba(255,255,255,0.035),
                0 22px 65px rgba(0, 0, 0, 0.26);
            margin-bottom: 24px;
        }

        .hero-kicker {
            color: var(--olive-light);
            font-weight: 700;
            font-size: 0.78rem;
            letter-spacing: 0.10em;
            margin-bottom: 8px;
        }

        .hero-title {
            font-size: 2.05rem;
            line-height: 1.35;
            font-weight: 700;
            color: var(--text);
        }

        .hero-subtitle {
            margin-top: 10px;
            color: var(--secondary);
            line-height: 1.9;
            max-width: 900px;
        }

        h1, h2, h3, h4, label,
        [data-testid="stMarkdownContainer"] {
            color: var(--text);
        }

        .metric-card {
            min-height: 138px;
            padding: 20px;
            border: 1px solid var(--border);
            border-radius: 19px;
            background:
                linear-gradient(
                    180deg,
                    rgba(30, 36, 29, 0.98),
                    rgba(21, 25, 21, 0.98)
                );
            box-shadow:
                inset 0 1px 0 rgba(255,255,255,0.03),
                0 12px 32px rgba(0, 0, 0, 0.18);
            position: relative;
            overflow: hidden;
            transition: transform .20s ease, border-color .20s ease;
        }

        .metric-card:hover {
            transform: translateY(-3px);
            border-color: rgba(125, 157, 69, 0.55);
        }

        .metric-card::before {
            content: "";
            position: absolute;
            top: 0;
            right: 0;
            width: 4px;
            height: 100%;
            background: linear-gradient(
                180deg,
                var(--olive-light),
                var(--olive)
            );
        }

        .metric-label {
            color: var(--secondary);
            font-size: 0.92rem;
        }

        .metric-value {
            margin-top: 9px;
            color: var(--text);
            font-size: 2rem;
            font-weight: 700;
        }

        .metric-note {
            margin-top: 5px;
            color: #99A890;
            font-size: 0.79rem;
        }

        .legal-notice {
            margin-top: 18px;
            padding: 15px 17px;
            border-radius: 14px;
            border-right: 4px solid var(--warning);
            background: rgba(216, 173, 85, 0.09);
            color: #EEDCB6;
            line-height: 1.9;
        }

        .empty-card {
            padding: 30px;
            border: 1px dashed var(--border-strong);
            border-radius: 18px;
            background:
                linear-gradient(
                    180deg,
                    rgba(27, 32, 26, 0.88),
                    rgba(21, 25, 21, 0.88)
                );
            text-align: center;
            color: var(--secondary);
        }

        /* Inputs */
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stTextInput"] input,
        div[data-baseweb="select"] > div {
            background: #121612 !important;
            color: var(--text) !important;
            border: 1px solid var(--border) !important;
            border-radius: 13px !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.025);
        }

        div[data-testid="stTextArea"] textarea:focus,
        div[data-testid="stTextInput"] input:focus {
            border-color: var(--olive) !important;
            box-shadow: 0 0 0 1px rgba(125,157,69,.32) !important;
        }

        div[data-testid="stTextArea"] textarea::placeholder,
        div[data-testid="stTextInput"] input::placeholder {
            color: #7F8978 !important;
            opacity: 1 !important;
        }

        /* All buttons: remove Streamlit white background */
        .stButton > button,
        .stDownloadButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            min-height: 45px;
            border-radius: 13px !important;
            border: 1px solid var(--border-strong) !important;
            background:
                linear-gradient(
                    180deg,
                    #20261F 0%,
                    #171C17 100%
                ) !important;
            color: var(--text) !important;
            font-weight: 600 !important;
            box-shadow:
                inset 0 1px 0 rgba(255,255,255,0.035),
                0 7px 18px rgba(0,0,0,.16);
            transition:
                transform .18s ease,
                border-color .18s ease,
                background .18s ease,
                color .18s ease;
        }

        .stButton > button *,
        .stDownloadButton > button *,
        div[data-testid="stFormSubmitButton"] > button * {
            color: inherit !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            transform: translateY(-2px);
            background:
                linear-gradient(
                    180deg,
                    #293226 0%,
                    #1C231B 100%
                ) !important;
            color: var(--olive-light) !important;
            border-color: var(--olive) !important;
            box-shadow:
                0 10px 24px rgba(0,0,0,.22),
                0 0 0 1px rgba(125,157,69,.12);
        }

        .stButton > button:focus,
        .stDownloadButton > button:focus,
        div[data-testid="stFormSubmitButton"] > button:focus {
            color: var(--text) !important;
            border-color: var(--olive) !important;
            box-shadow: 0 0 0 2px rgba(125,157,69,.22) !important;
        }

        .stButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background:
                linear-gradient(
                    135deg,
                    #7D9D45 0%,
                    #668238 100%
                ) !important;
            color: #FFFFFF !important;
            border-color: #8EAF54 !important;
            box-shadow:
                inset 0 1px 0 rgba(255,255,255,.14),
                0 10px 24px rgba(79,102,43,.30);
        }

        .stButton > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
            background:
                linear-gradient(
                    135deg,
                    #91B455 0%,
                    #779746 100%
                ) !important;
            color: #FFFFFF !important;
            border-color: #A7C86E !important;
        }

        /* Suggested question buttons */
        div[data-testid="column"] .stButton > button {
            min-height: 48px;
            text-align: right !important;
            justify-content: flex-start !important;
            padding: 10px 16px !important;
        }

        /* Radio navigation */
        [data-testid="stSidebar"] div[role="radiogroup"] label {
            padding: 8px 10px;
            border-radius: 11px;
            margin-bottom: 5px;
            transition: background .18s ease;
        }

        [data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(125,157,69,.09);
        }

        /* Expander */
        details[data-testid="stExpander"] {
            background: rgba(21,25,21,.92);
            border: 1px solid var(--border);
            border-radius: 15px;
            overflow: hidden;
        }

        details[data-testid="stExpander"] summary {
            color: var(--text) !important;
            background: #171C17;
        }

        /* Alerts */
        [data-testid="stAlert"] {
            background: #171C17;
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 14px;
        }

        /* Dataframe + metrics */
        [data-testid="stDataFrame"] {
            border: 1px solid var(--border);
            border-radius: 15px;
            overflow: hidden;
            box-shadow: 0 12px 30px rgba(0,0,0,.16);
        }

        [data-testid="stMetric"] {
            padding: 15px;
            border: 1px solid var(--border);
            border-radius: 15px;
            background:
                linear-gradient(
                    180deg,
                    rgba(30,36,29,.98),
                    rgba(21,25,21,.98)
                );
        }

        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"] {
            color: var(--text) !important;
        }

        /* Progress */
        [data-testid="stProgressBar"] > div > div {
            background-color: var(--olive) !important;
        }

        /* Captions and help text */
        .stCaption, small {
            color: var(--muted) !important;
        }

        #MainMenu, footer {
            visibility: hidden;
        }

        @media (max-width: 800px) {
            .hero-title {
                font-size: 1.55rem;
            }

            .block-container {
                padding: 1.1rem 0.9rem 3rem;
            }

            div[data-testid="column"] .stButton > button {
                min-height: 44px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(
    title: str,
    subtitle: str,
    kicker: str,
) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: Any,
    note: str,
) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


inject_css()


# =========================================================
# 3. SESSION STATE
# =========================================================

def initialize_state() -> None:
    defaults = {
        "active_page": "التحليل",
        "chat_history": [],
        "question_value": "",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


# =========================================================
# 4. DATA LOADING
# =========================================================

@st.cache_data(show_spinner=False)
def load_cases_data(path: str) -> pd.DataFrame:
    file_path = Path(path)

    if not file_path.exists():
        return pd.DataFrame()

    return pd.read_excel(
        file_path,
        dtype=str,
    ).fillna("")


@st.cache_resource(show_spinner=False)
def load_rag_resources(
    metadata_path: str,
    embeddings_path: str,
) -> dict[str, Any]:
    metadata_file = Path(metadata_path)
    embeddings_file = Path(embeddings_path)

    if not metadata_file.exists():
        raise FileNotFoundError(
            f"ملف Metadata غير موجود: {metadata_file}"
        )

    if not embeddings_file.exists():
        raise FileNotFoundError(
            f"ملف Embeddings غير موجود: {embeddings_file}"
        )

    metadata_df = pd.read_excel(
        metadata_file,
        dtype=str,
    ).fillna("")

    embeddings = np.load(
        embeddings_file,
    )

    if "chunk_text" not in metadata_df.columns:
        raise ValueError(
            "عمود chunk_text غير موجود داخل ملف Metadata."
        )

    if len(metadata_df) != len(embeddings):
        raise ValueError(
            "عدد صفوف Metadata لا يساوي عدد Embeddings."
        )

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
    )

    documents = (
        metadata_df["chunk_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    tokenized_documents = [
        tokenize_arabic(document)
        for document in documents
    ]

    bm25 = BM25Okapi(
        tokenized_documents,
    )

    return {
        "metadata_df": metadata_df,
        "embeddings": embeddings,
        "embedding_model": embedding_model,
        "bm25": bm25,
    }


# =========================================================
# 5. RAG FUNCTIONS FROM NOTEBOOK
# =========================================================

def normalize_arabic_for_bm25(text: Any) -> str:
    if pd.isna(text):
        return ""

    text = str(text).lower()

    text = re.sub(
        r"[إأآٱ]",
        "ا",
        text,
    )

    text = (
        text.replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ة", "ه")
    )

    text = re.sub(
        r"[\u0617-\u061A\u064B-\u0652]",
        "",
        text,
    )

    text = text.replace("ـ", "")

    text = re.sub(
        r"[^\u0600-\u06FFa-z0-9\s]",
        " ",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def tokenize_arabic(text: Any) -> list[str]:
    normalized_text = normalize_arabic_for_bm25(text)

    if not normalized_text:
        return []

    return normalized_text.split()


def min_max_normalize(
    scores: np.ndarray,
) -> np.ndarray:
    scores = np.asarray(
        scores,
        dtype=np.float32,
    )

    if scores.size == 0:
        return scores

    min_score = scores.min()
    max_score = scores.max()

    if max_score == min_score:
        return np.zeros_like(scores)

    return (
        scores - min_score
    ) / (
        max_score - min_score
    )


def retrieve_hybrid(
    query: str,
    alpha: float = 0.6,
    k: int = 15,
) -> pd.DataFrame:
    resources = load_rag_resources(
        str(METADATA_PATH),
        str(EMBEDDINGS_PATH),
    )

    metadata_df = resources["metadata_df"]
    embeddings = resources["embeddings"]
    embedding_model = resources["embedding_model"]
    bm25 = resources["bm25"]

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]

    semantic_scores = (
        embeddings @ query_embedding
    )

    tokenized_query = tokenize_arabic(
        query,
    )

    bm25_scores = bm25.get_scores(
        tokenized_query,
    )

    semantic_scores_normalized = min_max_normalize(
        semantic_scores,
    )

    bm25_scores_normalized = min_max_normalize(
        bm25_scores,
    )

    hybrid_scores = (
        alpha * semantic_scores_normalized
        +
        (1 - alpha) * bm25_scores_normalized
    )

    k = min(
        k,
        len(hybrid_scores),
    )

    top_indices = np.argsort(
        hybrid_scores,
    )[::-1][:k]

    results = metadata_df.iloc[
        top_indices
    ].copy()

    results["semantic_score"] = semantic_scores[
        top_indices
    ]

    results["semantic_score_normalized"] = (
        semantic_scores_normalized[top_indices]
    )

    results["bm25_score"] = bm25_scores[
        top_indices
    ]

    results["bm25_score_normalized"] = (
        bm25_scores_normalized[top_indices]
    )

    results["hybrid_score"] = hybrid_scores[
        top_indices
    ]

    return results.reset_index(
        drop=True,
    )


def build_context_package(
    query: str,
    retrieval_k: int = 15,
    alpha: float = 0.6,
    max_context_chunks: int = 5,
    max_chunks_per_case: int = 2,
    word_budget: int = 1200,
    min_score_ratio: float = 0.35,
    min_absolute_score: float = 0.05,
) -> dict[str, Any]:
    candidates = retrieve_hybrid(
        query=query,
        alpha=alpha,
        k=retrieval_k,
    ).copy()

    if candidates.empty:
        return {
            "query": query,
            "candidates": candidates,
            "selected_df": pd.DataFrame(),
            "context_text": "",
            "used_words": 0,
            "num_chunks": 0,
            "num_cases": 0,
        }

    candidates = candidates.sort_values(
        by="hybrid_score",
        ascending=False,
    ).reset_index(
        drop=True,
    )

    max_score = float(
        candidates["hybrid_score"].max()
    )

    selected_rows: list[dict[str, Any]] = []
    case_chunk_counts: dict[str, int] = {}
    used_words = 0

    for _, row in candidates.iterrows():
        score = float(
            row.get(
                "hybrid_score",
                0,
            )
        )

        if score < min_absolute_score:
            continue

        if max_score > 0:
            score_ratio = score / max_score

            if score_ratio < min_score_ratio:
                continue

        case_id = str(
            row.get(
                "رقم_الاعتراض",
                "",
            )
        ).strip()

        chunk_text = str(
            row.get(
                "chunk_text",
                "",
            )
        ).strip()

        if not chunk_text:
            continue

        current_case_count = case_chunk_counts.get(
            case_id,
            0,
        )

        if current_case_count >= max_chunks_per_case:
            continue

        chunk_words = len(
            chunk_text.split()
        )

        if used_words + chunk_words > word_budget:
            continue

        selected_rows.append(
            row.to_dict()
        )

        case_chunk_counts[case_id] = (
            current_case_count + 1
        )

        used_words += chunk_words

        if len(selected_rows) >= max_context_chunks:
            break

    selected_df = pd.DataFrame(
        selected_rows,
    )

    context_sections: list[str] = []

    for index, row in selected_df.iterrows():
        context_sections.append(
            f"""
[المصدر {index + 1}]
رقم الاعتراض: {row.get("رقم_الاعتراض", "")}
رقم الجزء: {row.get("chunk_id", "")}
المعترض: {row.get("المعترض", "")}
المعترض ضده: {row.get("المعترض_ضده", "")}
الموضوع: {row.get("الموضوع", "")}
التصنيف: {row.get("التصنيف", "")}
نوع المصدر: {row.get("source_type", "")}
درجة الصلة: {float(row.get("hybrid_score", 0)):.4f}

النص:
{row.get("chunk_text", "")}
            """.strip()
        )

    context_text = "\n\n".join(
        context_sections,
    )

    if (
        not selected_df.empty
        and "رقم_الاعتراض" in selected_df.columns
    ):
        num_cases = selected_df[
            "رقم_الاعتراض"
        ].nunique()
    else:
        num_cases = 0

    return {
        "query": query,
        "candidates": candidates,
        "selected_df": selected_df,
        "context_text": context_text,
        "used_words": used_words,
        "num_chunks": len(selected_df),
        "num_cases": int(num_cases),
    }


def build_legal_prompt(
    query: str,
    context_text: str,
) -> str:
    return f"""
أنت مساعد قانوني متخصص في تحليل القضايا الإدارية.

مهمتك:
1. تحليل السؤال أو الواقعة الجديدة.
2. الاعتماد فقط على السوابق الموجودة في قسم "السياق القانوني".
3. عدم اختلاق مواد أو أحكام أو أرقام قضايا غير موجودة.
4. ذكر أرقام الاعتراضات التي استندت إليها.
5. توضيح أوجه التشابه والاختلاف.
6. تقديم رأي مبدئي غير ملزم ويخضع للمراجعة البشرية.
7. إذا لم يكن السياق كافيًا، صرّح بذلك بوضوح.

السؤال أو الواقعة الجديدة:
{query}

السياق القانوني المسترجع:
{context_text}

أعد الإجابة بالترتيب الآتي:

أولًا: ملخص الواقعة
ثانيًا: السوابق الأقرب
ثالثًا: أوجه التشابه والاختلاف
رابعًا: الرأي المبدئي
خامسًا: جودة الاسترجاع وحدود التحليل
سادسًا: تنبيه المراجعة البشرية
    """.strip()


def send_to_llm(
    prompt: str,
    model_name: str = GROQ_MODEL,
    temperature: float = 0.1,
) -> str:
    prompt = str(prompt).strip()

    if not prompt:
        raise ValueError(
            "الـ Prompt فارغ."
        )

    api_key = os.getenv(
        "GROQ_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY غير موجود داخل ملف .env."
        )

    client = Groq(
        api_key=api_key,
    )

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": """
أنت مساعد قانوني عربي متخصص في القضايا الإدارية.

التزم بالقواعد التالية:
- أجب باللغة العربية فقط.
- اعتمد فقط على السياق القانوني المقدم.
- لا تختلق مواد نظامية أو أحكامًا أو أرقام اعتراضات.
- اذكر أرقام الاعتراضات التي استندت إليها.
- وضح أوجه التشابه والاختلاف بين الواقعة والسوابق.
- إذا كان السياق غير كافٍ، صرح بذلك بوضوح.
- الناتج رأي قانوني مبدئي غير ملزم ويخضع للمراجعة البشرية.
                """.strip(),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=temperature,
        max_tokens=1500,
    )

    answer = response.choices[
        0
    ].message.content

    if not answer:
        raise ValueError(
            "الموديل أعاد إجابة فارغة."
        )

    return answer.strip()


def ask_legal_rag(
    query: str,
    alpha: float = 0.6,
    retrieval_k: int = 15,
    max_context_chunks: int = 5,
    max_chunks_per_case: int = 2,
    word_budget: int = 1200,
    model_name: str = GROQ_MODEL,
) -> dict[str, Any]:
    query = str(query).strip()

    if not query:
        raise ValueError(
            "اكتبي السؤال أو وقائع القضية."
        )

    context_package = build_context_package(
        query=query,
        retrieval_k=retrieval_k,
        alpha=alpha,
        max_context_chunks=max_context_chunks,
        max_chunks_per_case=max_chunks_per_case,
        word_budget=word_budget,
    )

    selected_df = context_package[
        "selected_df"
    ]

    context_text = context_package[
        "context_text"
    ]

    if (
        selected_df.empty
        or not context_text.strip()
    ):
        return {
            "answer": (
                "لم يتم العثور على سوابق قانونية "
                "كافية لبناء رأي مبدئي موثوق."
            ),
            "sources": pd.DataFrame(),
            "context": "",
            "num_chunks": 0,
            "num_cases": 0,
            "used_words": 0,
            "prompt": "",
        }

    final_prompt = build_legal_prompt(
        query=query,
        context_text=context_text,
    )

    answer = send_to_llm(
        prompt=final_prompt,
        model_name=model_name,
        temperature=0.1,
    )

    return {
        "answer": answer,
        "sources": selected_df,
        "context": context_text,
        "num_chunks": context_package[
            "num_chunks"
        ],
        "num_cases": context_package[
            "num_cases"
        ],
        "used_words": context_package[
            "used_words"
        ],
        "prompt": final_prompt,
    }


# =========================================================
# 6. ANALYSIS HELPERS
# =========================================================

def string_to_bool(
    value: Any,
) -> bool:
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "نعم",
    }


def extract_judgment_result(
    text: Any,
) -> str:
    text = str(text).strip()

    if (
        not text
        or text.lower() == "nan"
    ):
        return "غير محدد"

    checks = [
        ("عدم قبول", "عدم قبول"),
        ("عدم سماع", "عدم سماع"),
        ("تأييد", "تأييد"),
        ("إلغاء", "إلغاء"),
        ("رفض", "رفض"),
        ("إلزام", "إلزام"),
    ]

    for keyword, label in checks:
        if keyword in text:
            return label

    return "أخرى"


def compute_analysis_summary(
    df: pd.DataFrame,
) -> dict[str, Any]:
    if df.empty:
        return {
            "total": 1308,
            "valid": 660,
            "rejected": 648,
            "classified": 333,
            "with_study": 34,
            "completeness": 50.45,
        }

    total = len(df)

    classified = 0

    if "التصنيف_الموحد" in df.columns:
        classified = (
            df["التصنيف_الموحد"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
            .sum()
        )

    with_study = 0

    if "has_legal_study" in df.columns:
        with_study = (
            df["has_legal_study"]
            .apply(string_to_bool)
            .sum()
        )

    important_columns = [
        column
        for column in [
            "رقم_الاعتراض",
            "المعترض",
            "المعترض_ضده",
            "التصنيف_الموحد",
            "الموضوع_النهائي",
        ]
        if column in df.columns
    ]

    if important_columns:
        completeness = (
            df[important_columns]
            .fillna("")
            .astype(str)
            .apply(
                lambda column: (
                    column.str.strip().ne("")
                )
            )
            .to_numpy()
            .mean()
            * 100
        )
    else:
        completeness = 0.0

    return {
        "total": total,
        "valid": total,
        "rejected": 0,
        "classified": int(classified),
        "with_study": int(with_study),
        "completeness": round(
            float(completeness),
            2,
        ),
    }


# =========================================================
# 7. ANALYSIS PAGE
# =========================================================

def render_analysis_page() -> None:
    render_hero(
        title="لوحة تحليل القضايا",
        subtitle=(
            "نظرة شاملة على بيانات القضايا، التصنيفات، "
            "الدراسات القانونية، وجودة السجلات."
        ),
        kicker="LEGAL ANALYTICS",
    )

    data = load_cases_data(
        str(CASES_PATH),
    )

    summary = compute_analysis_summary(
        data,
    )

    metric_columns = st.columns(
        6,
    )

    metric_values = [
        (
            "إجمالي السجلات",
            summary["total"],
            "جميع السجلات القانونية",
        ),
        (
            "القضايا الصحيحة",
            summary["valid"],
            "صالحة للتحليل",
        ),
        (
            "السجلات المستبعدة",
            summary["rejected"],
            "غير صالحة أو ناقصة",
        ),
        (
            "القضايا المصنفة",
            summary["classified"],
            "تحمل تصنيفًا قانونيًا",
        ),
        (
            "مرتبطة بدراسة",
            summary["with_study"],
            "تحتوي دراسة قانونية",
        ),
        (
            "اكتمال البيانات",
            f'{summary["completeness"]}%',
            "وفق الحقول الأساسية",
        ),
    ]

    for column, metric in zip(
        metric_columns,
        metric_values,
    ):
        with column:
            render_metric_card(
                *metric,
            )

    st.write("")

    if data.empty:
        st.warning(
            "لم يتم العثور على ملف legal_cases_rag_ready.xlsx. "
            "ضعيه بجوار app.py أو حددي CASES_PATH داخل ملف .env."
        )

        demo_chart_data = pd.DataFrame(
            {
                "الحالة": [
                    "قضايا صحيحة",
                    "سجلات مستبعدة",
                ],
                "العدد": [
                    660,
                    648,
                ],
            }
        )

        figure = px.pie(
            demo_chart_data,
            names="الحالة",
            values="العدد",
            hole=0.62,
            title="القضايا الصحيحة مقابل السجلات المستبعدة",
            color_discrete_sequence=[
                "#719941",
                "#C95A55",
            ],
        )

        figure.update_layout(
            paper_bgcolor="#171A16",
            font_color="#F4F5F2",
            title_x=0.95,
            height=420,
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
        )

        return

    chart_column_1, chart_column_2 = st.columns(
        2,
    )

    with chart_column_1:
        if "التصنيف_الموحد" in data.columns:
            classification_counts = (
                data["التصنيف_الموحد"]
                .replace("", "غير مصنف")
                .value_counts()
                .head(10)
                .reset_index()
            )

            classification_counts.columns = [
                "التصنيف",
                "عدد القضايا",
            ]

            classification_counts = (
                classification_counts.sort_values(
                    "عدد القضايا",
                )
            )

            classification_figure = px.bar(
                classification_counts,
                x="عدد القضايا",
                y="التصنيف",
                orientation="h",
                title="أكثر التصنيفات القانونية تكرارًا",
            )

            classification_figure.update_traces(
                marker_color="#719941",
            )

            classification_figure.update_layout(
                paper_bgcolor="#171A16",
                plot_bgcolor="#171A16",
                font_color="#F4F5F2",
                title_x=0.95,
                height=440,
                margin=dict(
                    l=20,
                    r=20,
                    t=65,
                    b=20,
                ),
            )

            st.plotly_chart(
                classification_figure,
                use_container_width=True,
            )

    with chart_column_2:
        judgment_column = (
            "منطوق_الحكم_المعترض_عليه"
        )

        if judgment_column in data.columns:
            judgment_results = (
                data[judgment_column]
                .apply(extract_judgment_result)
                .value_counts()
                .reset_index()
            )

            judgment_results.columns = [
                "نتيجة الحكم",
                "عدد القضايا",
            ]

            judgment_figure = px.pie(
                judgment_results,
                names="نتيجة الحكم",
                values="عدد القضايا",
                hole=0.62,
                title="توزيع نتائج الأحكام",
                color_discrete_sequence=[
                    "#719941",
                    "#A7B88A",
                    "#D6A84B",
                    "#C95A55",
                    "#6E8FA3",
                    "#8D7F6A",
                ],
            )

            judgment_figure.update_layout(
                paper_bgcolor="#171A16",
                font_color="#F4F5F2",
                title_x=0.95,
                height=440,
                margin=dict(
                    l=20,
                    r=20,
                    t=65,
                    b=20,
                ),
                legend=dict(
                    orientation="h",
                    y=-0.08,
                ),
            )

            st.plotly_chart(
                judgment_figure,
                use_container_width=True,
            )

    st.markdown("### البحث واستعراض القضايا")

    search_column, filter_column = st.columns(
        [2, 1],
    )

    with search_column:
        search_value = st.text_input(
            "بحث",
            placeholder=(
                "ابحثي برقم الاعتراض أو المعترض "
                "أو الموضوع..."
            ),
        )

    with filter_column:
        classification_options = [
            "الكل",
        ]

        if "التصنيف_الموحد" in data.columns:
            classification_options += sorted(
                [
                    value
                    for value in (
                        data["التصنيف_الموحد"]
                        .astype(str)
                        .unique()
                        .tolist()
                    )
                    if value.strip()
                ]
            )

        selected_classification = st.selectbox(
            "التصنيف",
            classification_options,
        )

    filtered_data = data.copy()

    if search_value.strip():
        search_mask = (
            filtered_data.astype(str)
            .apply(
                lambda column: column.str.contains(
                    search_value,
                    case=False,
                    na=False,
                )
            )
            .any(axis=1)
        )

        filtered_data = filtered_data[
            search_mask
        ]

    if (
        selected_classification != "الكل"
        and "التصنيف_الموحد" in filtered_data.columns
    ):
        filtered_data = filtered_data[
            filtered_data["التصنيف_الموحد"]
            == selected_classification
        ]

    preferred_columns = [
        "رقم_الاعتراض",
        "المعترض",
        "المعترض_ضده",
        "التصنيف_الموحد",
        "الموضوع_النهائي",
        "has_legal_study",
    ]

    displayed_columns = [
        column
        for column in preferred_columns
        if column in filtered_data.columns
    ]

    table_data = (
        filtered_data[displayed_columns]
        if displayed_columns
        else filtered_data
    )

    st.dataframe(
        table_data,
        use_container_width=True,
        height=450,
        hide_index=True,
    )

    st.download_button(
        label="تنزيل النتائج CSV",
        data=filtered_data.to_csv(
            index=False,
        ).encode(
            "utf-8-sig",
        ),
        file_name="filtered_legal_cases.csv",
        mime="text/csv",
    )


# =========================================================
# 8. ASK AI PAGE
# =========================================================

def render_ask_ai_page() -> None:
    render_hero(
        title="اسأل المساعد القانوني",
        subtitle=(
            "أدخل السؤال أو وقائع القضية للحصول على "
            "تحليل قانوني مبدئي مدعوم بالسوابق المسترجعة."
        ),
        kicker="RAG LEGAL ASSISTANT",
    )

    st.markdown("### أسئلة مقترحة")

    suggested_questions = [
        "هل يستحق العسكري بدل الابتعاث عن دورة تدريبية خارج مقر العمل؟",
        "ما السوابق القضائية المشابهة لهذه القضية؟",
        "ما مدى مشروعية القرار الإداري محل النزاع؟",
        "هل يتوافر ركن الخطأ في القرار الإداري؟",
    ]

    suggestion_columns = st.columns(
        2,
    )

    for index, question in enumerate(
        suggested_questions,
    ):
        with suggestion_columns[
            index % 2
        ]:
            if st.button(
                question,
                key=f"suggestion_{index}",
                use_container_width=True,
            ):
                st.session_state.question_value = (
                    question
                )

    with st.expander(
        "إعدادات الاسترجاع",
        expanded=False,
    ):
        setting_column_1, setting_column_2 = st.columns(
            2,
        )

        with setting_column_1:
            alpha = st.slider(
                "وزن Semantic Search",
                min_value=0.0,
                max_value=1.0,
                value=0.6,
                step=0.05,
            )

            retrieval_k = st.slider(
                "عدد النتائج الأولية",
                min_value=5,
                max_value=30,
                value=15,
                step=1,
            )

        with setting_column_2:
            max_context_chunks = st.slider(
                "عدد الأجزاء داخل السياق",
                min_value=1,
                max_value=10,
                value=5,
                step=1,
            )

            word_budget = st.slider(
                "الحد الأقصى لكلمات السياق",
                min_value=300,
                max_value=2500,
                value=1200,
                step=100,
            )

    with st.form(
        "legal_question_form",
        clear_on_submit=False,
    ):
        query = st.text_area(
            "السؤال أو وقائع القضية",
            value=st.session_state.question_value,
            height=190,
            placeholder=(
                "مثال: موظف عسكري التحق بدورة تدريبية "
                "خارج مقر عمله، ورفضت الجهة صرف بدل "
                "الابتعاث بحجة عدم صدور قرار فردي..."
            ),
        )

        submit_column, clear_column = st.columns(
            [1, 1],
        )

        with submit_column:
            submitted = st.form_submit_button(
                "تحليل القضية",
                type="primary",
                use_container_width=True,
            )

        with clear_column:
            clear_requested = st.form_submit_button(
                "مسح السؤال",
                use_container_width=True,
            )

    if clear_requested:
        st.session_state.question_value = ""
        st.rerun()

    if submitted:
        if not query.strip():
            st.warning(
                "اكتبي السؤال أو وقائع القضية أولًا."
            )
        else:
            try:
                with st.spinner(
                    "جارٍ استرجاع السوابق وتحليل الواقعة..."
                ):
                    result = ask_legal_rag(
                        query=query,
                        alpha=alpha,
                        retrieval_k=retrieval_k,
                        max_context_chunks=max_context_chunks,
                        max_chunks_per_case=2,
                        word_budget=word_budget,
                    )

                st.session_state.chat_history.insert(
                    0,
                    {
                        "query": query,
                        "result": result,
                    },
                )

                st.session_state.question_value = ""

            except Exception as error:
                st.error(
                    f"تعذر تنفيذ التحليل: {error}"
                )

    if st.session_state.chat_history:
        current_item = st.session_state.chat_history[
            0
        ]

        current_result = current_item[
            "result"
        ]

        st.markdown(
            "### التحليل القانوني المبدئي"
        )

        st.markdown(
            current_result["answer"]
        )

        result_metrics = st.columns(
            3,
        )

        result_metrics[0].metric(
            "عدد السوابق",
            current_result.get(
                "num_cases",
                0,
            ),
        )

        result_metrics[1].metric(
            "عدد الأجزاء",
            current_result.get(
                "num_chunks",
                0,
            ),
        )

        result_metrics[2].metric(
            "كلمات السياق",
            current_result.get(
                "used_words",
                0,
            ),
        )

        sources = current_result.get(
            "sources",
            pd.DataFrame(),
        )

        if (
            isinstance(
                sources,
                pd.DataFrame,
            )
            and not sources.empty
        ):
            st.markdown(
                "### السوابق القضائية المسترجعة"
            )

            for index, row in sources.iterrows():
                case_id = row.get(
                    "رقم_الاعتراض",
                    "غير محدد",
                )

                topic = row.get(
                    "الموضوع",
                    "سابقة قانونية",
                )

                score = float(
                    row.get(
                        "hybrid_score",
                        0,
                    )
                )

                expander_title = (
                    f"{index + 1}. اعتراض رقم "
                    f"{case_id} — {topic} — "
                    f"{score:.0%}"
                )

                with st.expander(
                    expander_title,
                ):
                    st.write(
                        "**المعترض:**",
                        row.get(
                            "المعترض",
                            "",
                        ),
                    )

                    st.write(
                        "**المعترض ضده:**",
                        row.get(
                            "المعترض_ضده",
                            "",
                        ),
                    )

                    st.write(
                        "**التصنيف:**",
                        row.get(
                            "التصنيف",
                            "",
                        ),
                    )

                    st.progress(
                        max(
                            0.0,
                            min(
                                score,
                                1.0,
                            ),
                        ),
                        text=(
                            f"درجة الصلة: {score:.1%}"
                        ),
                    )

                    st.write(
                        row.get(
                            "chunk_text",
                            "",
                        )
                    )

            st.download_button(
                label="تنزيل المصادر CSV",
                data=sources.to_csv(
                    index=False,
                ).encode(
                    "utf-8-sig",
                ),
                file_name="retrieved_legal_sources.csv",
                mime="text/csv",
            )

        st.download_button(
            label="تنزيل التحليل TXT",
            data=current_result[
                "answer"
            ].encode(
                "utf-8",
            ),
            file_name="legal_analysis.txt",
            mime="text/plain",
        )

        st.markdown(
            f"""
            <div class="legal-notice">
                {DISCLAIMER}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "مسح سجل المحادثة",
        ):
            st.session_state.chat_history = []
            st.rerun()

    else:
        st.markdown(
            """
            <div class="empty-card">
                لم يتم تنفيذ أي سؤال بعد.<br>
                اختاري سؤالًا مقترحًا أو اكتبي واقعة جديدة.
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# 9. SIDEBAR + SINGLE-FILE NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-title">⚖️ Mizan Legal AI</div>
            <div class="brand-subtitle">
                ميزان للذكاء القانوني
            </div>
            <div class="status-pill">
                <span class="status-dot"></span>
                النظام متصل
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.radio(
        "التنقل",
        options=[
            "التحليل",
            "اسأل المساعد",
        ],
        key="active_page",
    )

    st.divider()

    st.markdown(
        "**نظام قانوني مدعوم بالـ RAG**"
    )

    st.caption(
        "Hybrid Retrieval · Groq · Arabic Legal AI"
    )

    st.caption(
        "الإصدار 1.0"
    )

    st.divider()

    if os.getenv(
        "GROQ_API_KEY",
        "",
    ).strip():
        st.success(
            "Groq API Key جاهز",
        )
    else:
        st.warning(
            "أضيفي GROQ_API_KEY داخل .env",
        )


# =========================================================
# 10. RUN SELECTED PAGE
# =========================================================

if selected_page == "التحليل":
    render_analysis_page()
else:
    render_ask_ai_page()