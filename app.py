import html
import os
import re

import streamlit as st

# Make the Streamlit secret available to the existing Stage 5 backend.
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from stage5_rag import ask_uobs, initialize_rag


st.set_page_config(
    page_title="UoBS AI Assistant",
    page_icon=":material/school:",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark navy + gold premium styling: deep navy panels, restrained gold
# accents, white text throughout for guaranteed contrast.
# Purely presentational; no behaviour changes.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    .stApp {
        background: #0a1628;
        font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
        color: #f5f7fa;
    }
    .block-container { padding-top: 2.4rem; max-width: 820px; }
    .stApp p, .stApp li, .stApp span, .stApp label { color: #e8edf5; }
    .stApp h1, .stApp h2, .stApp h3 { color: #ffffff; }

    .topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding-bottom: 1rem;
        border-bottom: 1px solid rgba(201, 162, 39, 0.35);
        margin-bottom: 2.2rem;
    }
    .topbar .brand {
        font-size: 0.95rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #ffffff;
    }
    .topbar .brand span { color: #e3c565; }
    .topbar .meta {
        font-size: 0.8rem;
        color: #a9b4c8;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .headline h1 {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 2.35rem;
        font-weight: 700;
        line-height: 1.25;
        letter-spacing: 0.01em;
        color: #ffffff;
        margin: 0 0 0.9rem 0;
    }
    .headline h1 .gold { color: #e3c565; }
    .headline p {
        font-size: 1rem;
        line-height: 1.7;
        color: #c3cddd;
        max-width: 620px;
        margin: 0 0 1.8rem 0;
    }
    .headline .rule {
        width: 52px;
        height: 2px;
        background: #c9a227;
        margin-bottom: 1.5rem;
    }

    [data-testid="stChatMessage"] {
        background: #101f38;
        border: 1px solid rgba(201, 162, 39, 0.28);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
        box-shadow: none;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li { color: #f5f7fa; }
    [data-testid="stChatMessage"] a { color: #e3c565; }
    /* Keep full table-cell text visible: wrap instead of truncating. */
    [data-testid="stChatMessage"] table {
        display: block;
        overflow-x: auto;
        max-width: 100%;
    }
    [data-testid="stChatMessage"] th,
    [data-testid="stChatMessage"] td {
        white-space: normal !important;
        overflow-wrap: anywhere;
        word-break: break-word;
        vertical-align: top;
    }

    [data-testid="stChatInput"] {
        background: #0d1b31;
        border: 1px solid rgba(201, 162, 39, 0.55);
        border-radius: 12px;
    }
    [data-testid="stChatInput"] textarea {
        border-radius: 10px !important;
        border: none !important;
        background: #0d1b31 !important;
        color: #ffffff !important;
        font-family: 'Inter', sans-serif !important;
    }
    [data-testid="stChatInput"] textarea::placeholder { color: #8fa0ba !important; }

    /* Suggested-question chips */
    .stButton > button {
        border-radius: 999px;
        border: 1px solid rgba(201, 162, 39, 0.65);
        color: #f0d98c;
        background: rgba(201, 162, 39, 0.06);
        font-size: 0.88rem;
        font-weight: 500;
        padding: 0.45rem 1rem;
        white-space: normal;
        height: auto;
        min-height: 2.4rem;
        transition: background 0.15s ease, color 0.15s ease;
    }
    .stButton > button:hover {
        background: #c9a227;
        color: #0a1628;
        border-color: #c9a227;
    }
    .stButton > button:focus:not(:active) {
        color: #f0d98c;
        border-color: #e3c565;
    }

    section[data-testid="stSidebar"] {
        background: #060f1f;
        border-right: 1px solid rgba(201, 162, 39, 0.3);
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #ffffff;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] li,
    section[data-testid="stSidebar"] span {
        color: #c3cddd;
        font-size: 0.92rem;
        line-height: 1.65;
    }
    section[data-testid="stSidebar"] a {
        color: #e3c565;
        text-decoration: none;
    }
    section[data-testid="stSidebar"] a:hover { text-decoration: underline; }
    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        border-radius: 8px;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(201, 162, 39, 0.3);
    }

    .footer {
        text-align: center;
        color: #8fa0ba;
        font-size: 0.85rem;
        margin-top: 2.6rem;
        padding-top: 1.2rem;
        border-top: 1px solid rgba(201, 162, 39, 0.3);
    }
    .footer strong { color: #e3c565; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="topbar">
        <div class="brand">UoBS <span>AI Assistant</span></div>
        <div class="meta">University of Baltistan · Skardu</div>
    </div>
    <div class="headline">
        <div class="rule"></div>
        <h1>Answers about the University of Baltistan,<br>
        <span class="gold">grounded in official information.</span></h1>
        <p>Ask about admissions, degree programs, faculties, fees,
        scholarships and campus life. Every answer is retrieved from
        official University of Baltistan sources, with references.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_rag():
    return initialize_rag()


if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


SUGGESTED_QUESTIONS = [
    "What programs does the University of Baltistan offer?",
    "What are the admission requirements?",
    "What faculties are available?",
    "Where is the University of Baltistan located?",
    "How can I contact the university?",
    "What scholarships are available?",
]


with st.sidebar:
    st.markdown("## UoBS AI Assistant")
    st.write(
        "This chatbot uses Retrieval-Augmented Generation (RAG) "
        "to answer questions using the available University of "
        "Baltistan data."
    )

    if st.session_state.get("kb_chunks"):
        st.caption(
            f"Knowledge base: {st.session_state['kb_chunks']} "
            "indexed passages from official UoBS sources."
        )

    st.markdown("### Technology")
    st.markdown(
        "- Python\n"
        "- Streamlit\n"
        "- Sentence Transformers (BAAI/bge-m3)\n"
        "- FAISS vector search\n"
        "- Groq LLM"
    )

    st.markdown("### Links")
    st.markdown(
        "- [University of Baltistan — official website]"
        "(https://uobs.edu.pk/)\n"
        "- [GitHub repository]"
        "(https://github.com/syadabrar985-ship-it/uobs-rag-chatbot)\n"
        "- [Live demo]"
        "(https://uobs-rag-chatbot-dveggtdaccv8exbq3hzzl6.streamlit.app/)\n"
        "- [Author on LinkedIn]"
        "(https://www.linkedin.com/in/syed-abrar-hussain-shah-335345417/)"
    )

    st.markdown("---")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.caption(
        "Answers come only from the indexed university data. "
        "For official decisions, please confirm on uobs.edu.pk."
    )


_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")


def clean_answer(text: str) -> str:
    """Sanitize an assistant answer for Markdown display.

    The LLM sometimes emits literal HTML (e.g. ``<br>`` inside a
    Markdown table cell), which Streamlit shows as raw text. Convert
    line-break tags to a separator that keeps table rows intact
    (``·`` inside table rows, a real newline elsewhere), strip any
    other simple HTML tags while keeping their text, and unescape
    HTML entities. Markdown structure (tables, lists, bold, links)
    and the full answer text are preserved — nothing is truncated.
    """
    if not text:
        return text

    cleaned_lines = []
    for line in str(text).splitlines():
        if line.lstrip().startswith("|"):
            # Table row: a newline would break the row, so separate
            # the in-cell items with a middot instead.
            line = _BR_RE.sub(" · ", line)
        else:
            line = _BR_RE.sub("\n", line)
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines)
    cleaned = _HTML_TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    # Tidy spacing left behind by removed tags, without touching
    # table pipes or list indentation.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" *· *", " · ", cleaned)
    return cleaned.strip()


def render_sources(sources):
    if sources:
        st.markdown("**Sources**")
        for source in sources:
            st.markdown(f"- {source}")


def handle_question(question: str) -> None:
    """Same flow as before: record the question, run the RAG backend,
    show the answer with sources, and store it in the chat history."""
    st.session_state.messages.append(
        {"role": "user", "content": question, "sources": []}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the UoBS knowledge base..."):
            try:
                index, metadata, embedding_model, groq_client = load_rag()
                st.session_state["kb_chunks"] = len(metadata)

                result = ask_uobs(
                    question,
                    index,
                    metadata,
                    embedding_model,
                    groq_client,
                )

                answer = clean_answer(str(result.get("answer", "")).strip())
                sources = result.get("sources", []) or []

                if not answer:
                    answer = (
                        "I couldn't find a reliable answer in the available "
                        "University of Baltistan data."
                    )

                st.markdown(answer)
                render_sources(sources)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

            except Exception:
                st.error(
                    "Sorry, I couldn't process your question right now. "
                    "Please try again."
                )


if not st.session_state.messages:
    st.subheader("Suggested questions")
    columns = st.columns(2)
    for i, question in enumerate(SUGGESTED_QUESTIONS):
        if columns[i % 2].button(question, key=f"suggested_{i}",
                                  use_container_width=True):
            st.session_state.pending_question = question
            st.rerun()


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        content = message["content"]
        if message["role"] == "assistant":
            # Also clean answers stored before this fix existed.
            content = clean_answer(content)
        st.markdown(content)
        if message["role"] == "assistant" and message.get("sources"):
            render_sources(message["sources"])


user_input = st.chat_input("Ask a question about UoBS...")

question_to_ask = None
if user_input and user_input.strip():
    question_to_ask = user_input.strip()
elif st.session_state.pending_question:
    question_to_ask = st.session_state.pending_question
    st.session_state.pending_question = None

if question_to_ask:
    handle_question(question_to_ask)


st.markdown(
    """
    <div class="footer">
        Built by <strong>Syed Abrar Hussain Shah</strong>,
        an aspiring AI engineer · Skardu, Gilgit-Baltistan
    </div>
    """,
    unsafe_allow_html=True,
)
