"""UoBS AI Assistant — simple grey-white interface (same as GB Tourism).

Sidebar: About UOBS / Voice / Online only. No weather, no road news.
Voice: Groq Whisper STT + gTTS TTS. Short valuable answers, language
matching handled in stage5_rag SYSTEM_PROMPT (temp 0.1, max 400).
Index/metadata untouched (466 chunks).
"""
import base64, html, inspect, os, re
from pathlib import Path
from datetime import datetime
import streamlit as st

st.set_page_config(page_title="UoBS AI Assistant", page_icon=":material/school:",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    :root {
        --ink: #16283f; --muted: #6b7686; --line: #e3e6ea;
        --gold: #c9a227; --bg: #f4f5f7; --card: #ffffff;
    }
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
    }
    .stApp, div[data-testid="stAppViewContainer"],
    div[data-testid="stMain"], section[data-testid="stMain"] {
        background: var(--bg) !important; color: var(--ink) !important;
    }
    .block-container {
        max-width: 100%; padding: 0 3rem 7rem;
    }
    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; }
    div[data-testid="stToolbar"] { display: none; }
    div[data-testid="stMarkdownContainer"] p { color: var(--ink); }

    /* ---------------- sidebar: light grey, only 4 sections ---------------- */
    section[data-testid="stSidebar"] {
        background: #f7f8f9 !important;
        border-right: 1px solid var(--line) !important;
        color: var(--ink) !important;
        min-width: 318px !important; max-width: 318px !important;
    }
    section[data-testid="stSidebar"] > div {
        background: transparent !important; width: 318px !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding: 1.6rem 1.5rem 1.2rem;
    }
    section[data-testid="stSidebar"] :is(p, li, span, label) {
        color: var(--ink) !important;
    }
    section[data-testid="stSidebar"] a {
        color: var(--ink) !important; text-decoration: none;
    }
    section[data-testid="stSidebar"] a:hover { text-decoration: underline; }
    section[data-testid="stSidebar"] hr {
        border-color: var(--line) !important; margin: 1.35rem 0;
    }
    section[data-testid="stSidebar"] small { color: var(--muted) !important; }
    button[data-testid="stSidebarCollapseButton"],
    button[data-testid="stSidebarCollapsedControl"],
    div[data-testid="stSidebarCollapsedControl"] button {
        color: var(--ink) !important; background: #ffffff !important;
        border: 1px solid var(--line) !important;
    }

    .side-brand { display: flex; align-items: flex-start; gap: .8rem; }
    .side-brand svg { flex: none; margin-top: .15rem; }
    .side-brand img { flex: none; width: 56px; height: 56px; border-radius: 50%; object-fit: cover; border: 2px solid var(--gold); }
    .side-brand .name {
        font-size: 1.28rem; font-weight: 700; color: var(--ink);
        line-height: 1.25;
    }
    .side-brand .sub {
        font-size: 1.02rem; font-weight: 500; color: var(--ink);
        line-height: 1.3;
    }
    .side-brand .rule, .side-head .rule {
        width: 30px; height: 2px; background: var(--gold);
        margin-top: .45rem; border-radius: 2px;
    }
    .side-head {
        font-size: 1.08rem; font-weight: 600; color: var(--ink);
        margin-bottom: .95rem;
    }
    .side-note { color: var(--muted) !important; font-size: .86rem; }
    .online { display: flex; align-items: center; gap: .55rem;
        font-size: 1rem; font-weight: 500; color: var(--ink); }
    .online .dot {
        width: 11px; height: 11px; border-radius: 50%;
        background: #22a35a; box-shadow: 0 0 0 4px rgba(34,163,90,.16);
    }
    .side-spacer { height: 5vh; }

    /* voice toggle: label left, gold switch right, as in the draft */
    section[data-testid="stSidebar"] div[data-testid="stCheckbox"],
    section[data-testid="stSidebar"] div[data-testid="stToggle"] {
        width: 100% !important;
    }
    section[data-testid="stSidebar"] label[data-baseweb="checkbox"],
    section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label,
    section[data-testid="stSidebar"] div[data-testid="stToggle"] label {
        display: flex !important; flex-direction: row-reverse !important;
        justify-content: space-between !important; align-items: center !important;
        width: 100% !important; font-size: 1rem !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] label[data-baseweb="checkbox"]:has(input:checked) > div:first-of-type,
    section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type,
    section[data-testid="stSidebar"] div[data-testid="stToggle"] label:has(input:checked) > div:first-of-type {
        background-color: var(--gold) !important;
        border-color: var(--gold) !important;
    }

    /* ---------------- header: white band ---------------- */
    .topbar {
        background: #ffffff; border-bottom: 1px solid var(--line);
        margin: 0 -3rem 1.6rem; padding: 1.5rem 3rem 1.25rem;
        display: flex; align-items: flex-start;
        justify-content: space-between; gap: 1.5rem;
    }
    .topbar h1 {
        margin: 0; color: var(--ink) !important;
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 2.85rem; font-weight: 700; line-height: 1.12;
        letter-spacing: .005em;
    }
    .topbar .rule {
        width: 42px; height: 2px; background: var(--gold);
        margin: .55rem 0 .6rem; border-radius: 2px;
    }
    .topbar p {
        margin: 0; color: #55606e !important; font-size: 1.12rem;
        font-weight: 400;
    }

    /* ---------------- chat ---------------- */
    div[data-testid="stChatMessage"] {
        border-radius: 20px; padding: 1.15rem 1.35rem;
        margin-bottom: 1.1rem; line-height: 1.65;
        background: var(--card) !important;
        border: 1px solid var(--line) !important;
        color: var(--ink) !important;
        box-shadow: 0 6px 20px rgba(22,40,63,.05);
        max-width: 700px;
    }
    div[data-testid="stChatMessage"]
        :is(p, span, li, strong, em, code, div[data-testid="stMarkdownContainer"]) {
        color: var(--ink) !important;
    }
    div[data-testid="stChatMessage"] a { color: #24507e !important; }
    /* hide Streamlit avatars; assistant card carries its own header */
    div[data-testid="stChatMessageAvatarAssistant"],
    div[data-testid="stChatMessageAvatarUser"] { display: none !important; }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"]),
    div[data-testid="stChatMessage"]:has([data-testid*="AvatarUser"]) {
        background: #1d2f47 !important; border: none !important;
        color: #ffffff !important; max-width: 440px;
        margin-left: auto; border-radius: 18px;
        padding: .95rem 1.3rem;
    }
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarUser"])
        :is(p, span, li, strong, em, a, code, div[data-testid="stMarkdownContainer"]),
    div[data-testid="stChatMessage"]:has([data-testid*="AvatarUser"])
        :is(p, span, li, strong, em, a, code, div[data-testid="stMarkdownContainer"]) {
        color: #ffffff !important; font-size: 1.05rem;
    }
    .assistant-head {
        display: flex; align-items: center; gap: .85rem;
        margin-bottom: .8rem;
    }
    .assistant-head .avatar {
        flex: none; width: 52px; height: 52px; border-radius: 50%;
        background: #16283f; display: flex; align-items: center;
        justify-content: center;
    }
    .assistant-head .avatar img { width: 100%; height: 100%; border-radius: 50%; object-fit: cover; }
    .assistant-head .name {
        font-size: 1.08rem; font-weight: 700; color: var(--ink);
        line-height: 1.3;
    }
    .assistant-head .when {
        font-size: .9rem; color: var(--muted); line-height: 1.3;
    }
    div[data-testid="stSpinner"] :is(p, span, div) {
        color: var(--ink) !important;
    }

    /* listen + suggestion chips: white pills */
    [class*="st-key-listen_"] button,
    [class*="st-key-suggestion_"] button {
        background: #ffffff !important; color: var(--ink) !important;
        border: 1px solid #d8dce1 !important; border-radius: 12px !important;
        font-size: .98rem !important; font-weight: 500 !important;
        padding: .55rem 1.05rem !important;
        box-shadow: 0 3px 10px rgba(22,40,63,.04) !important;
    }
    [class*="st-key-listen_"] button { border-radius: 10px !important; }
    [class*="st-key-listen_"] button:hover,
    [class*="st-key-suggestion_"] button:hover {
        border-color: var(--gold) !important; color: var(--ink) !important;
        background: #ffffff !important;
    }
    [class*="st-key-suggestion_"] button {
        width: 100%; height: 52px; border-radius: 14px !important;
    }
    [class*="st-key-listen_"] button :is(p, span, div),
    [class*="st-key-suggestion_"] button :is(p, span, div) {
        color: var(--ink) !important;
    }

    /* chat input: white pill, dark send button */
    div[data-testid="stBottom"], div[data-testid="stBottom"] > div,
    div[data-testid="stBottomBlockContainer"],
    div[data-testid="stBottomBlockContainer"] > div {
        background: var(--bg) !important;
    }
    div[data-testid="stChatInput"] {
        border: 1px solid #d8dce1 !important; border-radius: 999px !important;
        background: #ffffff !important; color: var(--ink) !important;
        box-shadow: 0 10px 28px rgba(22,40,63,.10) !important;
        padding: .4rem .55rem;
    }
    div[data-testid="stChatInput"] > div,
    div[data-testid="stChatInput"] div[data-baseweb="textarea"],
    div[data-testid="stChatInput"] div[data-baseweb="base-input"] {
        background: #ffffff !important; color: var(--ink) !important;
    }
    div[data-testid="stChatInput"] textarea {
        background: #ffffff !important; color: var(--ink) !important;
        font-size: 1.02rem !important; caret-color: var(--ink) !important;
    }
    div[data-testid="stChatInput"] textarea::placeholder {
        color: #8a93a1 !important; opacity: 1 !important;
    }
    div[data-testid="stChatInput"] button,
    button[data-testid="stChatInputSubmitButton"] {
        background: #16283f !important; color: #fff !important;
        border: none !important; border-radius: 999px !important;
        opacity: 1 !important;
    }
    div[data-testid="stChatInput"] button :is(svg, span) {
        color: #fff !important; fill: #fff !important;
    }
    div[data-testid="stExpander"] {
        background: #ffffff; border: 1px solid var(--line);
        border-radius: 14px; margin-top: .8rem;
    }
    div[data-testid="stExpander"] summary {
        color: var(--ink); font-weight: 600;
    }

    @media (max-width: 900px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        .topbar { margin: 0 -1rem 1.2rem; padding: 1.1rem 1rem 1rem; }
        .topbar h1 { font-size: 1.9rem; }
        .topbar p { font-size: .98rem; }
        div[data-testid="stChatMessage"] { max-width: 100%; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass

from stage5_rag import ask_uobs, initialize_rag  # noqa: E402
import voice  # noqa: E402

@st.cache_resource
def load_rag():
    return initialize_rag()

if "messages" not in st.session_state:
    st.session_state.messages = []

def queue(q):
    st.session_state.pending_question = q
    st.rerun()

def tts_lang(text):
    return "ur" if re.search(r"[\u0600-\u06FF]", text or "") else "en"

_BR = re.compile(r"<\s*br\s*/?\s*>", re.I)
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
def clean_answer(text):
    if not text: return text
    lines=[]
    for line in str(text).splitlines():
        line = _BR.sub(" \u00b7 " if line.lstrip().startswith("|") else "\n", line)
        lines.append(line)
    cleaned = html.unescape(_TAG.sub("", "\n".join(lines)))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()

def _logo_img(filename, alt):
    try:
        data = base64.b64encode((Path(__file__).with_name(filename)).read_bytes()).decode()
        return f'<img src="data:image/png;base64,{data}" alt="{alt}">'
    except Exception:
        return ""

SCHOOL_SVG = _logo_img("uobs-logo.png", "UOBS logo")

with st.sidebar:
    st.markdown(f'<div class="side-brand">{SCHOOL_SVG}<div>'
                '<div class="name">UoBS</div><div class="sub">AI Assistant</div>'
                '<div class="rule"></div></div></div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown('<div class="side-head">About UOBS<div class="rule"></div></div>',
                unsafe_allow_html=True)
    st.markdown("University of Baltistan, Skardu. Ask about admissions, "
                "fees and programs. Answers come from official UoBS data; "
                "confirm official decisions on uobs.edu.pk.")
    st.markdown("---")
    st.markdown('<div class="side-head">Voice<div class="rule"></div></div>',
                unsafe_allow_html=True)
    voice_answers = st.toggle("Speak answers aloud", value=True)
    st.markdown('<div class="side-spacer"></div>', unsafe_allow_html=True)
    st.markdown('<div class="online"><span class="dot"></span>Online</div>',
                unsafe_allow_html=True)

st.markdown(
    '<div class="topbar"><div><h1>UoBS AI Assistant</h1>'
    '<div class="rule"></div>'
    '<p>Your guide to the University of Baltistan, Skardu</p></div></div>',
    unsafe_allow_html=True)

def render_assistant(content, sources, key):
    head = (f'<div class="assistant-head"><div class="avatar">{SCHOOL_SVG}</div>'
            f'<div><div class="name">UoBS AI Assistant</div>'
            f'<div class="when">{datetime.now().strftime("%I:%M %p")}</div></div></div>')
    st.markdown(head, unsafe_allow_html=True)
    st.markdown(content)
    if sources:
        st.markdown("**Sources**")
        for s in sources:
            st.markdown(f"- {s}")
    if st.button("Listen", key=f"listen_{key}"):
        try:
            st.audio(voice.synthesize(content, lang=tts_lang(content)),
                     format="audio/mp3")
        except Exception:
            st.caption("Voice is unavailable right now.")

for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        if m["role"] == "assistant":
            render_assistant(clean_answer(m["content"]), m.get("sources", []), i)
        else:
            st.markdown(m["content"])

SUGGESTIONS = [
    "What are the admission requirements?",
    "What is the fee structure?",
    "What programs does UoBS offer?",
]
cols = st.columns(3)
for i, q in enumerate(SUGGESTIONS):
    with cols[i]:
        if st.button(q, key=f"suggestion_{i}"):
            queue(q)

voice_question = None
supports_audio = "accept_audio" in inspect.signature(st.chat_input).parameters
if not supports_audio:
    with st.expander("Ask by voice"):
        audio = st.audio_input("Record your question", key="voice_recorder")
        if audio is not None:
            sig = hash(audio.getvalue())
            if st.session_state.get("last_audio_sig") != sig:
                st.session_state.last_audio_sig = sig
                try:
                    voice_question = voice.transcribe(audio.getvalue())
                except Exception:
                    st.caption("Voice transcription is unavailable right now.")

kwargs = {"accept_audio": True} if supports_audio else {}
value = st.chat_input("Ask anything about University of Baltistan...", **kwargs)
question = None
if value:
    text = value.text if supports_audio else value
    if supports_audio and getattr(value, "audio", None):
        try:
            voice_question = voice.transcribe(value.audio.getvalue())
        except Exception:
            st.caption("Voice transcription is unavailable right now.")
    if text and text.strip():
        question = text.strip()
question = question or voice_question or st.session_state.pop("pending_question", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question, "sources": []})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the UoBS knowledge base..."):
            try:
                index, metadata, model, client = load_rag()
                result = ask_uobs(question, index, metadata, model, client)
                answer = clean_answer(str(result.get("answer", "")).strip()) or \
                    "I couldn't find reliable information about this in the available University of Baltistan data."
                sources = result.get("sources", []) or []
            except Exception:
                answer, sources = "Sorry, I couldn't process your question right now. Please try again.", []
        render_assistant(answer, sources, len(st.session_state.messages))
        if voice_answers:
            try:
                st.audio(voice.synthesize(answer, lang=tts_lang(answer)),
                         format="audio/mp3", autoplay=True)
            except Exception:
                pass
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources})
