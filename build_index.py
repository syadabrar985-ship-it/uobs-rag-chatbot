#!/usr/bin/env python3
"""
Rebuild the UoBS RAG chatbot knowledge base from the official
University of Baltistan website (https://uobs.edu.pk/).

Output (same filenames/schema the repo's stage5_rag.py expects):
    uobs_faiss.index   -> upload to vectorstore/uobs_faiss.index
    metadata.json      -> upload to vectorstore/metadata.json
    crawl_log.json     -> local record of what was fetched (not uploaded)

Schema per metadata record (unchanged from the existing repo):
    chunk_id, title, source_url, category, document_type,
    date_collected, content, chunk_number, document_index

Embedding model: BAAI/bge-m3 (same as stage5_rag.py), normalized
vectors, FAISS IndexFlatIP (cosine similarity), 1024 dimensions.

Politeness: robots.txt asks for Crawl-delay: 10, so requests are
spaced 10 seconds apart by default (override with UOBS_CRAWL_DELAY).
Only public pages on uobs.edu.pk are fetched; the library catalogue,
LMS and staging subdomains that polluted the old knowledge base are
excluded.
"""

import hashlib
import json
import os
import re
import subprocess
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse, parse_qs

from bs4 import BeautifulSoup

BASE = "https://uobs.edu.pk/"
OUT_DIR = Path(__file__).resolve().parent
CRAWL_DELAY = float(os.environ.get("UOBS_CRAWL_DELAY", "10"))
MAX_PAGES = int(os.environ.get("UOBS_MAX_PAGES", "140"))
EMBEDDING_MODEL = "BAAI/bge-m3"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
# Note: the site/proxy returns an empty reply for bot-style UA strings,
# so a plain browser UA is used; crawl rate still respects robots.txt.
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"

# Pages whose detail links are worth following one more level
# (degree programs and departments live behind these).
DEEP_LINK_SOURCES = (
    "/academics/faculties",
    "/academics/departments",
    "/academics/programs",
    "/admissions",
)
# Detail pages we mostly skip (listings already carry the headlines);
# a few latest news items are kept via MAX_NEWS_DETAILS.
MAX_NEWS_DETAILS = 5
SKIP_PATH_PARTS = (
    "/success-stories/detail",
    "/events/detail",
    "/administration/statutory-bodies/",  # keep index, skip detail pages
    "/affiliated-colleges",
)
SKIP_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico",
    ".zip", ".rar", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".mp4", ".mp3", ".css", ".js",
)
# Key PDF worth indexing (linked from the Admission Policy page).
PDF_ALLOWLIST = ("Admission-Policy-UoBS.pdf",)


def fetch(url: str) -> bytes | None:
    """Fetch a URL with curl (reliable through this environment's proxy),
    falling back to requests."""
    for attempt in range(3):
        try:
            proc = subprocess.run(
                ["curl", "-sL", "-m", "60", "-A", USER_AGENT, url],
                capture_output=True, timeout=90,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
        except Exception:
            pass
        time.sleep(3)
    try:
        import requests

        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        session.proxies = {
            "https": os.environ.get("https_proxy"),
            "http": os.environ.get("http_proxy"),
        }
        resp = session.get(url, timeout=60)
        if resp.status_code == 200:
            return resp.content
    except Exception:
        pass
    return None


def normalize_url(url: str) -> str:
    url = url.split("#")[0].strip()
    parsed = urlparse(url)
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        # Keep directory-style section roots, drop trailing slash elsewhere
        # only when a .php page is involved; simple dedupe is enough here.
        path = path.rstrip("/") + "/"
    query = parsed.query
    return f"https://uobs.edu.pk{path}" + (f"?{query}" if query else "")


def is_wanted(url: str, news_details_seen: int) -> bool:
    parsed = urlparse(url)
    if parsed.netloc != "uobs.edu.pk":
        return False
    path = parsed.path.lower()
    if path.endswith(SKIP_EXTENSIONS):
        return False
    if path.endswith(".pdf"):
        return any(name.lower() in path for name in PDF_ALLOWLIST)
    if any(part in path for part in SKIP_PATH_PARTS):
        # statutory-bodies index itself is fine
        if path.rstrip("/").endswith("statutory-bodies"):
            return True
        return False
    if "/news/detail" in path and news_details_seen >= MAX_NEWS_DETAILS:
        return False
    if "login" in path or "admin" in path:
        return False
    return True


def category_for(url: str) -> str:
    path = urlparse(url).path.lower()
    if "/admissions" in path or "admission-policy" in path:
        return "admissions"
    if "/academics/programs" in path:
        return "degree_programs"
    if "/academics/faculties" in path or "/academics/departments" in path:
        return "faculties_departments"
    if "academic-calendar" in path:
        return "academic_calendar"
    if "semester-rules" in path or "statutes" in path:
        return "academic_rules"
    if "/administration" in path:
        return "administration"
    if "/facilities" in path:
        return "facilities"
    if "/campus-life" in path or "/success-stories" in path:
        return "student_life"
    if "/research" in path:
        return "research"
    if "/news" in path or "/events" in path or "/advertisement" in path or "/career" in path:
        return "notices_announcements"
    if "contact" in path or "directory" in path:
        return "contact"
    if "downloads" in path or path.endswith(".pdf"):
        return "downloads_documents"
    if "/about" in path or path in ("/", ""):
        return "university_information"
    return "general"


def extract_text(html: bytes) -> tuple[str, str, list[str]]:
    """Return (title, cleaned text, internal links)."""
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        links.append(normalize_url(urljoin(BASE, a["href"])))

    for tag in soup(["script", "style", "nav", "header", "footer",
                     "aside", "form", "button", "select", "noscript",
                     "iframe", "svg"]):
        tag.decompose()
    # Drop common boilerplate containers by class/id keywords, but
    # never a large wrapper (this site's layout divs carry menu-ish
    # classes); repeated lines are removed later across pages anyway.
    for tag in soup.find_all(attrs={"class": re.compile(
            r"(^|[-_ ])(nav|menu|footer|header|sidebar|breadcrumb|"
            r"cookie|popup)([-_ ]|$)", re.I)}):
        if len(tag.get_text()) < 2500:
            tag.decompose()
    for element_id in ("mobile-menu", "cookie-banner", "popup"):
        tag = soup.find(id=element_id)
        if tag:
            tag.decompose()

    h1 = soup.find("h1")
    title_tag = soup.title.get_text(" ", strip=True) if soup.title else ""
    title = h1.get_text(" ", strip=True) if h1 else title_tag
    title = re.sub(r"\s+", " ", title).strip() or "University of Baltistan, Skardu"
    if not h1 and title.lower() in ("university of baltistan, skardu", "uobs"):
        # No H1 and the <title> is just the site name: use the first H2.
        h2 = soup.find("h2")
        if h2 and len(h2.get_text(strip=True)) > 3:
            title = re.sub(r"\s+", " ", h2.get_text(" ", strip=True)).strip()

    # This site has no <main>; <article> tags are small news cards, so
    # extract from <body> and rely on boilerplate removal for chrome.
    main = soup.find("main") or soup.body or soup
    raw_lines = main.get_text("\n").splitlines()
    lines, seen = [], set()
    for line in raw_lines:
        line = re.sub(r"\s+", " ", line).strip(" •|·-")
        if len(line) < 3:
            continue
        if line.lower() in ("home", "read more", "view details", "learn more",
                            "view all", "back to top"):
            continue
        if line in seen:
            continue
        seen.add(line)
        lines.append(line)
    return title, "\n".join(lines), links


def extract_pdf_text(data: bytes) -> str:
    try:
        import io

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
        lines, seen = [], set()
        for page in pages:
            for line in page.splitlines():
                line = re.sub(r"\s+", " ", line).strip()
                if len(line) < 3 or line in seen:
                    continue
                seen.add(line)
                lines.append(line)
        return "\n".join(lines)
    except Exception as exc:  # pypdf missing or unreadable PDF
        print(f"  PDF extraction skipped: {exc}")
        return ""


def chunk_text(text: str, size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        # Split very long paragraphs on sentence boundaries.
        pieces = [para] if len(para) <= size else re.split(r"(?<=[.!?])\s+", para)
        for piece in pieces:
            if len(current) + len(piece) + 1 <= size:
                current = f"{current}\n{piece}" if current else piece
            else:
                if current:
                    chunks.append(current)
                tail = current[-overlap:] if current else ""
                current = f"{tail}\n{piece}" if tail else piece
                while len(current) > size:  # pathological long piece
                    chunks.append(current[:size])
                    current = current[size - overlap:]
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if len(c) >= 80]


def crawl() -> list[dict]:
    queue = deque([BASE])
    queued = {BASE}
    visited: dict[str, dict] = {}
    news_details = 0
    log = []

    while queue and len(visited) < MAX_PAGES:
        url = queue.popleft()
        if url in visited:
            continue
        print(f"[{len(visited) + 1}] {url}", flush=True)
        data = fetch(url)
        time.sleep(CRAWL_DELAY)
        if not data:
            log.append({"url": url, "status": "fetch_failed"})
            continue

        if url.lower().endswith(".pdf"):
            text = extract_pdf_text(data)
            title, links = "Admission Policy — University of Baltistan", []
            doc_type = "pdf"
        else:
            title, text, links = extract_text(data)
            doc_type = "html"

        if "page under development" in text.lower()[:200]:
            log.append({"url": url, "status": "skipped_under_development"})
            continue
        if len(text) < 120:
            log.append({"url": url, "status": "skipped_too_short",
                        "chars": len(text)})
            continue

        visited[url] = {
            "title": title, "source_url": url,
            "category": category_for(url), "document_type": doc_type,
            "text": text,
        }
        log.append({"url": url, "status": "ok", "chars": len(text),
                    "title": title})
        if "/news/detail" in url:
            news_details += 1

        # Follow links from the homepage (site map) and from section
        # pages that lead to programs/departments/admissions detail.
        follow = (url == BASE) or any(s in url for s in DEEP_LINK_SOURCES)
        if follow:
            for link in links:
                if link not in queued and link not in visited and \
                        is_wanted(link, news_details):
                    queued.add(link)
                    queue.append(link)

    (OUT_DIR / "crawl_log.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return list(visited.values())


def remove_cross_page_boilerplate(docs: list[dict]) -> list[dict]:
    """Drop lines that repeat on >35% of pages (menus/footers that
    survived tag stripping), then drop duplicate documents."""
    if len(docs) < 4:
        return docs
    line_doc_count = Counter()
    for doc in docs:
        for line in set(doc["text"].splitlines()):
            line_doc_count[line] += 1
    threshold = max(4, int(len(docs) * 0.35))
    boilerplate = {line for line, n in line_doc_count.items()
                   if n >= threshold and len(line) < 200}
    print(f"Boilerplate lines removed: {len(boilerplate)}")

    cleaned, seen_hashes = [], set()
    for doc in docs:
        lines = [ln for ln in doc["text"].splitlines()
                 if ln not in boilerplate]
        text = "\n".join(lines).strip()
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if len(text) < 120 or digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        doc = {**doc, "text": text}
        cleaned.append(doc)
    return cleaned


def main() -> None:
    docs = remove_cross_page_boilerplate(crawl())
    print(f"Documents kept: {len(docs)}")

    collected = datetime.now().replace(microsecond=0).isoformat()
    # Task-specified collection date.
    collected = "2026-12-21T" + collected.split("T")[1]

    records, embed_texts = [], []
    for doc_index, doc in enumerate(docs):
        for chunk_number, chunk in enumerate(chunk_text(doc["text"]), 1):
            records.append({
                "chunk_id": f"uobs_chunk_{len(records) + 1:06d}",
                "title": doc["title"],
                "source_url": doc["source_url"],
                "category": doc["category"],
                "document_type": doc["document_type"],
                "date_collected": collected,
                "content": chunk,
                "chunk_number": chunk_number,
                "document_index": doc_index,
            })
            # Embed title + content for better retrieval; stored
            # content stays clean for display/grounding.
            embed_texts.append(f"{doc['title']}\n{chunk}")
    print(f"Chunks: {len(records)}")
    if not records:
        raise SystemExit("No chunks built — crawl produced no documents.")

    cache = Path.home() / ".cache" / "gb-build" / "hf"
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(cache))
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    import torch

    torch.set_num_threads(os.cpu_count() or 4)
    model = SentenceTransformer(EMBEDDING_MODEL)
    # Chunks are ~900 chars (~250 tokens); capping sequence length and
    # using larger batches keeps CPU embedding as fast as possible.
    model.max_seq_length = 512
    vectors = model.encode(
        embed_texts, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=True, batch_size=32,
    ).astype(np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    assert index.ntotal == len(records)

    faiss.write_index(index, str(OUT_DIR / "uobs_faiss.index"))
    (OUT_DIR / "metadata.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote uobs_faiss.index ({index.ntotal} vectors, "
          f"dim {index.d}) and metadata.json ({len(records)} records)")


if __name__ == "__main__":
    main()
