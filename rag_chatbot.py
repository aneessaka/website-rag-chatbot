"""
Website-Aware RAG Chatbot - single-file demo
============================================

Crawl a website -> clean text -> chunk -> local embeddings -> ChromaDB ->
top-k cosine retrieval with a confidence floor -> grounded answer from
an OpenAI-compatible LLM, with source snippets shown under every answer.

Run modes
---------
  streamlit run rag_chatbot.py                      # chat UI (default)
  python rag_chatbot.py ingest --url https://x.com  # crawl + index from CLI
  python rag_chatbot.py ask "what do you sell?"     # one-shot CLI query
  python rag_chatbot.py stats                       # index status
  python rag_chatbot.py reset                       # wipe the index
  python rag_chatbot.py models                      # list models your key can use
  python rag_chatbot.py api                         # optional JSON API (FastAPI)

Everything except the LLM call runs locally and free.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import re
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Iterable
from xml.etree import ElementTree
from urllib import robotparser
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # dotenv is optional
    pass


# ----------------------------------------------------------------------------
# 1. CONFIG  — every knob the spec calls for lives here
# ----------------------------------------------------------------------------

TARGET_URL = os.getenv("TARGET_URL", "https://example.com")  # crawl seed

MAX_PAGES = int(os.getenv("MAX_PAGES", "50"))                # crawler cap
CRAWL_DELAY = float(os.getenv("CRAWL_DELAY", "0.4"))         # politeness, seconds
REQUEST_TIMEOUT = 15
RESPECT_ROBOTS = os.getenv("RESPECT_ROBOTS", "1") == "1"
USER_AGENT = "RAG-Demo-Bot/1.0 (+contact: your-email@example.com)"

CHUNK_TOKENS = 500                                           # ~500 tokens/chunk
CHUNK_OVERLAP = 50                                           # 50 token overlap
MIN_PAGE_WORDS = 30                                          # skip thin pages

EMBED_MODEL = "all-MiniLM-L6-v2"                             # local, free

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_store")       # persistent on disk
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "website_docs")

TOP_K = 4                                                    # top-4 chunks
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.3"))   # confidence floor

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "openai/gpt-oss-20b")
# Any OpenAI-compatible endpoint works (Groq, OpenRouter, Together, a local vLLM).
# Leave unset for OpenAI itself.
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL") or None
LLM_TEMPERATURE = 0.1
NO_ANSWER = "I don't have that information."

SYSTEM_PROMPT = f"""You are a website support assistant. You answer ONLY from the \
CONTEXT passages provided below, which were retrieved from the company's own website.

Hard rules:
1. Use ONLY facts stated in the CONTEXT. Never use outside or prior knowledge.
2. If the CONTEXT does not contain the answer, reply with exactly: {NO_ANSWER}
3. Never guess, infer beyond the text, or fill gaps with plausible-sounding detail.
4. Cite the passages you used inline as [1], [2], matching the numbers in CONTEXT.
5. Keep answers short and factual — 1 to 4 sentences unless the user asks for detail.
6. If the CONTEXT partially answers the question, give the part it supports and say \
plainly which part is not covered."""


# ----------------------------------------------------------------------------
# 2. TOKEN COUNTING  (tiktoken when available, word heuristic otherwise)
# ----------------------------------------------------------------------------

try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - fallback path
    _ENC = None


def count_tokens(text: str) -> int:
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, int(len(text.split()) * 1.3))


def tail_by_tokens(text: str, n: int) -> str:
    """Last ~n tokens of text — used to build chunk overlap."""
    if n <= 0:
        return ""
    if _ENC is not None:
        ids = _ENC.encode(text)
        return _ENC.decode(ids[-n:]).strip()
    words = text.split()
    return " ".join(words[-max(1, int(n / 1.3)):]).strip()


def head_by_tokens(text: str, n: int) -> str:
    if _ENC is not None:
        return _ENC.decode(_ENC.encode(text)[:n]).strip()
    return " ".join(text.split()[: max(1, int(n / 1.3))]).strip()


# ----------------------------------------------------------------------------
# 3. SCRAPER  — same-domain BFS crawl, main content only
# ----------------------------------------------------------------------------

BOILERPLATE_TAGS = [
    "script", "style", "noscript", "nav", "header", "footer", "aside",
    "form", "svg", "iframe", "button", "figure", "template", "dialog",
]

# elements whose id/class strongly suggest chrome rather than content
BOILERPLATE_PATTERN = re.compile(
    r"(nav|menu|sidebar|footer|header|breadcrumb|cookie|consent|banner|popup|"
    r"modal|subscribe|newsletter|social|share|advert|\bads?\b|promo|skip-link)",
    re.I,
)

CONTENT_SELECTORS = [
    "main", "article", "[role='main']", "#main", "#content", "#main-content",
    ".main-content", ".post-content", ".entry-content", ".article-body",
    ".content", "#primary",
]

BLOCK_TAGS = ["p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "td", "dd", "dt"]

SKIP_EXTENSIONS = (
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".zip",
    ".rar", ".gz", ".mp4", ".mp3", ".avi", ".mov", ".doc", ".docx", ".xls",
    ".xlsx", ".ppt", ".pptx", ".css", ".js", ".json", ".xml", ".rss", ".woff",
    ".woff2", ".ttf", ".dmg", ".exe",
)


@dataclass
class Page:
    url: str
    title: str
    text: str


def normalize_url(url: str) -> str:
    """Drop fragments and tracking params, normalise trailing slash."""
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    query = parsed.query
    if query:
        keep = [
            kv for kv in query.split("&")
            if kv and not kv.split("=")[0].lower().startswith(("utm_", "fbclid", "gclid", "ref"))
        ]
        query = "&".join(keep)
    path = parsed.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    rebuilt = f"{parsed.scheme}://{parsed.netloc.lower()}{path}"
    return f"{rebuilt}?{query}" if query else rebuilt


def same_site(url: str, root_netloc: str) -> bool:
    netloc = urlparse(url).netloc.lower()
    root = root_netloc.lower()
    return netloc == root or netloc == f"www.{root}" or f"www.{netloc}" == root


def _strip_boilerplate(soup: BeautifulSoup) -> None:
    for tag in soup(BOILERPLATE_TAGS):
        tag.decompose()
    for el in soup.find_all(attrs={"class": BOILERPLATE_PATTERN}):
        el.decompose()
    for el in soup.find_all(attrs={"id": BOILERPLATE_PATTERN}):
        el.decompose()
    for el in soup.find_all(attrs={"role": re.compile(r"(navigation|banner|contentinfo)", re.I)}):
        el.decompose()
    for el in soup.find_all(attrs={"aria-hidden": "true"}):
        el.decompose()


def _pick_content_node(soup: BeautifulSoup):
    """Best main-content container: known selectors first, densest text wins."""
    best, best_len = None, 0
    for selector in CONTENT_SELECTORS:
        for node in soup.select(selector):
            length = len(node.get_text(" ", strip=True))
            if length > best_len:
                best, best_len = node, length
    if best is not None and best_len > 200:
        return best
    # fall back to the densest <div>/<section>, else <body>
    for node in soup.find_all(["div", "section"]):
        length = len(node.get_text(" ", strip=True))
        if length > best_len:
            best, best_len = node, length
    return best if best is not None and best_len > 200 else (soup.body or soup)


def extract_text(html: str) -> tuple[str, str]:
    """Return (title, clean paragraph-separated text) from raw HTML."""
    soup = BeautifulSoup(html, "lxml" if _has_lxml() else "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title and soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)

    _strip_boilerplate(soup)
    node = _pick_content_node(soup)

    blocks: list[str] = []
    for el in node.find_all(BLOCK_TAGS):
        # skip nested duplicates (e.g. a <p> inside a <td> we already took)
        if el.find(BLOCK_TAGS):
            continue
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if len(text) < 3:
            continue
        if el.name.startswith("h") and len(el.name) == 2:
            text = text.rstrip(":") + ":"
        blocks.append(text)

    if not blocks:  # pages built from bare divs
        raw = node.get_text("\n", strip=True)
        blocks = [re.sub(r"\s+", " ", b).strip() for b in raw.split("\n") if len(b.strip()) > 2]

    # drop consecutive duplicates (repeated menu labels that survived stripping)
    deduped: list[str] = []
    for block in blocks:
        if not deduped or deduped[-1] != block:
            deduped.append(block)

    return title, "\n\n".join(deduped)


def _has_lxml() -> bool:
    try:
        import lxml  # noqa: F401

        return True
    except Exception:
        return False


def strip_shared_boilerplate(pages: list[Page], ratio: float = 0.6) -> list[Page]:
    """Remove lines that repeat across most pages (leftover nav/footer strings)."""
    if len(pages) < 4:
        return pages
    counter: Counter[str] = Counter()
    for page in pages:
        counter.update(set(page.text.split("\n\n")))
    threshold = max(3, int(len(pages) * ratio))
    common = {line for line, n in counter.items() if n >= threshold and len(line) < 300}
    if not common:
        return pages
    cleaned: list[Page] = []
    for page in pages:
        kept = [b for b in page.text.split("\n\n") if b not in common]
        cleaned.append(Page(page.url, page.title, "\n\n".join(kept)))
    return cleaned


def _sitemap_links(session: requests.Session, sitemap_url: str, root_netloc: str, seen: set[str]) -> list[str]:
    """Read a sitemap or nested sitemap index, including gzip-compressed XML."""
    if sitemap_url in seen:
        return []
    seen.add(sitemap_url)
    try:
        response = session.get(sitemap_url, timeout=REQUEST_TIMEOUT)
        if response.status_code != 200:
            return []
        payload = response.content
        if sitemap_url.lower().endswith(".gz") or response.headers.get("Content-Type", "").lower().endswith("gzip"):
            payload = gzip.decompress(payload)
        root = ElementTree.fromstring(payload)
    except (requests.RequestException, OSError, ElementTree.ParseError):
        return []

    links: list[str] = []
    tag = root.tag.rsplit("}", 1)[-1].lower()
    for loc in root.findall(".//{*}loc"):
        if not loc.text:
            continue
        url = normalize_url(loc.text.strip())
        if not same_site(url, root_netloc):
            continue
        if tag == "sitemapindex":
            links.extend(_sitemap_links(session, url, root_netloc, seen))
        elif not urlparse(url).path.lower().endswith(SKIP_EXTENSIONS):
            links.append(url)
    return links


def _sitemap_frontier(session: requests.Session, start_url: str, root_netloc: str) -> list[str]:
    root = urlparse(start_url)
    candidates = [
        f"{root.scheme}://{root.netloc}/sitemap.xml",
        f"{root.scheme}://{root.netloc}/sitemap_index.xml",
    ]
    try:
        robots = session.get(f"{root.scheme}://{root.netloc}/robots.txt", timeout=REQUEST_TIMEOUT)
        if robots.status_code == 200:
            candidates.extend(
                line.split(":", 1)[1].strip()
                for line in robots.text.splitlines()
                if line.lower().startswith("sitemap:") and ":" in line
            )
    except requests.RequestException:
        pass

    seen: set[str] = set()
    urls: list[str] = []
    for sitemap_url in candidates:
        urls.extend(_sitemap_links(session, normalize_url(sitemap_url), root_netloc, seen))
    return list(dict.fromkeys(urls))


def _crawl_with_playwright(start_url: str, max_pages: int, on_progress=None) -> list[Page]:
    """Best-effort rendering fallback for sites whose content is client-generated."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Client-rendered content detected; install with: pip install playwright && playwright install chromium")
        return []

    root = urlparse(start_url)
    queue: deque[str] = deque([start_url])
    seen = {start_url}
    pages: list[Page] = []
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            while queue and len(pages) < max_pages:
                url = queue.popleft()
                try:
                    page.goto(url, wait_until="networkidle", timeout=REQUEST_TIMEOUT * 1000)
                    title, text = extract_text(page.content())
                except Exception:
                    continue
                if len(text.split()) >= MIN_PAGE_WORDS:
                    pages.append(Page(url, title or url, text))
                    if on_progress:
                        on_progress(len(pages), max_pages, f"rendered {url}")
                for href in page.locator("a[href]").evaluate_all("links => links.map(link => link.href)"):
                    nxt = normalize_url(href)
                    if nxt not in seen and same_site(nxt, root.netloc):
                        seen.add(nxt)
                        queue.append(nxt)
            browser.close()
    except Exception as exc:
        print(f"Playwright fallback unavailable: {exc}")
        return []
    return strip_shared_boilerplate(pages)


def crawl(
    start_url: str,
    max_pages: int = MAX_PAGES,
    delay: float = CRAWL_DELAY,
    respect_robots: bool = RESPECT_ROBOTS,
    on_progress=None,
) -> list[Page]:
    """Breadth-first crawl of one site. Returns cleaned pages."""
    start_url = normalize_url(start_url)
    root = urlparse(start_url)
    if not root.scheme.startswith("http"):
        raise ValueError(f"URL must start with http:// or https:// — got {start_url!r}")

    robots = None
    if respect_robots:
        robots = robotparser.RobotFileParser()
        robots.set_url(f"{root.scheme}://{root.netloc}/robots.txt")
        try:
            robots.read()
        except Exception:
            robots = None

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.8"})

    sitemap_urls = _sitemap_frontier(session, start_url, root.netloc)
    strategy = "sitemap" if sitemap_urls else "BFS"
    if on_progress:
        on_progress(0, max_pages, f"crawl strategy: {strategy}")
    frontier = sitemap_urls[:max_pages] if sitemap_urls else [start_url]
    if start_url not in frontier:
        frontier.insert(0, start_url)
    queue: deque[str] = deque(frontier)
    seen: set[str] = {start_url}
    pages: list[Page] = []

    while queue and len(pages) < max_pages:
        url = queue.popleft()
        if robots is not None and not robots.can_fetch(USER_AGENT, url):
            continue
        try:
            resp = session.get(url, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        except requests.RequestException as exc:
            if on_progress:
                on_progress(len(pages), max_pages, f"skip {url} ({exc.__class__.__name__})")
            continue

        content_type = resp.headers.get("Content-Type", "").lower()
        if resp.status_code != 200 or "html" not in content_type:
            continue

        # requests defaults to ISO-8859-1 when the server declares no charset,
        # which mangles quotes/dashes — sniff the real encoding instead.
        if "charset" not in content_type:
            resp.encoding = resp.apparent_encoding or resp.encoding or "utf-8"

        html = resp.text
        title, text = extract_text(html)
        if len(text.split()) >= MIN_PAGE_WORDS:
            pages.append(Page(url=url, title=title or url, text=text))
            if on_progress:
                on_progress(len(pages), max_pages, url)

        # queue same-domain links
        link_soup = BeautifulSoup(html, "lxml" if _has_lxml() else "html.parser")
        for a in link_soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith(("mailto:", "tel:", "javascript:", "#")):
                continue
            nxt = normalize_url(urljoin(resp.url, href))
            if nxt in seen or not same_site(nxt, root.netloc):
                continue
            if urlparse(nxt).path.lower().endswith(SKIP_EXTENSIONS):
                continue
            seen.add(nxt)
            queue.append(nxt)

        time.sleep(delay)

    pages = strip_shared_boilerplate(pages)
    average_words = sum(len(page.text.split()) for page in pages) / len(pages) if pages else 0
    if len(pages) < 3 or average_words < 50:
        rendered = _crawl_with_playwright(start_url, max_pages, on_progress)
        if rendered:
            return rendered
    return pages


# ----------------------------------------------------------------------------
# 4. CHUNKING  — paragraph-aware, ~500 tokens, 50 token overlap
# ----------------------------------------------------------------------------

def _split_oversized(paragraph: str, target: int) -> list[str]:
    """A paragraph longer than `target` is split on sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    out: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for sentence in sentences:
        n = count_tokens(sentence)
        if n > target:  # one monster sentence: hard-cut by tokens
            if buf:
                out.append(" ".join(buf))
                buf, buf_tokens = [], 0
            rest = sentence
            while count_tokens(rest) > target:
                head = head_by_tokens(rest, target)
                out.append(head)
                rest = rest[len(head):].strip()
            if rest:
                buf, buf_tokens = [rest], count_tokens(rest)
            continue
        if buf and buf_tokens + n > target:
            out.append(" ".join(buf))
            buf, buf_tokens = [], 0
        buf.append(sentence)
        buf_tokens += n
    if buf:
        out.append(" ".join(buf))
    return out


def chunk_text(text: str, target: int = CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Pack paragraphs into ~`target` token chunks with `overlap` token carry-over."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    units: list[str] = []
    for paragraph in paragraphs:
        if count_tokens(paragraph) <= target:
            units.append(paragraph)
        else:
            units.extend(_split_oversized(paragraph, target))

    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for unit in units:
        n = count_tokens(unit)
        if buf and buf_tokens + n > target:
            chunk = "\n\n".join(buf)
            chunks.append(chunk)
            carry = tail_by_tokens(chunk, overlap)
            buf = [carry] if carry else []
            buf_tokens = count_tokens(carry) if carry else 0
        buf.append(unit)
        buf_tokens += n
    if buf:
        tail = "\n\n".join(buf)
        if tail.strip():
            chunks.append(tail)
    return [c for c in chunks if count_tokens(c) > 20]


def build_records(pages: Iterable[Page]) -> list[dict]:
    """Pages -> chunk records ready for the vector store."""
    records: list[dict] = []
    for page in pages:
        for i, chunk in enumerate(chunk_text(page.text)):
            uid = hashlib.sha1(f"{page.url}#{i}".encode()).hexdigest()
            records.append(
                {
                    "id": uid,
                    "document": chunk,
                    "metadata": {
                        "url": page.url,
                        "title": page.title[:300],
                        "chunk_index": i,
                        "tokens": count_tokens(chunk),
                    },
                }
            )
    return records


# ----------------------------------------------------------------------------
# 5. EMBEDDINGS  — sentence-transformers, local and free
# ----------------------------------------------------------------------------

_MODEL = None


def get_embedder():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(EMBED_MODEL)
    return _MODEL


def embed(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    model = get_embedder()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,   # unit vectors -> clean cosine scores
        show_progress_bar=False,
    )
    return vectors.tolist()


# ----------------------------------------------------------------------------
# 6. VECTOR STORE  — persistent ChromaDB, cosine space
# ----------------------------------------------------------------------------

_CLIENT = None


def get_client():
    global _CLIENT
    if _CLIENT is None:
        import chromadb
        from chromadb.config import Settings

        os.makedirs(CHROMA_DIR, exist_ok=True)
        _CLIENT = chromadb.PersistentClient(
            path=CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
    return _CLIENT


def get_collection():
    client = get_client()
    try:
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},   # cosine similarity
        )
    except Exception:  # newer Chroma config style
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
        )


def reset_index() -> None:
    try:
        get_client().delete_collection(COLLECTION_NAME)
    except Exception:
        pass


def index_records(records: list[dict], on_progress=None) -> int:
    if not records:
        return 0
    collection = get_collection()
    batch = 128
    for start in range(0, len(records), batch):
        part = records[start : start + batch]
        docs = [r["document"] for r in part]
        collection.upsert(
            ids=[r["id"] for r in part],
            documents=docs,
            metadatas=[r["metadata"] for r in part],
            embeddings=embed(docs),
        )
        if on_progress:
            on_progress(min(start + batch, len(records)), len(records))
    return len(records)


def collection_size() -> int:
    try:
        return get_collection().count()
    except Exception:
        return 0


# ----------------------------------------------------------------------------
# 7. RETRIEVAL  — top-4 cosine, confidence floor
# ----------------------------------------------------------------------------

@dataclass
class Hit:
    text: str
    url: str
    title: str
    similarity: float
    metadata: dict = field(default_factory=dict)


def retrieve(question: str, top_k: int = TOP_K, min_similarity: float = MIN_SIMILARITY) -> list[Hit]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=embed([question]),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    hits: list[Hit] = []
    for doc, meta, dist in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        similarity = 1.0 - float(dist)      # chroma cosine distance -> similarity
        if similarity < min_similarity:     # below the confidence floor: drop it
            continue
        hits.append(
            Hit(
                text=doc,
                url=(meta or {}).get("url", ""),
                title=(meta or {}).get("title", ""),
                similarity=round(similarity, 4),
                metadata=meta or {},
            )
        )
    return hits


# ----------------------------------------------------------------------------
# 8. GENERATION - answers strictly from retrieved context
# ----------------------------------------------------------------------------

def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {h.url})\n{h.text}" for i, h in enumerate(hits, start=1)
    )


def _llm_client(api_key: str | None = None):
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    from openai import OpenAI

    return OpenAI(api_key=key, base_url=LLM_BASE_URL) if LLM_BASE_URL else OpenAI(api_key=key)


def rewrite_query(
    question: str,
    history: list[dict] | None = None,
    api_key: str | None = None,
    cache: dict[str, str] | None = None,
) -> str:
    """Turn a follow-up into a standalone retrieval query when history exists."""
    if not history:
        return question
    if cache is not None and question in cache:
        return cache[question]

    try:
        client = _llm_client(api_key)
        transcript = "\n".join(
            f"{message.get('role', 'user')}: {message.get('content', '')}"
            for message in history[-6:]
        )
        response = client.chat.completions.create(
            model=REWRITE_MODEL,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Rewrite the user's latest message as one standalone search query. "
                        "Resolve references using the conversation, preserve important terms, "
                        "and return only the query."
                    ),
                },
                {"role": "user", "content": f"CONVERSATION:\n{transcript}\n\nLATEST: {question}"},
            ],
        )
        rewritten = (getattr(response.choices[0].message, "content", None) or "").strip()
        result = rewritten or question
    except Exception:
        result = question

    if cache is not None:
        cache[question] = result
    return result


def generate_answer(question: str, hits: list[Hit], api_key: str | None = None) -> str:
    if not hits:                       # nothing cleared the threshold — never call the LLM
        return NO_ANSWER

    try:
        client = _llm_client(api_key)
    except RuntimeError:
        return "OPENAI_API_KEY is not set. Add it to your .env file or the sidebar."
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{format_context(hits)}\n\n"
                    f"QUESTION: {question}\n\n"
                    f"Answer using only the CONTEXT above."
                ),
            },
        ],
    )
    msg = response.choices[0].message
    text = (getattr(msg, "content", None) or "").strip()
    if not text:
        # Some reasoning models (gpt-oss, qwen thinking modes) put the visible
        # answer in a separate field and leave content empty. Don't silently
        # turn a real answer into the no-answer fallback.
        for attr in ("reasoning_content", "reasoning"):
            alt = getattr(msg, attr, None)
            if isinstance(alt, str) and alt.strip():
                text = alt.strip()
                break
    return text or NO_ANSWER


def stream_answer(question: str, hits: list[Hit], api_key: str | None = None):
    """Yield answer text deltas for the Streamlit UI without streaming empty hits."""
    if not hits:
        yield NO_ANSWER
        return
    try:
        client = _llm_client(api_key)
    except RuntimeError:
        yield "OPENAI_API_KEY is not set. Add it to your .env file or the sidebar."
        return
    response = client.chat.completions.create(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        stream=True,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"CONTEXT:\n{format_context(hits)}\n\nQUESTION: {question}\n\nAnswer using only the CONTEXT above.",
            },
        ],
    )
    emitted = False
    for chunk in response:
        delta = getattr(chunk.choices[0].delta, "content", None)
        if delta:
            emitted = True
            yield delta
    if not emitted:
        yield NO_ANSWER


def list_models(api_key: str | None = None) -> list[str]:
    """Model IDs this key can actually use — provider model names change often."""
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    from openai import OpenAI

    client = OpenAI(api_key=key, base_url=LLM_BASE_URL) if LLM_BASE_URL else OpenAI(api_key=key)
    return sorted(m.id for m in client.models.list().data)


def answer(
    question: str,
    api_key: str | None = None,
    history: list[dict] | None = None,
    rewrite_cache: dict[str, str] | None = None,
) -> dict:
    """Full RAG turn: retrieve -> threshold -> generate."""
    search_query = (
        rewrite_query(question, history, api_key, rewrite_cache)
        if history
        else question
    )
    hits = retrieve(search_query)
    text = generate_answer(question, hits, api_key=api_key)
    return {
        "answer": text,
        "sources": [
            {"url": h.url, "title": h.title, "similarity": h.similarity, "snippet": h.text[:400]}
            for h in hits
        ],
        "confidence": max([h.similarity for h in hits], default=0.0),
        "grounded": bool(hits) and text != NO_ANSWER,
    }


# ----------------------------------------------------------------------------
# 9. STREAMLIT UI
# ----------------------------------------------------------------------------

def run_ui() -> None:
    import streamlit as st

    st.set_page_config(page_title="Website RAG Chatbot", page_icon="💬", layout="centered")

    @st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90MB)…")
    def _embedder():
        return get_embedder()

    @st.cache_resource(show_spinner=False)
    def _client():
        return get_client()

    globals()["_MODEL"] = _embedder()
    globals()["_CLIENT"] = _client()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rewrite_cache" not in st.session_state:
        st.session_state.rewrite_cache = {}

    # ---- sidebar: crawl + index controls -----------------------------------
    with st.sidebar:
        st.header("Knowledge base")
        url = st.text_input("Website URL", value=TARGET_URL)
        max_pages = st.slider("Max pages to crawl", 1, 50, MAX_PAGES)
        threshold = st.slider("Min confidence", 0.0, 1.0, MIN_SIMILARITY, 0.05)

        st.caption(f"Indexed chunks: **{collection_size()}**")

        col_a, col_b = st.columns(2)
        crawl_clicked = col_a.button("Crawl & index", type="primary", use_container_width=True)
        reset_clicked = col_b.button("Reset index", use_container_width=True)

        if reset_clicked:
            reset_index()
            st.session_state.messages = []
            st.rerun()

        if crawl_clicked:
            progress = st.progress(0.0, text="Starting crawl…")
            status = st.empty()

            def on_crawl(done, total, current):
                progress.progress(min(done / total, 1.0), text=f"Crawled {done}/{total} pages")
                status.caption(current[:90])

            try:
                pages = crawl(url, max_pages=max_pages, on_progress=on_crawl)
            except Exception as exc:
                st.error(f"Crawl failed: {exc}")
                pages = []

            if pages:
                records = build_records(pages)
                progress.progress(0.0, text="Embedding chunks…")

                def on_index(done, total):
                    progress.progress(min(done / total, 1.0), text=f"Embedded {done}/{total} chunks")

                index_records(records, on_progress=on_index)
                progress.empty()
                status.empty()
                st.success(f"Indexed {len(records)} chunks from {len(pages)} pages.")
                st.rerun()
            elif url:
                progress.empty()
                st.warning("No readable pages found at that URL.")

        st.divider()
        api_key = st.text_input(
            "LLM API key",
            value=os.getenv("OPENAI_API_KEY", ""),
            type="password",
            help="Only used for the answer generation step. Embeddings run locally.",
        )
        provider = urlparse(LLM_BASE_URL).netloc if LLM_BASE_URL else "openai"
        st.caption(f"Model: `{LLM_MODEL}` via `{provider}` · Embeddings: `{EMBED_MODEL}` (local)")

    # ---- main chat area ----------------------------------------------------
    st.title("💬 Website RAG Chatbot")
    st.caption("Answers come only from the crawled website content. Sources shown under each reply.")

    if collection_size() == 0:
        st.info("No content indexed yet — enter a website URL in the sidebar and click **Crawl & index**.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for i, src in enumerate(msg.get("sources", []), start=1):
                with st.expander(f"[{i}] {src['title'] or src['url']} — similarity {src['similarity']:.2f}"):
                    st.markdown(f"[{src['url']}]({src['url']})")
                    st.write(src["snippet"] + ("…" if len(src["snippet"]) >= 400 else ""))

    question = st.chat_input("Ask something about the website…")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching the site…"):
                history = st.session_state.messages[:-1]
                search_query = rewrite_query(
                    question,
                    history=history,
                    api_key=api_key or None,
                    cache=st.session_state.rewrite_cache,
                )
                hits = retrieve(search_query, min_similarity=threshold)
            text = st.write_stream(stream_answer(question, hits, api_key=api_key or None))
            if not isinstance(text, str):
                text = "".join(text)

            sources = [
                {
                    "url": h.url,
                    "title": h.title,
                    "similarity": h.similarity,
                    "snippet": h.text[:400],
                }
                for h in hits
            ]
            if sources and text != NO_ANSWER:
                for i, src in enumerate(sources, start=1):
                    with st.expander(f"[{i}] {src['title'] or src['url']} — similarity {src['similarity']:.2f}"):
                        st.markdown(f"[{src['url']}]({src['url']})")
                        st.write(src["snippet"] + ("…" if len(src["snippet"]) >= 400 else ""))
            else:
                sources = []
                st.caption("No passage cleared the confidence threshold.")

        st.session_state.messages.append(
            {"role": "assistant", "content": text, "sources": sources}
        )


# ----------------------------------------------------------------------------
# 10. OPTIONAL JSON API  — drop-in backend for an existing website
# ----------------------------------------------------------------------------

def run_api(host: str = "0.0.0.0", port: int = 8000) -> None:
    """POST /chat {"question": "..."} -> {"answer": ..., "sources": [...]}"""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    import uvicorn

    app = FastAPI(title="Website RAG Chatbot API")
    allowed_origins = [
        origin.strip()
        for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware, allow_origins=allowed_origins, allow_methods=["*"], allow_headers=["*"]
    )

    class Query(BaseModel):
        question: str

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": collection_size()}

    @app.post("/chat")
    def chat(q: Query):
        return answer(q.question)

    uvicorn.run(app, host=host, port=port)


# ----------------------------------------------------------------------------
# 11. CLI
# ----------------------------------------------------------------------------

def _in_streamlit() -> bool:
    """True when this file was launched via `streamlit run`."""
    try:
        import logging

        for name in (
            "streamlit.runtime.scriptrunner_utils.script_run_context",
            "streamlit.runtime.scriptrunner.script_run_context",
        ):
            logging.getLogger(name).setLevel(logging.ERROR)
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:  # older streamlit has no suppress_warning kwarg
            return get_script_run_ctx() is not None
    except Exception:
        return False


def cli() -> None:
    parser = argparse.ArgumentParser(description="Website RAG chatbot")
    sub = parser.add_subparsers(dest="command")

    p_ingest = sub.add_parser("ingest", help="crawl a site and build the index")
    p_ingest.add_argument("--url", default=TARGET_URL)
    p_ingest.add_argument("--max-pages", type=int, default=MAX_PAGES)
    p_ingest.add_argument("--fresh", action="store_true", help="wipe the index first")

    p_ask = sub.add_parser("ask", help="ask one question")
    p_ask.add_argument("question", nargs="+")

    sub.add_parser("stats", help="show index size")
    sub.add_parser("reset", help="delete the index")
    sub.add_parser("models", help="list model IDs your API key can use")

    p_api = sub.add_parser("api", help="serve the JSON API")
    p_api.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "ingest":
        if args.fresh:
            reset_index()
        print(f"Crawling {args.url} (max {args.max_pages} pages)…")
        pages = crawl(
            args.url,
            max_pages=args.max_pages,
            on_progress=lambda d, t, u: print(f"  [{d}/{t}] {u[:100]}"),
        )
        print(f"Fetched {len(pages)} pages. Chunking…")
        records = build_records(pages)
        print(f"{len(records)} chunks. Embedding + indexing…")
        index_records(records, on_progress=lambda d, t: print(f"  indexed {d}/{t}", end="\r"))
        print(f"\nDone. Collection now holds {collection_size()} chunks.")

    elif args.command == "ask":
        result = answer(" ".join(args.question))
        print("\n" + result["answer"] + "\n")
        for i, src in enumerate(result["sources"], start=1):
            print(f"[{i}] {src['similarity']:.3f}  {src['url']}")

    elif args.command == "stats":
        print(f"Collection '{COLLECTION_NAME}' at {CHROMA_DIR}: {collection_size()} chunks")

    elif args.command == "reset":
        reset_index()
        print("Index cleared.")

    elif args.command == "models":
        where = LLM_BASE_URL or "https://api.openai.com/v1"
        print(f"Models available at {where}:\n")
        try:
            ids = list_models()
        except Exception as exc:
            print(f"  could not list models: {exc}")
            sys.exit(1)
        for mid in ids:
            print(f"  {mid}")
        print(f"\nCurrently configured LLM_MODEL = {LLM_MODEL}")
        if LLM_MODEL not in ids:
            print(f"  WARNING: '{LLM_MODEL}' is not in that list — set LLM_MODEL in .env to one above.")

    elif args.command == "api":
        run_api(port=args.port)

    else:
        parser.print_help()
        print("\nTip: run the chat UI with  streamlit run rag_chatbot.py")
        sys.exit(0)


if __name__ == "__main__":
    # A subcommand means CLI; otherwise ask streamlit whether it launched us.
    if len(sys.argv) > 1 or not _in_streamlit():
        cli()
    else:
        run_ui()
