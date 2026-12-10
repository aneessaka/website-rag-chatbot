# Website-Aware RAG Chatbot

A working demo that crawls a website, indexes it, and answers questions **only** from that
site's own content — with the source passages shown under every answer.

Everything except the final answer generation runs locally and free: the crawler, the
chunker, the embedding model, and the vector store. The default Groq model is
`openai/gpt-oss-120b`, and
it is never called when nothing clears the confidence threshold.

```
URL ──► crawl (requests + BeautifulSoup, max 50 pages, main content only)
     ──► chunk (~500 tokens, 50 token overlap, paragraph boundaries)
     ──► embed (sentence-transformers all-MiniLM-L6-v2, local)
     ──► store (ChromaDB, persistent, cosine space)
     ──► retrieve (top-4, similarity ≥ 0.30)
    ──► answer (Groq-compatible LLM, context-only system prompt)
     ──► Streamlit chat + source snippets
```

---

## Quickstart

```bash
# 1. install
pip install -r requirements.txt

# 2. configure
cp .env.example .env          # add your OPENAI_API_KEY, set TARGET_URL

# 3. run the chat UI
streamlit run rag_chatbot.py
```

Open http://localhost:8501, put the website URL in the sidebar, click **Crawl & index**,
wait for the progress bar, then ask questions.

First run downloads the embedding model (~90 MB) once. No GPU needed.

### CLI (same engine, no browser)

```bash
python rag_chatbot.py ingest --url https://yoursite.com --max-pages 50 --fresh
python rag_chatbot.py ask "what are your support hours?"
python rag_chatbot.py stats
python rag_chatbot.py reset
```

### Optional JSON API — for dropping into an existing site

```bash
pip install fastapi uvicorn
python rag_chatbot.py api --port 8000
```

```bash
curl -X POST localhost:8000/chat -H 'Content-Type: application/json' \
     -d '{"question":"what are your support hours?"}'
```

```json
{
  "answer": "Standard support runs business hours Mon–Fri with a 4 hour first response [1].",
  "sources": [{"url": "...", "title": "...", "similarity": 0.61, "snippet": "..."}],
  "confidence": 0.61,
  "grounded": true
}
```

Any front-end — a React widget, a WordPress plugin, a Node/Express backend — talks to that
one endpoint. CORS defaults to localhost in API mode; set `ALLOWED_ORIGINS` to a
comma-separated list for a deployed frontend.

---

## How each requirement is implemented

| # | Requirement | Where | Notes |
|---|---|---|---|
| 1 | Scraper, requests + BeautifulSoup, 1 site, max 50 pages | `crawl()` | Sitemap-first crawl using `/sitemap.xml`, `/sitemap_index.xml`, robots.txt sitemap entries, nested indexes, and gzip; falls back to same-domain BFS. Boilerplate is stripped and repeated chrome is removed. |
| 2 | Chunking, paragraphs, ~500 tokens, 50 overlap | `chunk_text()` | Splits on blank lines, packs paragraphs up to 500 tokens, carries the last 50 tokens into the next chunk. Oversized paragraphs are split on sentence boundaries, monster sentences hard-cut by token count. Counts with `tiktoken` (`cl100k_base`), falls back to a word heuristic if tiktoken can't load. |
| 3 | Embeddings, all-MiniLM-L6-v2, local, free | `embed()` | `normalize_embeddings=True`, so cosine scores are clean and comparable. 384 dims, batched. |
| 4 | Vector store, ChromaDB, persistent | `get_collection()` | `PersistentClient(path=./chroma_store)`, collection created with `hnsw:space = cosine`. `upsert` with deterministic ids (`sha1(url#index)`), so re-crawling updates instead of duplicating. |
| 5 | Retrieval, top-4, cosine, threshold 0.3 | `retrieve()` | Chroma returns cosine *distance*; similarity = `1 - distance`. Anything under `MIN_SIMILARITY` is dropped before the LLM ever sees it. |
| 6 | Context-only generation and low-confidence fallback | `generate_answer()` | System prompt forbids outside knowledge. **If zero chunks clear the threshold the API is not called at all**. Follow-up questions are rewritten once per session for retrieval. |
| 7 | Streamlit chat UI with source snippets | `run_ui()` | `st.chat_message` / `st.chat_input` history, streamed answers, sidebar crawl + index controls with progress, live chunk count, adjustable confidence slider, reset button, and expandable sources. |
| 8 | Single file, requirements.txt, README | this repo | One `rag_chatbot.py` holds all eight stages plus CLI and optional API. |

---

## Configuration

All of these are read from `.env` (or the environment) — see `.env.example`.

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | — | Required for answer generation only |
| `TARGET_URL` | `https://example.com` | Crawl seed |
| `MAX_PAGES` | `50` | Crawler cap |
| `CRAWL_DELAY` | `0.4` | Seconds between requests |
| `RESPECT_ROBOTS` | `1` | Set `0` to ignore robots.txt |
| `MIN_SIMILARITY` | `0.3` | Confidence floor for retrieval |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Any chat-completions model |
| `REWRITE_MODEL` | `openai/gpt-oss-20b` | Smaller model used only for follow-up query rewriting |
| `OPENAI_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI-compatible provider URL |
| `CHROMA_DIR` | `./chroma_store` | Where the index lives on disk |
| `COLLECTION_NAME` | `website_docs` | Chroma collection name |

Tuning notes from testing: 0.3 is a sensible floor for MiniLM on website copy — relevant
passages usually land 0.40–0.70, off-topic questions sit under 0.20. Raise it to 0.4 if the
bot is being too chatty about loosely-related pages; lower it to 0.25 for sites with short,
sparse copy.

---

## Cost

| Item | Cost |
|---|---|
| Crawling, chunking, embedding, storage | €0 — all local |
| Each answered question | Depends on the configured provider and model |
| Each question that fails the threshold | $0 — no API call |

Re-crawling a 50 page site is free and takes about a minute.

---

## Files

```
rag_chatbot.py      all 8 stages + CLI + optional JSON API
requirements.txt    pinned dependencies
.env.example        copy to .env
README.md           this file
chroma_store/       created on first index (safe to delete = reset)
```

---

## Verified

Tested end to end against a five-page mock site served locally:

- crawler followed internal links, stopped at the page cap, stripped nav/footer/cookie
  banner/newsletter promo and inline scripts from every page
- chunker produced overlapping chunks — chunk *n+1* verifiably begins with the last ~50
  tokens of chunk *n*, and no chunk exceeded the 500 token target
- ChromaDB collection created with `{'hnsw:space': 'cosine'}`, re-indexing upserted rather
  than duplicated, and the index survived a client restart
- retrieval returned at most 4 hits; an off-topic question scored 0.14–0.18 and was
  filtered out by the 0.3 floor
- with zero hits above threshold, the bot returned `I don't have that information.` without
  calling the OpenAI API
- Streamlit app loaded with no exceptions and handled both a normal and an off-topic turn

---

## Troubleshooting

**Crawl returns 0 pages.** The site is probably JavaScript-rendered — `requests` only sees
the initial HTML. Swap `crawl()`'s fetch for Playwright, or point it at the site's sitemap
or server-rendered pages.

**Answers say "I don't have that information" too often.** Lower the confidence slider,
or check the indexed chunk count in the sidebar — if it's small, the crawler may have been
blocked by robots.txt or missed the main content container.

**`sqlite3` version error from ChromaDB.** On older Linux: `pip install pysqlite3-binary`
and add the standard three-line swap at the top of the file, or run in Docker.

**Model download is slow.** It's a one-time ~90 MB fetch from Hugging Face; it is cached in
`~/.cache/huggingface` afterwards.

---

## What production would add

This is a demo built to a spec, deliberately kept to one file. For a live deployment the
next steps are: sitemap-driven incremental re-crawl on a schedule, a hybrid BM25 + vector
retriever with a reranker for better precision on short queries, conversation-aware query
rewriting for follow-up questions, an embeddable JS widget, and answer/feedback logging so
the threshold can be tuned against real traffic.
