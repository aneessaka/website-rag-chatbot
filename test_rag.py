from __future__ import annotations

import hashlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import rag_chatbot as rag


FIXTURES = Path(__file__).parent / "tests" / "fixtures"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass


@pytest.fixture
def fixture_server():
    handler = partial(QuietHandler, directory=str(FIXTURES))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/index.html"
    finally:
        server.shutdown()
        thread.join()


def hashed_embed(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 384
        for token in text.lower().split():
            index = int(hashlib.sha256(token.encode()).hexdigest(), 16) % 384
            vector[index] += 1.0
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        vectors.append([value / norm for value in vector])
    return vectors


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    rag._CLIENT = None
    monkeypatch.setattr(rag, "CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(rag, "COLLECTION_NAME", "test_docs")
    monkeypatch.setattr(rag, "embed", hashed_embed)
    yield
    rag._CLIENT = None


def test_crawler_strips_boilerplate_and_honors_page_cap(fixture_server):
    pages = rag.crawl(fixture_server, max_pages=1, delay=0, respect_robots=False)
    assert len(pages) == 1
    assert "Acme provides secure document storage" in pages[0].text
    assert "Secret boilerplate" not in pages[0].text
    assert "Footer boilerplate" not in pages[0].text
    assert "do not index" not in pages[0].text


def test_chunking_has_overlap_and_size_limit():
    paragraphs = [f"Paragraph {index} " + "word " * 90 for index in range(8)]
    chunks = rag.chunk_text("\n\n".join(paragraphs))
    assert len(chunks) > 1
    assert all(rag.count_tokens(chunk) <= 500 for chunk in chunks)
    previous_tail = rag.tail_by_tokens(chunks[0], 50)
    assert rag.head_by_tokens(chunks[1], 50) == previous_tail


def test_chroma_cosine_upsert_and_retrieval_floor(isolated_store):
    records = rag.build_records([
        rag.Page("https://example.test/pricing", "Pricing", "Enterprise support includes audit logs and priority support." * 8),
        rag.Page("https://example.test/storage", "Storage", "Secure document storage for teams." * 8),
    ])
    rag.index_records(records)
    collection = rag.get_collection()
    assert collection.metadata["hnsw:space"] == "cosine"
    count = collection.count()
    rag.index_records(records)
    assert collection.count() == count
    hits = rag.retrieve("enterprise audit logs", top_k=4, min_similarity=0.3)
    assert len(hits) <= 4
    assert hits and hits[0].similarity >= 0.3
    assert rag.retrieve("quantum submarines", min_similarity=0.3) == []


def test_empty_hits_return_without_constructing_api_client(monkeypatch):
    monkeypatch.setattr(rag, "_llm_client", lambda *_args: pytest.fail("client must not be created"))
    assert rag.generate_answer("anything", []) == rag.NO_ANSWER


def test_streaming_empty_hits_returns_immediately_without_openai(monkeypatch):
    import openai

    def fail_if_constructed(*_args, **_kwargs):
        raise AssertionError("OpenAI client must not be constructed")

    monkeypatch.setattr(openai, "OpenAI", fail_if_constructed)
    assert list(rag.stream_answer("anything", [])) == [rag.NO_ANSWER]


def test_first_turn_skips_rewrite_and_makes_one_generation_call(monkeypatch):
    calls = []

    class Message:
        content = "grounded answer"

    class Completion:
        choices = [type("Choice", (), {"message": Message()})()]

    class Client:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    calls.append(kwargs)
                    return Completion()

    monkeypatch.setattr(rag, "_llm_client", lambda *_args: Client())
    monkeypatch.setattr(rag, "retrieve", lambda *_args, **_kwargs: [
        rag.Hit("pricing details", "https://example.test/pricing", "Pricing", 0.8)
    ])
    monkeypatch.setattr(rag, "rewrite_query", lambda *_args, **_kwargs: pytest.fail("rewrite must be skipped"))

    result = rag.answer("What is pricing?", api_key="test-key", history=[])
    assert result["answer"] == "grounded answer"
    assert len(calls) == 1
    assert calls[0]["model"] == rag.LLM_MODEL


def test_follow_up_rewrite_is_cached_and_original_question_is_preserved(monkeypatch):
    calls = []

    class Message:
        content = "enterprise pricing"

    class Completion:
        choices = [type("Choice", (), {"message": Message()})()]

    class Client:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    calls.append(kwargs)
                    return Completion()

    monkeypatch.setattr(rag, "_llm_client", lambda *_args: Client())
    cache = {}
    history = [{"role": "user", "content": "What is pricing?"}]
    assert rag.rewrite_query("what about enterprise?", history, cache=cache) == "enterprise pricing"
    assert rag.rewrite_query("what about enterprise?", history, cache=cache) == "enterprise pricing"
    assert len(calls) == 1
    assert calls[0]["model"] == rag.REWRITE_MODEL


def test_requirement_coverage_table():
    rows = [
        ("boilerplate absent", "test_crawler_strips_boilerplate_and_honors_page_cap"),
        ("chunk overlap", "test_chunking_has_overlap_and_size_limit"),
        ("chunks <= 500 tokens", "test_chunking_has_overlap_and_size_limit"),
        ("cosine collection", "test_chroma_cosine_upsert_and_retrieval_floor"),
        ("re-index count stable", "test_chroma_cosine_upsert_and_retrieval_floor"),
        ("at most 4 retrieval hits", "test_chroma_cosine_upsert_and_retrieval_floor"),
        ("off-topic filtered", "test_chroma_cosine_upsert_and_retrieval_floor"),
        ("empty generation short-circuit", "test_empty_hits_return_without_constructing_api_client"),
    ]
    print("\nRequirement coverage")
    print("Requirement                      Test function")
    print("-------------------------------  ------------------------------------------------------------")
    for requirement, test_name in rows:
        print(f"{requirement:<31}  {test_name}")
    assert len(rows) == 8
