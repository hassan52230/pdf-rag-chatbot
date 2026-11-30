"""End-to-end test of load -> chunk -> embed -> ChromaDB -> answer, fully offline."""

import pytest

from rag.chatbot import NOT_FOUND, RAGChatbot
from rag.ingest import ingest_path
from rag.loader import load_pdf
from rag.vector_store import VectorStore
from tests.helpers import FakeOpenAI, fake_embed, make_pdf


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    make_pdf(
        folder / "handbook.pdf",
        [
            "Vacation policy: new employees receive 25 vacation days per year.",
            "Expense policy: submit travel receipts within 30 days for reimbursement.",
        ],
    )
    make_pdf(folder / "it.pdf", ["IT security: passwords must be rotated every 90 days."])
    return folder


@pytest.fixture
def store(tmp_path):
    return VectorStore(str(tmp_path / "chroma"), "test_docs", fake_embed)


def test_load_pdf_reads_pages(docs):
    pages = load_pdf(docs / "handbook.pdf")
    assert [p.page for p in pages] == [1, 2]
    assert "25 vacation days" in pages[0].text
    assert pages[0].source == "handbook.pdf"


def test_ingest_and_skip_unchanged(docs, store):
    first = ingest_path(docs, store, chunk_size=500, overlap=50)
    assert sorted(first.indexed) == ["handbook.pdf", "it.pdf"]
    assert store.count() == 3
    assert store.list_sources() == ["handbook.pdf", "it.pdf"]

    second = ingest_path(docs, store, chunk_size=500, overlap=50)
    assert second.indexed == [] and sorted(second.skipped) == ["handbook.pdf", "it.pdf"]
    assert store.count() == 3


def test_changed_file_replaces_old_chunks(docs, store):
    ingest_path(docs, store)
    make_pdf(docs / "it.pdf", ["New IT policy page one.", "New IT policy page two."])
    report = ingest_path(docs, store)
    assert report.indexed == ["it.pdf"]
    assert store.count() == 4  # 2 handbook + 2 new it pages, old it chunk removed


def test_search_finds_relevant_page(docs, store):
    ingest_path(docs, store)
    top = store.search("how many vacation days do employees get", top_k=1)[0]
    assert (top.source, top.page) == ("handbook.pdf", 1)


def test_chatbot_grounds_answer_in_context(docs, store):
    ingest_path(docs, store)
    client = FakeOpenAI()
    bot = RAGChatbot(store, client, top_k=2, rewrite_followups=False)

    answer = bot.ask("How many vacation days do new employees get?")

    prompt = client.requests[-1]["messages"][-1]["content"]
    assert "[1] (source: handbook.pdf, page 1)" in prompt
    assert "25 vacation days" in prompt
    assert answer.sources[0].source == "handbook.pdf"
    assert len(bot.history) == 2


def test_followups_are_rewritten(docs, store):
    ingest_path(docs, store)
    client = FakeOpenAI()
    bot = RAGChatbot(store, client, rewrite_followups=True)
    bot.ask("What is the vacation policy?")
    client.reply = "What is the expense policy?"
    answer = bot.ask("And for expenses?")
    assert answer.search_query == "What is the expense policy?"


def test_irrelevant_question_skips_the_llm(docs, store):
    ingest_path(docs, store)
    client = FakeOpenAI()
    bot = RAGChatbot(store, client, rewrite_followups=False, min_score=0.5)

    answer = bot.ask("quantum chromodynamics of neutron stars")

    assert answer.text == NOT_FOUND and answer.sources == []
    assert client.requests == []  # no API call made
    assert bot.history[-1] == {"role": "assistant", "content": NOT_FOUND}


def test_min_score_keeps_only_strong_excerpts(docs, store):
    ingest_path(docs, store)
    question = "How many vacation days do new employees get?"
    scores = [r.score for r in store.search(question, 5)]
    threshold = (scores[0] + scores[-1]) / 2
    bot = RAGChatbot(store, FakeOpenAI(), rewrite_followups=False, min_score=threshold)

    answer = bot.ask(question)

    assert answer.sources and all(r.score >= threshold for r in answer.sources)
    assert len(answer.sources) < len(scores)


def test_empty_index_message(store):
    bot = RAGChatbot(store, FakeOpenAI())
    assert "No documents" in bot.ask("anything").text
