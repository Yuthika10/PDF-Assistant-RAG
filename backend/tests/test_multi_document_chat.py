from app.rag import retriever
from app.models import Document


# ── Retrieval layer: document_ids reaches BOTH the vector and BM25 retrievers ──

def test_retrieve_forwards_document_ids_to_both_retrievers(monkeypatch):
    seen = {"vector": None, "bm25": None}

    monkeypatch.setattr(retriever, "transform_query", lambda _query: ["q"])
    monkeypatch.setattr(retriever, "embed_query", lambda query: f"embedding:{query}")
    monkeypatch.setattr(retriever, "get_reranker", lambda: None)

    def fake_query_chunks(query_embedding, user_id, document_id=None, document_ids=None, top_k=10):
        seen["vector"] = document_ids
        return [
            {"id": "v1", "text": "Vector chunk", "filename": "a.pdf", "page": 1, "score": 0.5},
        ]

    def fake_query_bm25(query, user_id, document_id=None, document_ids=None, top_k=10):
        seen["bm25"] = document_ids
        return [
            {"id": "b1", "text": "BM25 chunk", "filename": "b.pdf", "page": 1, "score": 0.5},
        ]

    monkeypatch.setattr(retriever, "query_chunks", fake_query_chunks)
    monkeypatch.setattr("app.rag.bm25.query_bm25", fake_query_bm25)

    retriever.retrieve("question", user_id="user-1", document_ids=["doc-a", "doc-b"])

    assert seen["vector"] == ["doc-a", "doc-b"]
    assert seen["bm25"] == ["doc-a", "doc-b"]


def test_retrieve_single_document_leaves_document_ids_none(monkeypatch):
    seen = {"vector_id": "unset", "vector_ids": "unset"}

    monkeypatch.setattr(retriever, "transform_query", lambda _query: ["q"])
    monkeypatch.setattr(retriever, "embed_query", lambda query: f"embedding:{query}")
    monkeypatch.setattr(retriever, "get_reranker", lambda: None)

    def fake_query_chunks(query_embedding, user_id, document_id=None, document_ids=None, top_k=10):
        seen["vector_id"] = document_id
        seen["vector_ids"] = document_ids
        return []

    def fake_query_bm25(query, user_id, document_id=None, document_ids=None, top_k=10):
        return []

    monkeypatch.setattr(retriever, "query_chunks", fake_query_chunks)
    monkeypatch.setattr("app.rag.bm25.query_bm25", fake_query_bm25)

    retriever.retrieve("question", user_id="user-1", document_id="doc-a")

    assert seen["vector_id"] == "doc-a"
    assert seen["vector_ids"] is None


# ── BM25 layer: document_ids queries exactly the requested per-document indexes ──

def test_query_bm25_document_ids_queries_only_requested_indexes(monkeypatch):
    from app.rag import bm25

    queried_paths = []

    monkeypatch.setattr(bm25, "BM25Okapi", object)  # truthy so we don't early-return
    monkeypatch.setattr(bm25, "tokenize", lambda text: text.split())
    monkeypatch.setattr(bm25, "get_bm25_path", lambda user_id, doc_id: f"/idx/{user_id}/{doc_id}.pkl")

    def fake_single(path, tokenized_query, top_k):
        queried_paths.append(path)
        return [{"id": path, "text": "x", "score": 1.0}]

    monkeypatch.setattr(bm25, "_query_single_index", fake_single)

    results = bm25.query_bm25("hello", user_id="user-1", document_ids=["doc-a", "doc-b"], top_k=5)

    assert queried_paths == ["/idx/user-1/doc-a.pkl", "/idx/user-1/doc-b.pkl"]
    assert len(results) == 2


# ── Prompt layer: comparison guidance appears only when more than one doc ──

def test_comparison_guidance_present_for_multiple_documents(monkeypatch):
    from app.rag import agent
    from app.rag.prompts import MULTI_DOC_COMPARISON_GUIDANCE

    captured = {}

    class FakeLLM:
        def __init__(self, *a, **k):
            pass

    def capture_prompt(llm, tools, prompt):
        captured["template"] = prompt.template
        return "agent"

    monkeypatch.setattr(agent, "HuggingFaceEndpoint", FakeLLM)
    monkeypatch.setattr(agent, "create_react_agent", capture_prompt)
    monkeypatch.setattr(agent, "AgentExecutor", lambda **kwargs: kwargs)
    monkeypatch.setattr(agent.settings, "HF_TOKEN", "test-token", raising=False)

    agent.get_agent_executor(user_id="user-1", document_ids=["doc-a", "doc-b"])
    assert MULTI_DOC_COMPARISON_GUIDANCE.strip() in captured["template"]

    captured.clear()
    agent.get_agent_executor(user_id="user-1", document_id="doc-a")
    assert MULTI_DOC_COMPARISON_GUIDANCE.strip() not in captured["template"]


# ── Route layer: ownership + readiness guard for document_ids ──

def test_chat_ask_multi_doc_success(client, auth_headers, ready_document, db_session, user, monkeypatch):
    second = Document(
        user_id=user.id,
        filename="second.txt",
        original_name="second.txt",
        file_size=128,
        page_count=1,
        chunk_count=2,
        status="ready",
    )
    db_session.add(second)
    db_session.commit()
    db_session.refresh(second)

    monkeypatch.setattr(
        "app.routes.chat.generate_answer",
        lambda question, user_id, document_id=None, document_ids=None, **kwargs: {
            "answer": "Across both docs",
            "sources": [
                {"text": "s", "filename": "ready.txt", "page": 1, "score": 0.9, "confidence": 90.0}
            ],
        },
    )

    response = client.post(
        "/api/v1/chat/ask",
        headers=auth_headers,
        json={"question": "Compare them", "document_ids": [ready_document.id, second.id]},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Across both docs"


def test_chat_ask_multi_doc_rejects_missing_document(client, auth_headers, ready_document):
    response = client.post(
        "/api/v1/chat/ask",
        headers=auth_headers,
        json={"question": "Compare", "document_ids": [ready_document.id, "missing-doc-id"]},
    )

    assert response.status_code == 404


def test_chat_ask_multi_doc_rejects_not_ready_document(client, auth_headers, ready_document, pending_document):
    response = client.post(
        "/api/v1/chat/ask",
        headers=auth_headers,
        json={"question": "Compare", "document_ids": [ready_document.id, pending_document.id]},
    )

    assert response.status_code == 400


def test_chat_ask_multi_doc_rejects_other_users_document(client, auth_headers, ready_document, db_session, other_user):
    other_doc = Document(
        user_id=other_user.id,
        filename="other.txt",
        original_name="other.txt",
        file_size=64,
        status="ready",
    )
    db_session.add(other_doc)
    db_session.commit()
    db_session.refresh(other_doc)

    response = client.post(
        "/api/v1/chat/ask",
        headers=auth_headers,
        json={"question": "Compare", "document_ids": [ready_document.id, other_doc.id]},
    )

    # Not owned by the requesting user -> treated as missing
    assert response.status_code == 404