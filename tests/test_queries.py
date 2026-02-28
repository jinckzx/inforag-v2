"""Tests for query endpoints."""

import json


class TestStandardQuery:
    def test_query_returns_200(self, client):
        resp = client.post("/api/v1/query", json={"query": "What is Acme Corp?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "response" in data
        assert data["response"] == "This is a mocked RAG response."
        assert data["mode"] == "mix"

    def test_query_with_mode(self, client):
        resp = client.post("/api/v1/query", json={"query": "test", "mode": "local"})
        assert resp.status_code == 200
        assert resp.json()["mode"] == "local"

    def test_query_all_modes_valid(self, client):
        for mode in ["local", "global", "hybrid", "naive", "mix", "bypass"]:
            resp = client.post("/api/v1/query", json={"query": "test", "mode": mode})
            assert resp.status_code == 200, f"Mode {mode} failed"
            assert resp.json()["mode"] == mode

    def test_query_invalid_mode_returns_422(self, client):
        resp = client.post("/api/v1/query", json={"query": "test", "mode": "invalid"})
        assert resp.status_code == 422

    def test_query_empty_string_returns_422(self, client):
        resp = client.post("/api/v1/query", json={"query": ""})
        assert resp.status_code == 422

    def test_query_missing_body_returns_422(self, client):
        resp = client.post("/api/v1/query")
        assert resp.status_code == 422

    def test_query_with_top_k(self, client, mock_rag_service):
        client.post("/api/v1/query", json={"query": "test", "top_k": 10})
        mock_rag_service.rag.aquery.assert_called_once()
        _, kwargs = mock_rag_service.rag.aquery.call_args
        assert kwargs.get("top_k") == 10

    def test_query_with_conversation_history(self, client, mock_rag_service):
        client.post(
            "/api/v1/query",
            json={
                "query": "And what about revenue?",
                "conversation_history": [
                    {"role": "user", "content": "Tell me about Acme"},
                    {"role": "assistant", "content": "Acme is a tech company."},
                ],
            },
        )
        mock_rag_service.rag.aquery.assert_called_once()
        _, kwargs = mock_rag_service.rag.aquery.call_args
        assert "history_messages" in kwargs
        assert len(kwargs["history_messages"]) == 2

    def test_query_with_system_prompt(self, client, mock_rag_service):
        client.post(
            "/api/v1/query",
            json={"query": "test", "system_prompt": "You are a legal assistant."},
        )
        _, kwargs = mock_rag_service.rag.aquery.call_args
        assert kwargs.get("system_prompt") == "You are a legal assistant."

    def test_query_top_k_bounds(self, client):
        resp = client.post("/api/v1/query", json={"query": "test", "top_k": 0})
        assert resp.status_code == 422

        resp = client.post("/api/v1/query", json={"query": "test", "top_k": 501})
        assert resp.status_code == 422


class TestStreamQuery:
    def test_stream_returns_ndjson(self, client):
        resp = client.post("/api/v1/query/stream", json={"query": "What is Acme?"})
        assert resp.status_code == 200
        assert "application/x-ndjson" in resp.headers["content-type"]


class TestContextQuery:
    def test_context_query_returns_200(self, client):
        resp = client.post("/api/v1/query/context", json={"query": "What is Acme?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "context" in data
        assert data["mode"] == "mix"

    def test_context_query_with_mode(self, client):
        resp = client.post(
            "/api/v1/query/context",
            json={"query": "test", "mode": "global"},
        )
        assert resp.json()["mode"] == "global"


class TestMultimodalQuery:
    def test_multimodal_query_returns_200(self, client):
        resp = client.post(
            "/api/v1/query/multimodal",
            json={
                "query": "Describe this chart",
                "multimodal_content": [
                    {"type": "image", "img_path": "/path/to/chart.png"},
                ],
            },
        )
        assert resp.status_code == 200
        assert resp.json()["response"] == "Multimodal response."

    def test_multimodal_with_table(self, client):
        resp = client.post(
            "/api/v1/query/multimodal",
            json={
                "query": "Summarize the table",
                "multimodal_content": [
                    {"type": "table", "table_data": "| A | B |\n|---|---|\n| 1 | 2 |"},
                ],
            },
        )
        assert resp.status_code == 200

    def test_multimodal_with_equation(self, client):
        resp = client.post(
            "/api/v1/query/multimodal",
            json={
                "query": "Explain this equation",
                "multimodal_content": [
                    {"type": "equation", "latex": "E = mc^2"},
                ],
            },
        )
        assert resp.status_code == 200

    def test_multimodal_invalid_type_returns_422(self, client):
        resp = client.post(
            "/api/v1/query/multimodal",
            json={
                "query": "test",
                "multimodal_content": [{"type": "video", "text": "not supported"}],
            },
        )
        assert resp.status_code == 422

    def test_multimodal_empty_content_ok(self, client):
        resp = client.post(
            "/api/v1/query/multimodal",
            json={"query": "Just a text question", "multimodal_content": []},
        )
        assert resp.status_code == 200


class TestVLMQuery:
    def test_vlm_query_returns_200(self, client):
        resp = client.post("/api/v1/query/vlm", json={"query": "Describe the chart on page 5"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["response"] == "VLM enhanced response."
        assert data["vlm_enhanced"] is True

    def test_vlm_query_with_system_prompt(self, client, mock_rag_service):
        client.post(
            "/api/v1/query/vlm",
            json={"query": "test", "system_prompt": "Be concise."},
        )
        _, kwargs = mock_rag_service.rag.aquery_vlm_enhanced.call_args
        assert kwargs.get("system_prompt") == "Be concise."


class TestMetadataFilterRejectionOnGlobalEndpoints:
    """Metadata filters are only supported on KB-scoped endpoints."""

    def test_global_query_with_filters_returns_400(self, client):
        resp = client.post(
            "/api/v1/query",
            json={
                "query": "test",
                "metadata_filters": [{"field_id": "mf-123", "operator": "eq", "value": "x"}],
            },
        )
        assert resp.status_code == 400

    def test_global_stream_with_filters_returns_400(self, client):
        resp = client.post(
            "/api/v1/query/stream",
            json={
                "query": "test",
                "metadata_filters": [{"field_id": "mf-123", "operator": "eq", "value": "x"}],
            },
        )
        assert resp.status_code == 400

    def test_global_context_with_filters_returns_400(self, client):
        resp = client.post(
            "/api/v1/query/context",
            json={
                "query": "test",
                "metadata_filters": [{"field_id": "mf-123", "operator": "eq", "value": "x"}],
            },
        )
        assert resp.status_code == 400

    def test_global_multimodal_with_filters_returns_400(self, client):
        resp = client.post(
            "/api/v1/query/multimodal",
            json={
                "query": "test",
                "multimodal_content": [],
                "metadata_filters": [{"field_id": "mf-123", "operator": "eq", "value": "x"}],
            },
        )
        assert resp.status_code == 400

    def test_global_query_without_filters_still_works(self, client):
        resp = client.post("/api/v1/query", json={"query": "test"})
        assert resp.status_code == 200
