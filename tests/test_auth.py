"""Tests for API key authentication and request ID middleware."""


class TestApiKeyAuth:
    def test_no_auth_required_when_key_not_configured(self, client):
        """When api_key is empty, all requests pass without auth."""
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200

    def test_valid_api_key_passes(self, auth_client):
        resp = auth_client.get(
            "/api/v1/health",
            headers={"X-API-Key": "test-secret-key-123"},
        )
        assert resp.status_code == 200

    def test_invalid_api_key_returns_401(self, auth_client):
        resp = auth_client.get(
            "/api/v1/graph/stats",
            headers={"X-API-Key": "wrong-key"},
        )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "UNAUTHORIZED"

    def test_missing_api_key_returns_401(self, auth_client):
        resp = auth_client.get("/api/v1/graph/stats")
        assert resp.status_code == 401

    def test_auth_on_document_upload(self, auth_client):
        resp = auth_client.post(
            "/api/v1/documents",
            files={"file": ("test.pdf", b"fake", "application/pdf")},
        )
        assert resp.status_code == 401

        resp = auth_client.post(
            "/api/v1/documents",
            files={"file": ("test.pdf", b"fake", "application/pdf")},
            headers={"X-API-Key": "test-secret-key-123"},
        )
        assert resp.status_code == 201

    def test_auth_on_query(self, auth_client):
        resp = auth_client.post("/api/v1/query", json={"query": "test"})
        assert resp.status_code == 401

        resp = auth_client.post(
            "/api/v1/query",
            json={"query": "test"},
            headers={"X-API-Key": "test-secret-key-123"},
        )
        assert resp.status_code == 200

    def test_auth_on_graph(self, auth_client):
        resp = auth_client.get("/api/v1/graph/stats")
        assert resp.status_code == 401

    def test_auth_on_delete(self, auth_client):
        resp = auth_client.delete("/api/v1/documents/doc-x")
        assert resp.status_code == 401


class TestRequestId:
    def test_response_has_request_id_header(self, client):
        resp = client.get("/api/v1/health")
        assert "X-Request-Id" in resp.headers
        assert len(resp.headers["X-Request-Id"]) > 0

    def test_custom_request_id_preserved(self, client):
        custom_id = "my-trace-id-12345"
        resp = client.get("/api/v1/health", headers={"X-Request-Id": custom_id})
        assert resp.headers["X-Request-Id"] == custom_id

    def test_request_id_generated_when_missing(self, client):
        resp1 = client.get("/api/v1/health")
        resp2 = client.get("/api/v1/health")
        # Each request gets a unique ID
        assert resp1.headers["X-Request-Id"] != resp2.headers["X-Request-Id"]
