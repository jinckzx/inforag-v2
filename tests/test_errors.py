"""Tests for error handling and error envelope format."""


class TestErrorEnvelope:
    def test_404_has_error_envelope(self, client):
        resp = client.get("/api/v1/documents/doc-nonexistent")
        assert resp.status_code == 404
        data = resp.json()
        assert "error" in data
        assert "code" in data["error"]
        assert "message" in data["error"]

    def test_error_contains_request_id(self, client):
        resp = client.get(
            "/api/v1/documents/doc-nonexistent",
            headers={"X-Request-Id": "trace-err-123"},
        )
        assert resp.status_code == 404
        data = resp.json()
        assert data["error"]["request_id"] == "trace-err-123"

    def test_422_for_invalid_json(self, client):
        resp = client.post(
            "/api/v1/query",
            content="not json",
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422

    def test_unsupported_file_type_error(self, client):
        resp = client.post(
            "/api/v1/documents",
            files={"file": ("bad.zip", b"PK data", "application/zip")},
        )
        assert resp.status_code == 400
        data = resp.json()
        assert data["error"]["code"] == "UNSUPPORTED_FILE_TYPE"
        assert ".zip" in data["error"]["message"]


class TestDocumentNotFound:
    def test_get_nonexistent(self, client):
        resp = client.get("/api/v1/documents/doc-nope")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"

    def test_process_nonexistent(self, client):
        resp = client.post("/api/v1/documents/doc-nope/process")
        assert resp.status_code == 404

    def test_status_nonexistent(self, client):
        resp = client.get("/api/v1/documents/doc-nope/status")
        assert resp.status_code == 404

    def test_retry_nonexistent(self, client):
        resp = client.post("/api/v1/documents/doc-nope/retry")
        assert resp.status_code == 404
