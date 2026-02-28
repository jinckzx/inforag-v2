"""Tests for document lifecycle endpoints."""

from pathlib import Path


class TestDocumentUpload:
    def test_upload_pdf_returns_201(self, client, sample_pdf_bytes):
        resp = client.post(
            "/api/v1/documents",
            files={"file": ("report.pdf", sample_pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["filename"] == "report.pdf"
        assert data["status"] == "uploaded"
        assert data["size_bytes"] == len(sample_pdf_bytes)
        assert data["id"].startswith("doc-")
        assert "created_at" in data

    def test_upload_docx_returns_201(self, client, sample_docx_bytes):
        resp = client.post(
            "/api/v1/documents",
            files={"file": ("doc.docx", sample_docx_bytes, "application/vnd.openxmlformats")},
        )
        assert resp.status_code == 201
        assert resp.json()["filename"] == "doc.docx"

    def test_upload_unsupported_type_returns_400(self, client):
        resp = client.post(
            "/api/v1/documents",
            files={"file": ("data.xyz", b"some content", "application/octet-stream")},
        )
        assert resp.status_code == 400
        assert "UNSUPPORTED_FILE_TYPE" in resp.json()["error"]["code"]

    def test_upload_creates_file_on_disk(self, client, sample_pdf_bytes, test_settings):
        resp = client.post(
            "/api/v1/documents",
            files={"file": ("disk_test.pdf", sample_pdf_bytes, "application/pdf")},
        )
        doc_id = resp.json()["id"]
        upload_dir = Path(test_settings.upload_dir) / doc_id
        assert upload_dir.exists()
        files = list(upload_dir.iterdir())
        assert len(files) == 1
        assert files[0].name == "disk_test.pdf"
        assert files[0].read_bytes() == sample_pdf_bytes

    def test_upload_without_file_returns_422(self, client):
        resp = client.post("/api/v1/documents")
        assert resp.status_code == 422


class TestDocumentList:
    def test_list_empty_returns_200(self, client):
        resp = client.get("/api/v1/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert "documents" in data
        assert "pagination" in data
        assert "status_counts" in data

    def test_list_pagination_defaults(self, client):
        data = client.get("/api/v1/documents").json()
        assert data["pagination"]["page"] == 1
        assert data["pagination"]["page_size"] == 20

    def test_list_pagination_params(self, client):
        resp = client.get("/api/v1/documents?page=2&page_size=5")
        assert resp.status_code == 200
        data = resp.json()
        assert data["pagination"]["page"] == 2
        assert data["pagination"]["page_size"] == 5

    def test_list_with_docs_in_storage(self, client, mock_rag_service):
        mock_rag_service._mock_doc_status.add_doc("doc-abc", {
            "file_path": "report.pdf",
            "status": "processed",
            "content_length": 5000,
            "chunks_count": 10,
        })
        data = client.get("/api/v1/documents").json()
        assert data["pagination"]["total_count"] == 1
        assert data["documents"][0]["id"] == "doc-abc"
        assert data["documents"][0]["status"] == "ready"  # mapped from "processed"

    def test_list_filter_by_status(self, client, mock_rag_service):
        mock_rag_service._mock_doc_status.add_doc("doc-1", {"status": "processed", "file_path": "a.pdf"})
        mock_rag_service._mock_doc_status.add_doc("doc-2", {"status": "failed", "file_path": "b.pdf"})

        data = client.get("/api/v1/documents?status=failed").json()
        assert data["pagination"]["total_count"] == 1
        assert data["documents"][0]["id"] == "doc-2"


class TestDocumentGet:
    def test_get_uploaded_doc(self, client, uploaded_doc):
        doc_id = uploaded_doc["id"]
        resp = client.get(f"/api/v1/documents/{doc_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "uploaded"

    def test_get_nonexistent_doc_returns_404(self, client):
        resp = client.get("/api/v1/documents/doc-nonexistent")
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


class TestDocumentProcess:
    def test_process_returns_202(self, client, uploaded_doc):
        doc_id = uploaded_doc["id"]
        resp = client.post(f"/api/v1/documents/{doc_id}/process")
        assert resp.status_code == 202
        data = resp.json()
        assert data["status"] == "processing"
        assert data["id"] == doc_id

    def test_process_with_custom_method(self, client, uploaded_doc):
        doc_id = uploaded_doc["id"]
        resp = client.post(
            f"/api/v1/documents/{doc_id}/process",
            json={"parse_method": "ocr"},
        )
        assert resp.status_code == 202

    def test_process_nonexistent_returns_404(self, client):
        resp = client.post("/api/v1/documents/doc-fake/process")
        assert resp.status_code == 404


class TestDocumentStatus:
    def test_status_of_uploaded_doc(self, client, uploaded_doc):
        doc_id = uploaded_doc["id"]
        resp = client.get(f"/api/v1/documents/{doc_id}/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] == doc_id
        assert data["status"] == "uploaded"

    def test_status_nonexistent_returns_404(self, client):
        resp = client.get("/api/v1/documents/doc-ghost/status")
        assert resp.status_code == 404


class TestDocumentRetry:
    def test_retry_returns_202(self, client, uploaded_doc):
        doc_id = uploaded_doc["id"]
        resp = client.post(f"/api/v1/documents/{doc_id}/retry")
        assert resp.status_code == 202
        assert resp.json()["status"] == "processing"

    def test_retry_nonexistent_returns_404(self, client):
        resp = client.post("/api/v1/documents/doc-nope/retry")
        assert resp.status_code == 404


class TestDocumentDelete:
    def test_delete_returns_200(self, client, uploaded_doc, test_settings):
        doc_id = uploaded_doc["id"]
        resp = client.delete(f"/api/v1/documents/{doc_id}")
        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"

        # Verify files removed from disk
        upload_dir = Path(test_settings.upload_dir) / doc_id
        assert not upload_dir.exists()

    def test_delete_nonexistent_succeeds(self, client):
        # Delete is idempotent — doesn't fail if doc doesn't exist
        resp = client.delete("/api/v1/documents/doc-gone")
        assert resp.status_code == 200


class TestTextInsert:
    def test_insert_text_returns_201(self, client):
        resp = client.post(
            "/api/v1/documents/text",
            json={"text": "This is some test content for RAG ingestion.", "source": "unit_test"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["id"].startswith("doc-")
        assert data["status"] == "processing"
        assert data["content_length"] == 44
        assert data["source"] == "unit_test"

    def test_insert_empty_text_returns_422(self, client):
        resp = client.post("/api/v1/documents/text", json={"text": ""})
        assert resp.status_code == 422

    def test_insert_text_calls_lightrag(self, client, mock_rag_service):
        client.post("/api/v1/documents/text", json={"text": "Hello RAG"})
        mock_rag_service.rag.lightrag.ainsert.assert_called_once()
