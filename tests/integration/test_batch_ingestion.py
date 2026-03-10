"""Integration tests for batch upload and processing.

Exercises the full batch flow: upload → list → status → process → status,
using a real SQLite database and MockKBManager (no-op start_processing).
"""

import pytest

from inforag.db.engine import Database
from inforag.db.repositories import BatchRepository, DocumentRepository
from inforag.services.kb_manager import KnowledgebaseManager

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class BatchTestKBManager(KnowledgebaseManager):
    """KBManager with no-op start_processing for batch tests."""

    async def initialize(self):
        pass  # No disk scanning

    def start_processing(self, kb, doc_id: str, file_path: str, parse_method: str = "auto") -> None:
        """No-op — avoids asyncio.create_task() which doesn't work in tests."""
        pass


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def batch_db(integration_settings):
    """Real SQLite database for batch tests."""
    db = Database()
    await db.connect(integration_settings.database_url)
    await db.create_tables()
    yield db
    await db.disconnect()


@pytest.fixture
async def batch_mgr(integration_settings, batch_db):
    """KBManager with real DB, no-op processing."""
    integration_settings.ensure_directories()
    mgr = BatchTestKBManager(integration_settings, database=batch_db)
    await mgr.initialize()
    yield mgr
    await mgr.shutdown()


@pytest.fixture
async def batch_kb(batch_mgr):
    """Pre-created KB for batch tests."""
    kb = await batch_mgr.create_kb(name="Batch Test KB", description="For batch integration tests")
    return kb


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBatchUpload:
    """Test batch upload creates batch + documents in DB correctly."""

    async def test_batch_upload_creates_batch_and_docs(self, batch_mgr, batch_kb):
        files = [
            ("doc1.txt", b"Hello world document one"),
            ("doc2.txt", b"Second document content"),
            ("doc3.txt", b"Third document for batch"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)

        assert result["batch_id"].startswith("batch-")
        assert result["kb_id"] == batch_kb.kb_id
        assert len(result["documents"]) == 3
        assert len(result["failed_uploads"]) == 0

        for doc in result["documents"]:
            assert doc["doc_id"].startswith("doc-")
            assert doc["status"] == "uploaded"
            assert doc["size_bytes"] > 0

    async def test_batch_upload_unsupported_file_records_failure(self, batch_mgr, batch_kb):
        files = [
            ("good.txt", b"Valid text file"),
            ("bad.xyz", b"Unsupported file type"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)

        assert len(result["documents"]) == 1
        assert len(result["failed_uploads"]) == 1
        assert result["failed_uploads"][0]["filename"] == "bad.xyz"

    async def test_batch_persisted_in_db(self, batch_mgr, batch_kb):
        files = [("test.txt", b"Test content")]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        # Verify batch exists in DB
        batch = await batch_mgr.get_batch_async(batch_kb, batch_id)
        assert batch["batch_id"] == batch_id
        assert len(batch["documents"]) == 1

    async def test_documents_linked_to_batch_in_db(self, batch_mgr, batch_kb, batch_db):
        files = [
            ("a.txt", b"File A"),
            ("b.txt", b"File B"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        # Verify documents are linked via batch_id in DB
        async with batch_db.get_session() as session:
            doc_repo = DocumentRepository(session)
            docs = await doc_repo.list_by_batch(batch_id)
            assert len(docs) == 2
            filenames = {d.filename for d in docs}
            assert filenames == {"a.txt", "b.txt"}


class TestBatchList:
    """Test batch listing returns correct data from DB."""

    async def test_list_batches_returns_all(self, batch_mgr, batch_kb):
        # Create two batches
        await batch_mgr.create_batch_upload(batch_kb, [("a.txt", b"A")])
        await batch_mgr.create_batch_upload(batch_kb, [("b.txt", b"B")])

        batches = await batch_mgr.list_batches(batch_kb)
        assert len(batches) == 2

    async def test_list_batches_includes_documents(self, batch_mgr, batch_kb):
        """Key bug regression: list_batches from DB must include documents."""
        files = [
            ("x.txt", b"File X"),
            ("y.txt", b"File Y"),
            ("z.txt", b"File Z"),
        ]
        await batch_mgr.create_batch_upload(batch_kb, files)

        batches = await batch_mgr.list_batches(batch_kb)
        assert len(batches) == 1

        batch = batches[0]
        assert "documents" in batch, "DB path must include 'documents' key"
        assert len(batch["documents"]) == 3

    async def test_list_batches_kb_isolation(self, batch_mgr):
        """Batches from different KBs are isolated."""
        kb1 = await batch_mgr.create_kb(name="KB1")
        kb2 = await batch_mgr.create_kb(name="KB2")

        await batch_mgr.create_batch_upload(kb1, [("a.txt", b"A")])
        await batch_mgr.create_batch_upload(kb1, [("b.txt", b"B")])
        await batch_mgr.create_batch_upload(kb2, [("c.txt", b"C")])

        batches_kb1 = await batch_mgr.list_batches(kb1)
        batches_kb2 = await batch_mgr.list_batches(kb2)
        assert len(batches_kb1) == 2
        assert len(batches_kb2) == 1


class TestBatchStatus:
    """Test batch status aggregation."""

    async def test_initial_status_all_uploaded(self, batch_mgr, batch_kb):
        files = [("a.txt", b"A"), ("b.txt", b"B")]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        status = await batch_mgr.get_batch_status(batch_kb, batch_id)
        assert status["status"] == "uploaded"
        assert status["total"] == 2
        assert status["uploaded"] == 2
        assert status["completed"] == 0
        assert status["processing"] == 0
        assert status["failed"] == 0
        assert status["progress_percent"] == 0.0

    async def test_status_documents_list(self, batch_mgr, batch_kb):
        files = [("a.txt", b"A")]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        status = await batch_mgr.get_batch_status(batch_kb, batch_id)
        assert len(status["documents"]) == 1
        assert status["documents"][0]["filename"] == "a.txt"


class TestBatchProcess:
    """Test batch processing flow."""

    async def test_process_batch_starts_all_docs(self, batch_mgr, batch_kb):
        files = [
            ("a.txt", b"Content A"),
            ("b.txt", b"Content B"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = result["batch_id"]

        # Process should not raise
        processed = await batch_mgr.process_batch(batch_kb, batch_id)
        assert len(processed["documents"]) == 2

    async def test_process_batch_not_found_raises(self, batch_mgr, batch_kb):
        from inforag.exceptions import BatchNotFoundError

        with pytest.raises(BatchNotFoundError):
            await batch_mgr.process_batch(batch_kb, "batch-nonexistent")


class TestBatchEndToEnd:
    """End-to-end batch flow: upload → list → status → process → status."""

    async def test_full_batch_lifecycle(self, batch_mgr, batch_kb):
        # 1. Upload batch
        files = [
            ("report.txt", b"This is a test report about AI."),
            ("notes.txt", b"Meeting notes from the sprint review."),
            ("summary.txt", b"Executive summary of Q4 results."),
        ]
        upload_result = await batch_mgr.create_batch_upload(batch_kb, files)
        batch_id = upload_result["batch_id"]
        assert len(upload_result["documents"]) == 3

        # 2. List batches — should include this batch with documents
        batches = await batch_mgr.list_batches(batch_kb)
        assert len(batches) >= 1
        our_batch = next(b for b in batches if b["batch_id"] == batch_id)
        assert "documents" in our_batch
        assert len(our_batch["documents"]) == 3

        # 3. Check status before processing
        status_before = await batch_mgr.get_batch_status(batch_kb, batch_id)
        assert status_before["total"] == 3
        assert status_before["uploaded"] == 3
        assert status_before["completed"] == 0

        # 4. Process batch
        processed = await batch_mgr.process_batch(batch_kb, batch_id)
        assert len(processed["documents"]) == 3

        # 5. Check status after processing (start_processing is no-op,
        #    so docs stay "uploaded" in DB — but the flow shouldn't error)
        status_after = await batch_mgr.get_batch_status(batch_kb, batch_id)
        assert status_after["total"] == 3

    async def test_batch_with_mixed_valid_invalid_files(self, batch_mgr, batch_kb):
        """Upload with mix of valid and invalid files."""
        files = [
            ("good1.txt", b"Valid document one"),
            ("good2.md", b"# Valid markdown"),
            ("bad.exe", b"Invalid executable"),
        ]
        result = await batch_mgr.create_batch_upload(batch_kb, files)

        assert len(result["documents"]) == 2
        assert len(result["failed_uploads"]) == 1
        assert result["failed_uploads"][0]["filename"] == "bad.exe"

        # Batch still processable with good docs
        batch_id = result["batch_id"]
        processed = await batch_mgr.process_batch(batch_kb, batch_id)
        assert len(processed["documents"]) == 2
