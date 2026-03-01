"""Document lifecycle endpoints: upload, list, process, status, delete."""

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import JSONResponse

from inforag.dependencies import get_rag_service, verify_api_key
from inforag.exceptions import DocumentNotFoundError
from inforag.upload_security import sanitize_filename, validate_upload_size
from inforag.models.common import DeleteResponse
from inforag.models.documents import (
    DocumentProcessRequest,
    DocumentProcessResponse,
    DocumentResponse,
    DocumentStatus,
    DocumentStatusResponse,
    DocumentUploadResponse,
    TextInsertRequest,
    TextInsertResponse,
)
from inforag.models.responses import error_responses
from inforag.services.rag_service import RAGService

router = APIRouter()


@router.post(
    "",
    summary="Upload document",
    response_model=DocumentUploadResponse,
    status_code=201,
    responses=error_responses(400, 401, 422, 500),
)
async def upload_document(
    file: UploadFile = File(..., description="The document file to upload."),
    metadata: Optional[str] = Form(None, description="Optional JSON metadata string."),
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Upload a document file. Returns doc ID. Does NOT start processing."""
    content = await file.read()
    validate_upload_size(content)
    safe_name = sanitize_filename(file.filename)
    doc_info = await rag.save_upload(safe_name, content)

    return DocumentUploadResponse(
        id=doc_info["id"],
        filename=doc_info["filename"],
        content_type=file.content_type,
        size_bytes=doc_info["size_bytes"],
        status=DocumentStatus.UPLOADED,
        parser=rag.settings.parser,
        created_at=doc_info["created_at"],
    )


@router.get(
    "",
    summary="List documents",
    responses=error_responses(401, 500),
)
async def list_documents(
    status: Optional[str] = Query(None, description="Filter by status: uploaded, processing, ready, or failed."),
    page: int = Query(1, ge=1, description="Page number (1-indexed)."),
    page_size: int = Query(20, ge=1, le=100, description="Items per page (1-100)."),
    sort_by: str = Query("created_at", description="Field to sort by."),
    sort_order: str = Query("desc", description="Sort direction: 'asc' or 'desc'."),
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """List documents with pagination and filtering."""
    # Use LightRAG's doc_status storage if available
    documents = []
    status_counts = {"uploaded": 0, "processing": 0, "ready": 0, "failed": 0}

    if rag.rag and rag.rag.lightrag:
        try:
            doc_status_store = rag.rag.lightrag.doc_status
            all_docs = await doc_status_store.get_all()
            for doc_id, doc_data in all_docs.items():
                doc_status = doc_data.get("status", "unknown")
                # Map LightRAG status to InfoRAG status
                mapped = _map_status(doc_status)
                if mapped in status_counts:
                    status_counts[mapped] += 1
                if status and mapped != status:
                    continue
                documents.append({
                    "id": doc_id,
                    "filename": doc_data.get("file_path", doc_id),
                    "status": mapped,
                    "content_length": doc_data.get("content_length"),
                    "chunks_count": doc_data.get("chunks_count"),
                    "created_at": doc_data.get("created_at"),
                    "updated_at": doc_data.get("updated_at"),
                    "error_message": doc_data.get("error_msg"),
                })
        except Exception:
            pass

    # Pagination
    total = len(documents)
    start = (page - 1) * page_size
    end = start + page_size
    paginated = documents[start:end]

    return {
        "documents": paginated,
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total_count": total,
            "total_pages": (total + page_size - 1) // page_size if total > 0 else 0,
            "has_next": end < total,
            "has_prev": page > 1,
        },
        "status_counts": status_counts,
    }


@router.get(
    "/{document_id}",
    summary="Get document details",
    responses=error_responses(401, 404, 500),
)
async def get_document(
    document_id: str,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Get document metadata and status."""
    status = await rag.get_document_status(document_id)
    return status


@router.post(
    "/{document_id}/process",
    summary="Process document",
    response_model=DocumentProcessResponse,
    status_code=202,
    responses=error_responses(401, 404, 409, 500),
)
async def process_document(
    document_id: str,
    request: Optional[DocumentProcessRequest] = None,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Start async processing of an uploaded document."""
    from pathlib import Path

    # Find the uploaded file
    upload_dir = Path(rag.settings.upload_dir) / document_id
    if not upload_dir.exists():
        raise DocumentNotFoundError(document_id)

    files = list(upload_dir.iterdir())
    if not files:
        raise DocumentNotFoundError(document_id)

    file_path = str(files[0])
    parse_method = request.parse_method if request else "auto"

    rag.start_processing(document_id, file_path, parse_method=parse_method)

    return DocumentProcessResponse(
        id=document_id,
        status=DocumentStatus.PROCESSING,
        message="Document processing started",
    )


@router.get(
    "/{document_id}/status",
    summary="Get document processing status",
    response_model=DocumentStatusResponse,
    responses=error_responses(401, 404, 500),
)
async def get_document_status(
    document_id: str,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Get detailed processing status."""
    status_data = await rag.get_document_status(document_id)
    return DocumentStatusResponse(
        id=document_id,
        status=_map_status(status_data.get("status", "unknown")),
        content_length=status_data.get("content_length"),
        chunks_count=status_data.get("chunks_count"),
        error_message=status_data.get("error_message") or status_data.get("error_msg"),
        created_at=status_data.get("created_at"),
        updated_at=status_data.get("updated_at"),
    )


@router.post(
    "/{document_id}/retry",
    summary="Retry failed document",
    response_model=DocumentProcessResponse,
    status_code=202,
    responses=error_responses(401, 404, 500),
)
async def retry_document(
    document_id: str,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Reset a failed document and re-trigger processing."""
    from pathlib import Path

    upload_dir = Path(rag.settings.upload_dir) / document_id
    if not upload_dir.exists():
        raise DocumentNotFoundError(document_id)

    files = list(upload_dir.iterdir())
    if not files:
        raise DocumentNotFoundError(document_id)

    rag.start_processing(document_id, str(files[0]))

    return DocumentProcessResponse(
        id=document_id,
        status=DocumentStatus.PROCESSING,
        message="Document reprocessing started",
    )


@router.delete(
    "/{document_id}",
    summary="Delete document",
    response_model=DeleteResponse,
    responses=error_responses(401, 404, 500),
)
async def delete_document(
    document_id: str,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Delete a document and all associated data."""
    await rag.delete_document(document_id)
    return {"status": "deleted", "id": document_id}


@router.post(
    "/text",
    summary="Insert raw text",
    response_model=TextInsertResponse,
    status_code=201,
    responses=error_responses(401, 422, 500, 503),
)
async def insert_text(
    request: TextInsertRequest,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Insert raw text directly into the RAG engine."""
    doc_id = await rag.insert_text(request.text)
    return TextInsertResponse(
        id=doc_id,
        status=DocumentStatus.PROCESSING,
        content_length=len(request.text),
        source=request.source,
    )


def _map_status(raw_status: str) -> str:
    """Map LightRAG/RAGAnything status to InfoRAG DocumentStatus."""
    mapping = {
        "ready": "uploaded",
        "pending": "uploaded",
        "handling": "processing",
        "processing": "processing",
        "processed": "ready",
        "failed": "failed",
        "uploaded": "uploaded",
    }
    return mapping.get(raw_status.lower(), raw_status)
