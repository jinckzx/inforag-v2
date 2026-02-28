"""Image serving endpoint for extracted document images."""

from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse, JSONResponse

from inforag.dependencies import get_rag_service, verify_api_key
from inforag.models.responses import error_responses
from inforag.services.rag_service import RAGService

router = APIRouter()

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp", ".svg"}


@router.get(
    "/{document_id}/{filename}",
    summary="Serve document image",
    responses={
        200: {
            "description": "The image file.",
            "content": {
                "image/png": {},
                "image/jpeg": {},
                "image/gif": {},
                "image/webp": {},
                "image/svg+xml": {},
            },
        },
        **error_responses(400, 401, 404, 500),
    },
)
async def serve_image(
    document_id: str,
    filename: str,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Serve an extracted image from document processing."""
    # Validate filename extension
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content={"error": {"code": "INVALID_IMAGE_TYPE", "message": f"Not an image: {ext}"}},
        )

    # Search common image locations
    search_dirs = [
        Path(rag.settings.parser_output_dir),
        Path(rag.settings.upload_dir) / document_id,
        Path(rag.settings.working_dir),
    ]

    for base_dir in search_dirs:
        # Direct path
        candidate = base_dir / filename
        if candidate.is_file():
            return FileResponse(str(candidate))

        # Search recursively (limited depth)
        for match in base_dir.rglob(filename):
            if match.is_file():
                return FileResponse(str(match))

    return JSONResponse(
        status_code=404,
        content={"error": {"code": "IMAGE_NOT_FOUND", "message": f"Image '{filename}' not found"}},
    )
