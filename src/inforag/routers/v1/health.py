"""Health and configuration endpoints."""

import os

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from inforag.dependencies import get_rag_service
from inforag.models.health import (
    HealthResponse,
    ParserInfoResponse,
    ReadinessResponse,
    StorageBackendsResponse,
    VectorBackendsResponse,
)
from inforag.models.responses import error_responses
from inforag.services.rag_service import RAGService

router = APIRouter()


@router.get(
    "/health",
    summary="Health check",
    responses=error_responses(500),
)
async def health(rag: RAGService = Depends(get_rag_service)):
    """Liveness check: service status, parser, model connectivity."""
    return rag.get_health_info()


@router.get(
    "/health/ready",
    summary="Readiness probe",
    response_model=ReadinessResponse,
    responses=error_responses(500, 503),
)
async def readiness(rag: RAGService = Depends(get_rag_service)):
    """Readiness probe: returns 200 only when fully initialized."""
    if not rag.is_ready:
        return JSONResponse(status_code=503, content={"status": "not_ready"})
    return {"status": "ready"}


@router.get(
    "/config",
    summary="Get configuration",
    responses=error_responses(500, 503),
)
async def get_config(rag: RAGService = Depends(get_rag_service)):
    """Return current system configuration (no secrets)."""
    return rag.get_config_info()


@router.get(
    "/config/parsers",
    summary="Get parser info",
    response_model=ParserInfoResponse,
    responses=error_responses(500, 503),
)
async def get_parsers(rag: RAGService = Depends(get_rag_service)):
    """Return parser installation status and routing rules."""
    if rag.rag and hasattr(rag.rag, "doc_parser"):
        parser = rag.rag.doc_parser
        if hasattr(parser, "get_routing_info"):
            return parser.get_routing_info()
    return {"parser": "unknown", "routing": {}}


@router.get(
    "/config/vector-backends",
    summary="List supported vector DB backends",
    response_model=VectorBackendsResponse,
    responses=error_responses(500),
)
async def get_vector_backends(rag: RAGService = Depends(get_rag_service)):
    """Return all supported vector DB backends and which one is active."""
    from inforag.vector_backends import VECTOR_BACKENDS

    current = rag.settings.vector_storage
    backends = []
    for class_name, info in VECTOR_BACKENDS.items():
        env_status = {var: os.environ.get(var) is not None for var in info.required_env_vars}
        backends.append({
            "name": info.name,
            "class_name": info.class_name,
            "active": class_name == current,
            "supports_native_metadata_filter": info.supports_native_metadata_filter,
            "required_env_vars": info.required_env_vars,
            "env_vars_configured": env_status,
            "optional_dependencies": info.optional_dependencies,
            "description": info.description,
        })
    return {"current_backend": current, "backends": backends}


@router.get(
    "/config/storage-backends",
    summary="List all storage backends (vector, graph, KV, doc_status)",
    response_model=StorageBackendsResponse,
    responses=error_responses(500),
)
async def get_storage_backends(rag: RAGService = Depends(get_rag_service)):
    """Return all 4 LightRAG storage dimensions with current selection and scaling readiness."""
    from inforag.storage_backends import get_all_storage_info

    return get_all_storage_info(
        vector_storage=rag.settings.vector_storage,
        graph_storage=rag.settings.graph_storage,
        kv_storage=rag.settings.kv_storage,
        doc_status_storage=rag.settings.doc_status_storage,
    )
