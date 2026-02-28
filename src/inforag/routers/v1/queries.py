"""Query endpoints: standard, streaming, context-only, multimodal, VLM."""

import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from inforag.dependencies import get_rag_service, verify_api_key
from inforag.models.queries import (
    ContextQueryRequest,
    ContextQueryResponse,
    MultimodalQueryRequest,
    QueryRequest,
    QueryResponse,
    StreamChunk,
    VLMQueryRequest,
    VLMQueryResponse,
)
from inforag.models.responses import error_responses
from inforag.services.rag_service import RAGService

router = APIRouter()


@router.post(
    "/query",
    summary="Query knowledge base",
    response_model=QueryResponse,
    responses=error_responses(401, 422, 500, 503),
)
async def query(
    request: QueryRequest,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Standard RAG query. Returns generated answer with references."""
    if request.metadata_filters:
        raise HTTPException(status_code=400, detail="Metadata filters are only supported on KB-scoped query endpoints (/{kb_id}/query).")
    kwargs = {"top_k": request.top_k}
    if request.system_prompt:
        kwargs["system_prompt"] = request.system_prompt
    if request.conversation_history:
        kwargs["history_messages"] = [
            {"role": m.role, "content": m.content}
            for m in request.conversation_history
        ]

    response = await rag.query(request.query, mode=request.mode.value, **kwargs)

    return QueryResponse(
        response=response,
        references=[],  # TODO: extract references from response
        mode=request.mode.value,
        metadata={},
    )


@router.post(
    "/query/stream",
    summary="Query knowledge base (streaming)",
    responses={
        200: {
            "description": "NDJSON stream of response chunks.",
            "content": {
                "application/x-ndjson": {
                    "schema": StreamChunk.model_json_schema(),
                },
            },
        },
        **error_responses(401, 422, 500, 503),
    },
)
async def query_stream(
    request: QueryRequest,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Streaming RAG query. Returns NDJSON stream."""
    if request.metadata_filters:
        raise HTTPException(status_code=400, detail="Metadata filters are only supported on KB-scoped query endpoints (/{kb_id}/query/stream).")

    async def generate():
        try:
            async for chunk in rag.query_stream(
                request.query, mode=request.mode.value, top_k=request.top_k
            ):
                yield json.dumps({"response": chunk}) + "\n"
        except Exception as e:
            yield json.dumps({"error": str(e)}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


@router.post(
    "/query/context",
    summary="Get retrieval context",
    response_model=ContextQueryResponse,
    responses=error_responses(401, 422, 500, 503),
)
async def query_context(
    request: ContextQueryRequest,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Data-only query: returns retrieved chunks/entities without LLM generation."""
    if request.metadata_filters:
        raise HTTPException(status_code=400, detail="Metadata filters are only supported on KB-scoped query endpoints (/{kb_id}/query/context).")
    context = await rag.query_context_only(
        request.query, mode=request.mode.value, top_k=request.top_k
    )
    return ContextQueryResponse(
        context=context,
        mode=request.mode.value,
    )


@router.post(
    "/query/multimodal",
    summary="Multimodal query",
    response_model=QueryResponse,
    responses=error_responses(401, 422, 500, 503),
)
async def query_multimodal(
    request: MultimodalQueryRequest,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Query with additional multimodal content (images, tables, equations)."""
    if request.metadata_filters:
        raise HTTPException(status_code=400, detail="Metadata filters are only supported on KB-scoped query endpoints (/{kb_id}/query/multimodal).")
    multimodal_content = [item.model_dump(exclude_none=True) for item in request.multimodal_content]

    response = await rag.query_multimodal(
        request.query,
        multimodal_content=multimodal_content,
        mode=request.mode.value,
    )

    return QueryResponse(
        response=response,
        references=[],
        mode=request.mode.value,
    )


@router.post(
    "/query/vlm",
    summary="VLM-enhanced query",
    response_model=VLMQueryResponse,
    responses=error_responses(401, 422, 500, 503),
)
async def query_vlm(
    request: VLMQueryRequest,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """VLM-enhanced query — auto-detects images in retrieval context."""
    kwargs = {}
    if request.system_prompt:
        kwargs["system_prompt"] = request.system_prompt

    response = await rag.query_vlm(
        request.query, mode=request.mode.value, **kwargs
    )

    return VLMQueryResponse(
        response=response,
        vlm_enhanced=True,
        mode=request.mode.value,
    )
