"""Knowledge graph read endpoints."""

from typing import Optional

from fastapi import APIRouter, Depends, Query

from inforag.dependencies import get_rag_service, verify_api_key
from inforag.models.graph import (
    EntityDetailResponse,
    EntityExistsResponse,
    GraphDataResponse,
    GraphNode,
    GraphStatsResponse,
    LabelResponse,
    PopularLabelItem,
    PopularLabelsResponse,
)
from inforag.models.responses import error_responses
from inforag.services.rag_service import RAGService

router = APIRouter()


@router.get(
    "/stats",
    summary="Get graph statistics",
    response_model=GraphStatsResponse,
    responses=error_responses(401, 500, 503),
)
async def graph_stats(
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Graph statistics: node count, edge count, entity type distribution."""
    stats = await rag.get_graph_stats()
    return GraphStatsResponse(**stats)


@router.get(
    "",
    summary="Get full graph data",
    response_model=GraphDataResponse,
    responses=error_responses(401, 500, 503),
)
async def graph_data(
    max_nodes: int = Query(1000, ge=1, le=10000, description="Maximum number of nodes to return."),
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Full graph data with configurable node limit."""
    data = await rag.get_graph_data(max_nodes=max_nodes)
    return GraphDataResponse(
        nodes=[GraphNode(**n) for n in data["nodes"]],
        edges=data["edges"],
        stats=GraphStatsResponse(**data["stats"]),
    )


@router.get(
    "/labels",
    summary="List entity labels",
    response_model=LabelResponse,
    responses=error_responses(401, 500, 503),
)
async def graph_labels(
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """List all entity labels/types in the graph."""
    stats = await rag.get_graph_stats()
    return LabelResponse(labels=list(stats.get("entity_types", {}).keys()))


@router.get(
    "/labels/popular",
    summary="List popular entity labels",
    response_model=PopularLabelsResponse,
    responses=error_responses(401, 500, 503),
)
async def popular_labels(
    limit: int = Query(20, ge=1, le=100, description="Maximum number of labels to return."),
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Labels sorted by node count (most common first)."""
    stats = await rag.get_graph_stats()
    entity_types = stats.get("entity_types", {})
    sorted_types = sorted(entity_types.items(), key=lambda x: x[1], reverse=True)[:limit]
    return PopularLabelsResponse(
        labels=[PopularLabelItem(label=k, count=v) for k, v in sorted_types]
    )


@router.get(
    "/subgraph",
    summary="Get subgraph around entity",
    response_model=GraphDataResponse,
    responses=error_responses(401, 404, 500, 503),
)
async def subgraph(
    label: str = Query(..., description="Entity name or label to center the subgraph around."),
    max_depth: int = Query(3, ge=1, le=10, description="Maximum traversal depth from the center node."),
    max_nodes: int = Query(1000, ge=1, le=10000, description="Maximum number of nodes to return."),
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Get a connected subgraph around an entity."""
    entity_data = await rag.get_entity(label)
    if not entity_data:
        return {"nodes": [], "edges": [], "stats": {"node_count": 0, "edge_count": 0}}

    nodes = [entity_data["entity"]] + entity_data["neighbors"][:max_nodes - 1]
    return {
        "nodes": nodes,
        "edges": entity_data["edges"],
        "stats": {"node_count": len(nodes), "edge_count": len(entity_data["edges"])},
    }


@router.get(
    "/entities/{entity_name}",
    summary="Get entity details",
    responses=error_responses(401, 404, 500, 503),
)
async def entity_detail(
    entity_name: str,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Get entity details and all connected neighbors/edges."""
    data = await rag.get_entity(entity_name)
    if not data:
        return {"error": {"code": "ENTITY_NOT_FOUND", "message": f"Entity '{entity_name}' not found"}}
    return data


@router.get(
    "/entities/{entity_name}/exists",
    summary="Check entity existence",
    response_model=EntityExistsResponse,
    responses=error_responses(401, 500, 503),
)
async def entity_exists(
    entity_name: str,
    rag: RAGService = Depends(get_rag_service),
    _auth: str = Depends(verify_api_key),
):
    """Check if an entity exists in the knowledge graph."""
    exists = await rag.entity_exists(entity_name)
    return EntityExistsResponse(entity_name=entity_name, exists=exists)
