"""Health and configuration response models."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Service health/liveness information."""

    status: str = Field(..., description="Service status: 'healthy' or 'degraded'.")
    rag_initialized: bool = Field(default=False, description="Whether the RAG engine is initialized.")
    parser: Optional[str] = Field(default=None, description="Active parser name.")
    version: Optional[str] = Field(default=None, description="InfoRAG version string.")


class ReadinessResponse(BaseModel):
    """Service readiness probe result."""

    status: str = Field(..., description="'ready' when fully initialized, 'not_ready' otherwise.")


class ParserInfoResponse(BaseModel):
    """Parser installation status and routing rules."""

    parser: str = Field(..., description="Active parser mode: 'auto', 'simple', or 'advanced'.")
    paddle_installed: bool = Field(default=False, description="Whether PaddleOCR/PPStructure is installed.")
    docling_installed: bool = Field(default=False, description="Whether Docling is installed.")
    simple_installed: bool = Field(default=False, description="Whether simple parser libs (pypdf, python-docx, etc.) are installed.")
    routing: dict[str, Any] = Field(default_factory=dict, description="File-type-to-parser routing rules.")


class VectorBackendItem(BaseModel):
    """A single vector DB backend description."""

    name: str = Field(..., description="Human-readable backend name.")
    class_name: str = Field(..., description="LightRAG storage class name.")
    active: bool = Field(default=False, description="Whether this backend is currently active.")
    supports_native_metadata_filter: bool = Field(default=False, description="Whether this backend supports native metadata filtering during vector search.")
    required_env_vars: list[str] = Field(default_factory=list, description="Environment variables required by this backend.")
    env_vars_configured: dict[str, bool] = Field(default_factory=dict, description="Whether each required env var is set.")
    optional_dependencies: list[str] = Field(default_factory=list, description="Python packages required for this backend.")
    description: str = Field(default="", description="Short description of the backend.")


class VectorBackendsResponse(BaseModel):
    """List of all supported vector DB backends."""

    current_backend: str = Field(..., description="Currently active backend class name.")
    backends: list[VectorBackendItem] = Field(default_factory=list, description="All supported backends.")
