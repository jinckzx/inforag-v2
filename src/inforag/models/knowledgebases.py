"""Knowledgebase request/response models."""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class KnowledgebaseStatus(str, Enum):
    ACTIVE = "active"
    INITIALIZING = "initializing"
    ERROR = "error"


class KnowledgebaseCreateRequest(BaseModel):
    """Request to create a new knowledgebase."""

    name: str = Field(..., min_length=1, max_length=255, description="Unique name for the knowledgebase.")
    description: str = Field(default="", max_length=2000, description="Optional description of the knowledgebase's purpose.")


class KnowledgebaseUpdateRequest(BaseModel):
    """Request to update knowledgebase metadata."""

    name: Optional[str] = Field(None, min_length=1, max_length=255, description="New name (must be unique across all KBs).")
    description: Optional[str] = Field(None, max_length=2000, description="New description text.")


class KnowledgebaseResponse(BaseModel):
    """Knowledgebase details."""

    id: str = Field(..., description="Unique knowledgebase identifier (e.g. 'kb-a1b2c3d4e5f6').")
    name: str = Field(..., description="Knowledgebase name.")
    description: str = Field(default="", description="Knowledgebase description.")
    status: KnowledgebaseStatus = Field(default=KnowledgebaseStatus.ACTIVE, description="Current KB status.")
    document_count: int = Field(default=0, description="Number of documents in the knowledgebase.")
    created_at: datetime = Field(..., description="Creation timestamp (UTC).")
    updated_at: datetime = Field(..., description="Last update timestamp (UTC).")


class KnowledgebaseListResponse(BaseModel):
    """Paginated list of knowledgebases."""

    knowledgebases: list[KnowledgebaseResponse] = Field(description="Knowledgebases on the current page.")
    pagination: "Pagination" = Field(description="Pagination metadata.")


# Avoid circular import
from inforag.models.common import Pagination  # noqa: E402

KnowledgebaseListResponse.model_rebuild()
