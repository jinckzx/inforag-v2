"""Repository for knowledgebase CRUD operations."""

from datetime import datetime, timezone

from sqlalchemy import func, select

from inforag.db.models import KnowledgebaseRow
from inforag.db.repositories.base import BaseRepository


class KnowledgebaseRepository(BaseRepository):
    """Persistence layer for knowledgebase metadata."""

    async def create(
        self,
        id: str,
        name: str,
        description: str = "",
    ) -> KnowledgebaseRow:
        now = datetime.now(timezone.utc)
        row = KnowledgebaseRow(
            id=id,
            name=name,
            description=description,
            status="active",
            created_at=now,
            updated_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_by_id(self, kb_id: str) -> KnowledgebaseRow | None:
        return await self.session.get(KnowledgebaseRow, kb_id)

    async def get_by_name_ci(self, name: str) -> KnowledgebaseRow | None:
        """Case-insensitive name lookup."""
        stmt = select(KnowledgebaseRow).where(
            func.lower(KnowledgebaseRow.name) == name.lower()
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_all(self) -> list[KnowledgebaseRow]:
        stmt = select(KnowledgebaseRow).order_by(KnowledgebaseRow.created_at)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def update(self, kb_id: str, **fields) -> KnowledgebaseRow | None:
        row = await self.get_by_id(kb_id)
        if row is None:
            return None
        for key, value in fields.items():
            if hasattr(row, key):
                setattr(row, key, value)
        row.updated_at = datetime.now(timezone.utc)
        await self.session.flush()
        return row

    async def delete(self, kb_id: str) -> bool:
        row = await self.get_by_id(kb_id)
        if row is None:
            return False
        await self.session.delete(row)
        await self.session.flush()
        return True
