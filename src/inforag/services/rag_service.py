"""Core RAG service — singleton wrapping RAGAnything with HybridParser."""

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from raganything import RAGAnything, RAGAnythingConfig

from inforag.config import Settings
from inforag.exceptions import (
    DocumentAlreadyProcessingError,
    DocumentNotFoundError,
    UnsupportedFileTypeError,
)
from inforag.models.documents import DocumentStatus
from inforag.parser.hybrid_parser import HybridParser

logger = logging.getLogger(__name__)


class RAGService:
    """Wraps RAGAnything with HybridParser and provides document/query operations."""

    SUPPORTED_EXTENSIONS = {
        ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp",
        ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
        ".html", ".htm", ".xhtml",
        ".txt", ".md",
    }

    def __init__(self, settings: Settings):
        self.settings = settings
        self.rag: Optional[RAGAnything] = None
        self._initialized = False
        self._processing_tasks: dict[str, asyncio.Task] = {}
        self._start_time = time.time()

    async def initialize(self) -> None:
        """Initialize RAGAnything with HybridParser."""
        if self._initialized:
            return

        llm_model_func = self._create_llm_func()
        vision_model_func = self._create_vision_func()
        embedding_func = self._create_embedding_func()

        config = RAGAnythingConfig(
            working_dir=self.settings.working_dir,
            parser="docling",  # Initial parser, will be overridden
            parser_output_dir=self.settings.parser_output_dir,
        )

        self.rag = RAGAnything(
            llm_model_func=llm_model_func,
            vision_model_func=vision_model_func,
            embedding_func=embedding_func,
            config=config,
            lightrag_kwargs={
                "vector_storage": self.settings.vector_storage,
                "graph_storage": self.settings.graph_storage,
                "kv_storage": self.settings.kv_storage,
                "doc_status_storage": self.settings.doc_status_storage,
                "llm_model_name": self.settings.llm_model,
                "llm_model_kwargs": {
                    "api_key": self.settings.llm_api_key,
                    "base_url": self.settings.llm_api_base,
                },
            },
        )

        # Override with HybridParser using configured mode
        parser_mode = self.settings.parser
        if parser_mode == "hybrid":
            parser_mode = "advanced"
        self.rag.doc_parser = HybridParser(mode=parser_mode)

        # Skip parser installation check — we handle parser availability
        # separately at document processing time.
        self.rag._parser_installation_checked = True

        # Ensure LightRAG is initialized
        result = await self.rag._ensure_lightrag_initialized()
        if isinstance(result, dict) and not result.get("success", True):
            raise RuntimeError(
                f"Failed to initialize RAG: {result.get('error', 'unknown')}"
            )

        self._initialized = True
        logger.info("RAGService initialized with HybridParser")

    async def shutdown(self) -> None:
        """Cleanup resources."""
        # Snapshot task list to avoid dict-mutation during iteration
        tasks = list(self._processing_tasks.items())
        for task_id, task in tasks:
            if not task.done():
                task.cancel()
                logger.info("Cancelled processing task: %s", task_id)
        self._processing_tasks.clear()

        if self.rag:
            try:
                await self.rag.finalize_storages()
            except Exception as e:
                logger.warning("Error finalizing storages: %s", e)
        self._initialized = False

    @property
    def is_ready(self) -> bool:
        return self._initialized and self.rag is not None

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._start_time

    # --- Document Operations ---

    def generate_doc_id(self, filename: str) -> str:
        """Generate a globally unique document ID (multi-pod safe)."""
        return f"doc-{uuid.uuid4().hex[:12]}"

    async def save_upload(self, filename: str, content: bytes) -> dict[str, Any]:
        """Save an uploaded file to disk and return metadata."""
        ext = Path(filename).suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(ext)

        doc_id = self.generate_doc_id(filename)
        upload_dir = Path(self.settings.upload_dir) / doc_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = upload_dir / filename

        file_path.write_bytes(content)

        return {
            "id": doc_id,
            "filename": filename,
            "file_path": str(file_path),
            "size_bytes": len(content),
            "ext": ext,
            "created_at": datetime.now(timezone.utc),
        }

    async def process_document(
        self,
        doc_id: str,
        file_path: str,
        parse_method: str = "auto",
        **kwargs,
    ) -> None:
        """Process a document asynchronously (called as a background task)."""
        try:
            logger.info("Processing document %s: %s", doc_id, file_path)
            await self.rag.process_document_complete(
                file_path=file_path,
                output_dir=self.settings.parser_output_dir,
                parse_method=parse_method,
                doc_id=doc_id,
                **kwargs,
            )
            logger.info("Document %s processed successfully", doc_id)
        except Exception as e:
            logger.error("Document %s processing failed: %s", doc_id, e)
            raise
        finally:
            self._processing_tasks.pop(doc_id, None)

    def start_processing(self, doc_id: str, file_path: str, **kwargs) -> None:
        """Fire-and-forget document processing."""
        if doc_id in self._processing_tasks:
            task = self._processing_tasks[doc_id]
            if not task.done():
                raise DocumentAlreadyProcessingError(doc_id)

        task = asyncio.create_task(
            self.process_document(doc_id, file_path, **kwargs)
        )
        self._processing_tasks[doc_id] = task

    async def delete_document(self, doc_id: str) -> None:
        """Delete a document and all associated data."""
        # Cancel processing if running
        if doc_id in self._processing_tasks:
            task = self._processing_tasks.pop(doc_id)
            if not task.done():
                task.cancel()

        # Delete from LightRAG
        if self.rag and self.rag.lightrag:
            try:
                await self.rag.lightrag.adelete_by_doc(doc_id)
            except Exception as e:
                logger.warning("Error deleting doc %s from LightRAG: %s", doc_id, e)

        # Delete uploaded files
        upload_dir = Path(self.settings.upload_dir) / doc_id
        if upload_dir.exists():
            import shutil

            shutil.rmtree(upload_dir, ignore_errors=True)

    async def get_document_status(self, doc_id: str) -> dict[str, Any]:
        """Get processing status for a document."""
        if self.rag:
            try:
                status = await asyncio.to_thread(
                    self.rag.get_document_processing_status, doc_id
                )
                if status:
                    return status
            except Exception:
                pass

        # Check if task is running
        if doc_id in self._processing_tasks:
            task = self._processing_tasks[doc_id]
            if not task.done():
                return {"doc_id": doc_id, "status": "processing"}
            if task.exception():
                return {
                    "doc_id": doc_id,
                    "status": "failed",
                    "error_message": str(task.exception()),
                }

        # Check if files exist
        upload_dir = Path(self.settings.upload_dir) / doc_id
        if upload_dir.exists():
            return {"doc_id": doc_id, "status": "uploaded"}

        raise DocumentNotFoundError(doc_id)

    # --- Query Operations ---

    async def query(self, query_text: str, mode: str = "mix", **kwargs) -> str:
        """Execute a RAG query."""
        return await self.rag.aquery(query_text, mode=mode, **kwargs)

    async def query_stream(self, query_text: str, mode: str = "mix", **kwargs):
        """Execute a streaming RAG query."""
        from lightrag.base import QueryParam

        param = QueryParam(mode=mode, stream=True, **kwargs)
        async for chunk in await self.rag.lightrag.aquery(query_text, param=param):
            yield chunk

    async def query_context_only(self, query_text: str, mode: str = "mix", **kwargs) -> str:
        """Get retrieval context without LLM generation."""
        from lightrag.base import QueryParam

        param = QueryParam(mode=mode, only_need_context=True, **kwargs)
        return await self.rag.lightrag.aquery(query_text, param=param)

    async def query_multimodal(
        self, query_text: str, multimodal_content: list[dict], mode: str = "mix", **kwargs
    ) -> str:
        """Execute a multimodal query."""
        return await self.rag.aquery_with_multimodal(
            query_text, multimodal_content=multimodal_content, mode=mode, **kwargs
        )

    async def query_vlm(self, query_text: str, mode: str = "mix", **kwargs) -> str:
        """Execute a VLM-enhanced query."""
        return await self.rag.aquery_vlm_enhanced(query_text, mode=mode, **kwargs)

    # --- Text Insert ---

    async def insert_text(self, text: str, doc_id: Optional[str] = None) -> str:
        """Insert raw text into the RAG engine."""
        if doc_id is None:
            doc_id = self.generate_doc_id("text_input")
        if self.rag and self.rag.lightrag:
            await self.rag.lightrag.ainsert(text, ids=doc_id)
        return doc_id

    # --- Graph Operations ---

    async def get_graph_stats(self) -> dict[str, Any]:
        """Get knowledge graph statistics."""
        if not self.rag or not self.rag.lightrag:
            return {"node_count": 0, "edge_count": 0, "entity_types": {}}

        kg = self.rag.lightrag.chunk_entity_relation_graph
        nodes = await kg.get_all_nodes()
        edges = await kg.get_all_edges()

        entity_types: dict[str, int] = {}
        for node_id in nodes:
            node_data = await kg.get_node(node_id)
            if node_data:
                et = node_data.get("entity_type", "unknown")
                entity_types[et] = entity_types.get(et, 0) + 1

        return {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "entity_types": entity_types,
        }

    async def get_graph_data(self, max_nodes: int = 1000) -> dict[str, Any]:
        """Get graph nodes and edges."""
        if not self.rag or not self.rag.lightrag:
            return {"nodes": [], "edges": [], "stats": {"node_count": 0, "edge_count": 0}}

        kg = self.rag.lightrag.chunk_entity_relation_graph

        all_nodes = await kg.get_all_nodes()
        node_list = []
        for node_id in list(all_nodes)[:max_nodes]:
            node_data = await kg.get_node(node_id)
            if node_data:
                node_list.append({
                    "id": node_id,
                    "entity_type": node_data.get("entity_type"),
                    "description": node_data.get("description"),
                    "source_id": node_data.get("source_id"),
                })

        all_edges = await kg.get_all_edges()
        edge_list = []
        node_ids = {n["id"] for n in node_list}
        for src, tgt in all_edges:
            if src in node_ids and tgt in node_ids:
                edge_data = await kg.get_edge(src, tgt)
                edge_list.append({
                    "source": src,
                    "target": tgt,
                    "keywords": edge_data.get("keywords") if edge_data else None,
                    "weight": edge_data.get("weight", 1.0) if edge_data else 1.0,
                    "description": edge_data.get("description") if edge_data else None,
                })

        return {
            "nodes": node_list,
            "edges": edge_list,
            "stats": {"node_count": len(all_nodes), "edge_count": len(all_edges)},
        }

    async def get_entity(self, entity_name: str) -> Optional[dict[str, Any]]:
        """Get a single entity and its connections."""
        if not self.rag or not self.rag.lightrag:
            return None

        kg = self.rag.lightrag.chunk_entity_relation_graph
        node_data = await kg.get_node(entity_name)
        if not node_data:
            return None

        # Get connected edges
        all_edges = await kg.get_all_edges()
        neighbors = []
        edges = []
        for src, tgt in all_edges:
            if src == entity_name or tgt == entity_name:
                edge_data = await kg.get_edge(src, tgt)
                edges.append({
                    "source": src,
                    "target": tgt,
                    "keywords": edge_data.get("keywords") if edge_data else None,
                    "weight": edge_data.get("weight", 1.0) if edge_data else 1.0,
                })
                neighbor_id = tgt if src == entity_name else src
                neighbor_data = await kg.get_node(neighbor_id)
                if neighbor_data:
                    neighbors.append({
                        "id": neighbor_id,
                        "entity_type": neighbor_data.get("entity_type"),
                        "description": neighbor_data.get("description"),
                    })

        return {
            "entity": {
                "id": entity_name,
                "entity_type": node_data.get("entity_type"),
                "description": node_data.get("description"),
                "source_id": node_data.get("source_id"),
            },
            "neighbors": neighbors,
            "edges": edges,
        }

    async def entity_exists(self, entity_name: str) -> bool:
        """Check if an entity exists in the graph."""
        if not self.rag or not self.rag.lightrag:
            return False
        kg = self.rag.lightrag.chunk_entity_relation_graph
        return await kg.has_node(entity_name)

    # --- Config / Info ---

    def get_config_info(self) -> dict[str, Any]:
        """Get current configuration info (no secrets)."""
        info = {
            "version": "0.1.0",
            "parser": self.settings.parser,
            "working_dir": self.settings.working_dir,
            "llm_model": self.settings.llm_model,
            "vision_model": self.settings.vision_model,
            "embedding_model": self.settings.embedding_model,
            "embedding_dimensions": self.settings.embedding_dimensions,
            "vector_storage": self.settings.vector_storage,
            "graph_storage": self.settings.graph_storage,
            "kv_storage": self.settings.kv_storage,
            "doc_status_storage": self.settings.doc_status_storage,
        }
        if self.rag and hasattr(self.rag, "doc_parser"):
            parser = self.rag.doc_parser
            if hasattr(parser, "get_routing_info"):
                info["parser_routing"] = parser.get_routing_info()
        return info

    def get_health_info(self) -> dict[str, Any]:
        """Get health check info."""
        components = {
            "rag_engine": {"status": "ok" if self.is_ready else "unavailable"},
        }

        if self.rag and hasattr(self.rag, "doc_parser"):
            parser = self.rag.doc_parser
            components["parser"] = {
                "status": "ok" if parser.check_installation() else "unavailable",
                "type": self.settings.parser,
            }

        return {
            "status": "healthy" if self.is_ready else "unhealthy",
            "version": "0.1.0",
            "uptime_seconds": round(self.uptime_seconds, 1),
            "components": components,
        }

    # --- LLM/Embedding Factory Methods ---

    def _create_llm_func(self):
        """Create the LLM model function for RAGAnything."""
        from lightrag.llm.openai import openai_complete

        return openai_complete

    def _create_vision_func(self):
        """Create the vision model function for RAGAnything."""
        from lightrag.llm.openai import openai_complete_if_cache

        api_key = self.settings.vision_api_key or self.settings.llm_api_key
        base_url = self.settings.vision_api_base or self.settings.llm_api_base
        model = self.settings.vision_model

        async def vision_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            kwargs.pop("model", None)
            kwargs.pop("api_key", None)
            kwargs.pop("base_url", None)
            kwargs.pop("hashing_kv", None)
            return await openai_complete_if_cache(
                model, prompt, system_prompt=system_prompt,
                history_messages=history_messages or [],
                api_key=api_key, base_url=base_url, **kwargs,
            )

        return vision_func

    def _create_embedding_func(self):
        """Create the embedding function for RAGAnything."""
        from functools import partial

        from lightrag.llm.openai import openai_embed
        from lightrag.utils import EmbeddingFunc

        api_key = self.settings.embedding_api_key or self.settings.llm_api_key
        base_url = self.settings.embedding_api_base or self.settings.llm_api_base
        model = self.settings.embedding_model

        return EmbeddingFunc(
            embedding_dim=self.settings.embedding_dimensions,
            max_token_size=self.settings.embedding_max_tokens,
            func=partial(
                openai_embed.func,
                api_key=api_key,
                base_url=base_url,
                model=model,
            ),
        )
