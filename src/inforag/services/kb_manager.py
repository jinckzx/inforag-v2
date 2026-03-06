"""Knowledgebase manager — manages multiple isolated RAGAnything instances.

All metadata is persisted in the relational database via repository layer.
KBInstance objects are cached in memory for RAGAnything runtime access.
"""

import asyncio
import base64
import collections
import json
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from raganything import RAGAnything, RAGAnythingConfig

from inforag.config import Settings
from inforag.db.engine import Database
from inforag.db.repositories import (
    BatchRepository,
    DocumentRepository,
    KnowledgebaseRepository,
    MetadataRepository,
)
from inforag.exceptions import (
    BatchNotFoundError,
    DocumentNotFoundError,
    KnowledgebaseAlreadyExistsError,
    KnowledgebaseNotFoundError,
    UnsupportedFileTypeError,
)
from inforag.parser.hybrid_parser import HybridParser

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp",
    ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
    ".html", ".htm", ".xhtml",
    ".txt", ".md",
}

# Extensions that VLM parser can handle directly (PDF → page images, or raw images)
VLM_PDF_EXTENSIONS = {".pdf"}
VLM_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}
VLM_SUPPORTED_EXTENSIONS = VLM_PDF_EXTENSIONS | VLM_IMAGE_EXTENSIONS

# Extensions where VLM mode falls back to simple parser
VLM_FALLBACK_EXTENSIONS = {".docx", ".pptx", ".xlsx"}

# VLM content extraction prompt
VLM_EXTRACTION_PROMPT = """You are a document content extractor. Extract ALL text and tables from this \
document page image with high fidelity.

Return a JSON object with this exact structure:
{
  "text_content": "Full text exactly as it appears, preserving paragraphs and headings...",
  "tables": [
    {"markdown": "| Col1 | Col2 |\\n|---|---|\\n| val | val |"}
  ]
}

Rules:
- Extract text verbatim — do not summarize or paraphrase
- Preserve paragraph structure and headings
- Convert tables to markdown format
- If the page contains figures or charts, describe them briefly inline: [Figure: ...]
- If the page is blank or unreadable, return {"text_content": "", "tables": []}
- Return ONLY valid JSON, no other text"""

# Max concurrent VLM API calls per extraction job
_VLM_CONCURRENCY = 3

# Parser mode aliases for backward compatibility
_PARSER_MODE_ALIASES: dict[str, str] = {
    "simple": "text",
    "advanced": "external-ocr",
    "hybrid": "external-ocr",
    "auto": "text",
}

# Canonical parser modes (after alias normalization)
_CANONICAL_PARSER_MODES = {"text", "vlm", "auto-vlm", "external-ocr"}

# Auto-VLM extension sets
AUTO_VLM_SUPPORTED_EXTENSIONS = VLM_SUPPORTED_EXTENSIONS  # PDF + images
AUTO_VLM_FALLBACK_EXTENSIONS = VLM_FALLBACK_EXTENSIONS    # .docx/.pptx/.xlsx

# Drawing count threshold for render-mode chart detection
_RENDER_DRAWING_THRESHOLD = 5


def _normalize_parser_mode(mode: str) -> str:
    """Normalize a parser mode string, resolving backward-compat aliases.

    Returns the canonical mode name (text, vlm, auto-vlm, external-ocr).
    """
    return _PARSER_MODE_ALIASES.get(mode, mode)


class KBInstance:
    """Runtime wrapper for a knowledgebase — holds the RAGAnything instance.

    Metadata (name, description, timestamps) lives in the database.
    This object caches only what's needed at runtime.
    """

    def __init__(self, kb_id: str, name: str, description: str, base_dir: Path,
                 created_at: datetime, updated_at: datetime,
                 max_concurrent_processing: int = 5):
        self.kb_id = kb_id
        self.name = name
        self.description = description
        self.base_dir = base_dir
        self.created_at = created_at
        self.updated_at = updated_at
        self.rag: Optional[RAGAnything] = None
        self._initialized = False
        self._processing_tasks: dict[str, asyncio.Task] = {}
        self._processing_semaphore = asyncio.Semaphore(max_concurrent_processing)
        self._graph_stats_cache: Optional[dict] = None
        self._graph_stats_cache_time: float = 0.0

    # Legacy compat property kept for tests
    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "id": self.kb_id,
            "name": self.name,
            "description": self.description,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    @property
    def working_dir(self) -> Path:
        return self.base_dir / "rag_storage"

    @property
    def upload_dir(self) -> Path:
        return self.base_dir / "uploads"

    @property
    def parser_output_dir(self) -> Path:
        return self.base_dir / "parser_output"


class KnowledgebaseManager:
    """Manages multiple knowledgebases, each with an isolated RAGAnything instance.

    Metadata is persisted in the database. RAGAnything instances are cached in memory.
    """

    def __init__(self, settings: Settings, database: Optional[Database] = None):
        self.settings = settings
        self._db = database
        self._kbs: dict[str, KBInstance] = {}
        self._shared_parser: Optional[Any] = None
        self._lock = asyncio.Lock()
        # LRU tracking for loaded KB RAG instances
        self._loaded_order: collections.OrderedDict[str, bool] = collections.OrderedDict()
        # In-memory fallback for when no DB is available (tests, legacy mode).
        # Bounded to prevent unbounded growth in long-running processes.
        self._mem_batches: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._max_mem_batches: int = 1000

    def _create_parser(self) -> HybridParser:
        """Create a HybridParser with the configured mode."""
        mode = _normalize_parser_mode(self.settings.parser)
        # vlm and auto-vlm are handled in kb_manager, not HybridParser;
        # fall back to text parser for the shared parser instance.
        if mode in ("vlm", "auto-vlm"):
            mode = "text"
        return HybridParser(mode=mode)

    def _get_vlm_fallback_parser(self) -> HybridParser:
        """Get a HybridParser in text mode for VLM/auto-vlm fallback on Office docs."""
        return HybridParser(mode="text")

    # --- VLM Parser Methods ---

    @staticmethod
    def _vlm_convert_to_images(file_path: str, output_dir: str) -> list[str]:
        """Convert a PDF to page images or return image file path directly.

        PDF pages are rendered at 200 DPI via PyMuPDF (fitz).
        Image files are returned as-is (already images).

        Returns list of image file paths (as strings).
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext in VLM_IMAGE_EXTENSIONS:
            return [str(path)]

        # PDF → page images via PyMuPDF
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError(
                "VLM parser requires PyMuPDF for PDF processing. "
                "Install with: pip install 'inforag[vlm]'"
            )

        doc = fitz.open(str(path))
        image_paths: list[str] = []
        vlm_dir = Path(output_dir) / "vlm_pages"
        vlm_dir.mkdir(parents=True, exist_ok=True)

        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                # Render at 200 DPI (default is 72, so zoom = 200/72 ≈ 2.78)
                zoom = 200.0 / 72.0
                mat = fitz.Matrix(zoom, zoom)
                pix = page.get_pixmap(matrix=mat)
                img_path = vlm_dir / f"{path.stem}_page_{page_idx}.png"
                pix.save(str(img_path))
                image_paths.append(str(img_path))
        finally:
            doc.close()

        logger.info("VLM: converted %s → %d page images", path.name, len(image_paths))
        return image_paths

    async def _vlm_extract_content(self, image_paths: list[str], kb: KBInstance) -> list[dict]:
        """Extract text and tables from page images using the vision model.

        Calls the configured vision model for each page image, parses JSON responses,
        and returns a standard content_list compatible with RAGAnything's insert_content_list.
        """
        sem = asyncio.Semaphore(_VLM_CONCURRENCY)
        content_list: list[dict] = []
        lock = asyncio.Lock()

        async def _extract_page(idx: int, img_path: str) -> None:
            async with sem:
                result = await self._vlm_call_vision(img_path, kb)
                blocks: list[dict] = []

                text = result.get("text_content", "").strip()
                if text:
                    blocks.append({
                        "type": "text",
                        "text": text,
                        "page_idx": idx,
                    })

                for table in result.get("tables", []):
                    md = table.get("markdown", "").strip()
                    if md:
                        blocks.append({
                            "type": "table",
                            "table_body": md,
                            "table_caption": [],
                            "table_footnote": [],
                            "img_path": "",
                            "page_idx": idx,
                        })

                async with lock:
                    content_list.extend(blocks)

        tasks = [_extract_page(i, p) for i, p in enumerate(image_paths)]
        await asyncio.gather(*tasks)

        # Sort by page index to maintain document order
        content_list.sort(key=lambda b: b.get("page_idx", 0))
        return content_list

    async def _vlm_call_vision(self, image_path: str, kb: KBInstance) -> dict:
        """Call the vision model with a page image and return parsed JSON.

        Constructs OpenAI-format multimodal messages and passes them via the
        ``messages=`` kwarg override in ``openai_complete_if_cache``.
        """
        from lightrag.llm.openai import openai_complete_if_cache

        # Read and base64-encode the image
        img_bytes = await asyncio.to_thread(Path(image_path).read_bytes)
        b64 = base64.b64encode(img_bytes).decode("utf-8")

        # Determine MIME type from extension
        ext = Path(image_path).suffix.lower()
        mime_map = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                    ".bmp": "image/bmp", ".tiff": "image/tiff", ".tif": "image/tiff"}
        mime = mime_map.get(ext, "image/png")

        # Build multimodal messages (OpenAI vision format)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_EXTRACTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ]

        api_key = self.settings.vision_api_key or self.settings.llm_api_key
        base_url = self.settings.vision_api_base or self.settings.llm_api_base
        model = self.settings.vision_model

        # Use the messages= kwarg override (openai_complete_if_cache line 315)
        response = await openai_complete_if_cache(
            model,
            "",  # prompt is unused when messages= is provided
            system_prompt=None,
            history_messages=[],
            api_key=api_key,
            base_url=base_url,
            messages=messages,
        )

        # Parse JSON from model response
        return self._vlm_parse_response(response, image_path)

    @staticmethod
    def _vlm_parse_response(response: str, image_path: str) -> dict:
        """Parse the VLM JSON response, handling common formatting issues."""
        text = response.strip()

        # Strip markdown code fences if present
        if text.startswith("```"):
            # Remove opening fence (```json or ```)
            first_nl = text.index("\n") if "\n" in text else len(text)
            text = text[first_nl + 1:]
            if text.endswith("```"):
                text = text[:-3].strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            logger.warning(
                "VLM response for %s is not valid JSON, treating as raw text",
                Path(image_path).name,
            )
            return {"text_content": response.strip(), "tables": []}

        if not isinstance(parsed, dict):
            return {"text_content": str(parsed), "tables": []}

        return parsed

    # --- Auto-VLM Parser Methods ---

    async def _auto_vlm_process_pdf(
        self, file_path: str, kb: KBInstance, doc_id: str,
    ) -> None:
        """Process a PDF using auto-vlm: text-only pages via pdfplumber, image pages via VLM.

        1. Detect which pages contain images (using configured detection mode).
        2. Extract text-only pages with pdfplumber.
        3. Render image pages to PNG and extract via VLM.
        4. Merge all content blocks sorted by page index.
        5. Insert merged content via RAGAnything.
        """
        detection = self.settings.auto_vlm_detection

        # Detect pages with images
        if detection == "render":
            image_page_indices = await asyncio.to_thread(
                self._detect_image_pages_render, file_path,
            )
        else:
            image_page_indices = await asyncio.to_thread(
                self._detect_image_pages_embedded, file_path,
            )

        # Determine total page count and text-only page indices
        total_pages = await asyncio.to_thread(self._get_pdf_page_count, file_path)
        all_indices = set(range(total_pages))
        text_page_indices = all_indices - image_page_indices

        logger.info(
            "KB %s: auto-vlm detected %d text pages, %d image pages in %s (detection=%s)",
            kb.kb_id, len(text_page_indices), len(image_page_indices),
            Path(file_path).name, detection,
        )

        content_list: list[dict] = []

        # Extract text-only pages with pdfplumber
        if text_page_indices:
            text_content = await asyncio.to_thread(
                self._auto_vlm_extract_text_pages, file_path, text_page_indices,
            )
            content_list.extend(text_content)

        # Render image pages to PNG and extract via VLM
        if image_page_indices:
            rendered_paths = await asyncio.to_thread(
                self._auto_vlm_render_pages, file_path,
                sorted(image_page_indices), str(kb.parser_output_dir),
            )
            # Map rendered images back to original page indices
            vlm_content = await self._vlm_extract_content(rendered_paths, kb)
            # Fix page indices: _vlm_extract_content uses 0-based local index,
            # but we need the original page index.
            sorted_image_pages = sorted(image_page_indices)
            for block in vlm_content:
                local_idx = block.get("page_idx", 0)
                if local_idx < len(sorted_image_pages):
                    block["page_idx"] = sorted_image_pages[local_idx]

            content_list.extend(vlm_content)

        if not content_list:
            raise ValueError(f"auto-vlm extraction returned no content for {file_path}")

        # Sort by page index to maintain document order
        content_list.sort(key=lambda b: b.get("page_idx", 0))

        logger.info(
            "KB %s: auto-vlm extracted %d content blocks from %s",
            kb.kb_id, len(content_list), file_path,
        )
        await kb.rag.insert_content_list(
            content_list=content_list,
            file_path=file_path,
            doc_id=doc_id,
        )

    @staticmethod
    def _get_pdf_page_count(file_path: str) -> int:
        """Get the total number of pages in a PDF."""
        try:
            import fitz
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires PyMuPDF. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )
        doc = fitz.open(file_path)
        count = len(doc)
        doc.close()
        return count

    @staticmethod
    def _detect_image_pages_embedded(file_path: str) -> set[int]:
        """Detect PDF pages containing embedded raster images using pdfplumber.

        Returns a set of zero-based page indices that contain images.
        """
        try:
            import pdfplumber
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires pdfplumber for image detection. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )

        image_pages: set[int] = set()
        with pdfplumber.open(file_path) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                if page.images:
                    image_pages.add(page_idx)

        return image_pages

    @staticmethod
    def _detect_image_pages_render(file_path: str) -> set[int]:
        """Detect PDF pages containing images or complex drawings using PyMuPDF.

        Uses get_images() for raster images and get_drawings() for vector
        graphics (charts, diagrams). A page is flagged if it has any embedded
        images OR more than _RENDER_DRAWING_THRESHOLD vector drawing operations.
        """
        try:
            import fitz
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires PyMuPDF for render-mode detection. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )

        image_pages: set[int] = set()
        doc = fitz.open(file_path)
        try:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                # Check for embedded raster images
                if page.get_images(full=False):
                    image_pages.add(page_idx)
                    continue
                # Check for complex vector drawings (charts, diagrams)
                drawings = page.get_drawings()
                if len(drawings) > _RENDER_DRAWING_THRESHOLD:
                    image_pages.add(page_idx)
        finally:
            doc.close()

        return image_pages

    @staticmethod
    def _auto_vlm_extract_text_pages(
        file_path: str, page_indices: set[int],
    ) -> list[dict]:
        """Extract text and tables from specific PDF pages using pdfplumber.

        Reuses the same extraction logic as SimpleParser: tables are extracted
        first, their bounding boxes are excluded from text extraction to avoid
        duplication, and tables are converted to markdown.
        """
        try:
            import pdfplumber
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires pdfplumber. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )
        from inforag.parser.simple_parser import SimpleParser

        content_list: list[dict] = []

        with pdfplumber.open(file_path) as pdf:
            for page_idx in sorted(page_indices):
                if page_idx >= len(pdf.pages):
                    continue
                page = pdf.pages[page_idx]

                # --- Tables ---
                tables = page.extract_tables() or []
                table_bboxes = []
                if tables:
                    for tbl_obj in page.find_tables():
                        table_bboxes.append(tbl_obj.bbox)

                    for table in tables:
                        md = SimpleParser._table_to_markdown(table)
                        if md:
                            content_list.append({
                                "type": "table",
                                "table_body": md,
                                "table_caption": [],
                                "table_footnote": [],
                                "img_path": "",
                                "page_idx": page_idx,
                            })

                # --- Text (excluding table regions) ---
                if table_bboxes:
                    filtered_page = page
                    for bbox in table_bboxes:
                        filtered_page = filtered_page.filter(
                            lambda obj, b=bbox: not (
                                obj.get("x0", 0) >= b[0] - 1
                                and obj.get("top", 0) >= b[1] - 1
                                and obj.get("x1", 0) <= b[2] + 1
                                and obj.get("bottom", 0) <= b[3] + 1
                            )
                        )
                    text = filtered_page.extract_text()
                else:
                    text = page.extract_text()

                if text and text.strip():
                    content_list.append({
                        "type": "text",
                        "text": text.strip(),
                        "page_idx": page_idx,
                    })

        return content_list

    @staticmethod
    def _auto_vlm_render_pages(
        file_path: str, page_indices: list[int], output_dir: str,
    ) -> list[str]:
        """Render specific PDF pages to PNG images using PyMuPDF.

        Returns list of image file paths in the same order as page_indices.
        """
        try:
            import fitz
        except ImportError:
            raise ImportError(
                "auto-vlm parser requires PyMuPDF. "
                "Install with: pip install 'inforag[auto-vlm]'"
            )

        stem = Path(file_path).stem
        vlm_dir = Path(output_dir) / "vlm_pages"
        vlm_dir.mkdir(parents=True, exist_ok=True)

        doc = fitz.open(file_path)
        image_paths: list[str] = []
        try:
            zoom = 200.0 / 72.0
            mat = fitz.Matrix(zoom, zoom)
            for page_idx in page_indices:
                if page_idx >= len(doc):
                    continue
                page = doc[page_idx]
                pix = page.get_pixmap(matrix=mat)
                img_path = vlm_dir / f"{stem}_page_{page_idx}.png"
                pix.save(str(img_path))
                image_paths.append(str(img_path))
        finally:
            doc.close()

        logger.info(
            "auto-vlm: rendered %d pages from %s",
            len(image_paths), Path(file_path).name,
        )
        return image_paths

    @property
    def kb_storage_dir(self) -> Path:
        return Path(self.settings.kb_storage_dir)

    # --- Session helper ---

    def _get_session(self):
        """Get a new DB session. Caller must use `async with` to manage it."""
        if self._db is None:
            raise RuntimeError("Database not available.")
        return self._db.get_session()

    # --- Initialization ---

    async def initialize(self) -> None:
        """Load existing KBs from database on startup."""
        self.kb_storage_dir.mkdir(parents=True, exist_ok=True)

        if self._db is not None:
            async with self._get_session() as session:
                repo = KnowledgebaseRepository(session)
                rows = await repo.list_all()
                for row in rows:
                    base_dir = self.kb_storage_dir / row.id
                    self._kbs[row.id] = KBInstance(
                        kb_id=row.id,
                        name=row.name,
                        description=row.description,
                        base_dir=base_dir,
                        created_at=row.created_at,
                        updated_at=row.updated_at,
                        max_concurrent_processing=self.settings.max_concurrent_processing,
                    )
                    logger.info("Loaded knowledgebase: %s (%s)", row.name, row.id)

    async def shutdown(self) -> None:
        """Shutdown all KB instances."""
        for kb_id, kb in self._kbs.items():
            # Snapshot task list to avoid dict-mutation during iteration
            tasks = list(kb._processing_tasks.items())
            for task_id, task in tasks:
                if not task.done():
                    task.cancel()
                    logger.info("Cancelled processing task %s in KB %s", task_id, kb_id)
            kb._processing_tasks.clear()
            if kb.rag:
                try:
                    await kb.rag.finalize_storages()
                except Exception as e:
                    logger.warning("Error finalizing KB %s: %s", kb_id, e)
            kb._initialized = False

    # --- ID generation (UUID-based for multi-pod safety) ---

    @staticmethod
    def _generate_id(prefix: str) -> str:
        """Generate a globally unique ID safe for multi-pod deployment."""
        return f"{prefix}-{uuid.uuid4().hex[:12]}"

    def _generate_kb_id(self, name: str) -> str:
        return self._generate_id("kb")

    def _generate_doc_id(self, filename: str) -> str:
        return self._generate_id("doc")

    def _generate_batch_id(self) -> str:
        return self._generate_id("batch")

    def _generate_field_id(self, name: str) -> str:
        return self._generate_id("mf")

    # --- RAG initialization ---

    def _touch_kb(self, kb_id: str) -> None:
        """Mark a KB as recently used (move to end of LRU order)."""
        if kb_id in self._loaded_order:
            self._loaded_order.move_to_end(kb_id)

    async def _evict_lru_kb(self) -> None:
        """Evict the least recently used KB that has no active processing tasks.

        Called before initializing a new KB when at capacity.
        """
        for kb_id in list(self._loaded_order):
            kb = self._kbs.get(kb_id)
            if kb is None:
                self._loaded_order.pop(kb_id, None)
                continue
            # Skip KBs with active processing tasks
            active = [t for t in kb._processing_tasks.values() if not t.done()]
            if active:
                continue
            # Evict this KB's RAG instance
            logger.info("Evicting KB RAG instance: %s (%s)", kb.name, kb_id)
            if kb.rag is not None:
                try:
                    await kb.rag.finalize_storages()
                except Exception:
                    pass
            kb.rag = None
            kb._initialized = False
            kb._graph_stats_cache = None
            self._loaded_order.pop(kb_id, None)
            return

    async def _ensure_rag_initialized(self, kb: KBInstance) -> None:
        """Lazily initialize the RAGAnything instance for a KB."""
        if kb._initialized:
            self._touch_kb(kb.kb_id)
            return

        async with self._lock:
            if kb._initialized:
                self._touch_kb(kb.kb_id)
                return

            # Evict LRU KB if at capacity
            max_loaded = self.settings.max_loaded_kbs
            if max_loaded > 0 and len(self._loaded_order) >= max_loaded:
                await self._evict_lru_kb()

            kb.working_dir.mkdir(parents=True, exist_ok=True)
            kb.upload_dir.mkdir(parents=True, exist_ok=True)
            kb.parser_output_dir.mkdir(parents=True, exist_ok=True)

            llm_func = self._create_llm_func()
            vision_func = self._create_vision_func()
            embed_func = self._create_embedding_func()

            config = RAGAnythingConfig(
                working_dir=str(kb.working_dir),
                parser="docling",
                parser_output_dir=str(kb.parser_output_dir),
            )

            kb.rag = RAGAnything(
                llm_model_func=llm_func,
                vision_model_func=vision_func,
                embedding_func=embed_func,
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

            if self._shared_parser is None:
                self._shared_parser = self._create_parser()
            kb.rag.doc_parser = self._shared_parser

            # Skip RAGAnything's parser installation check — we handle parser
            # availability separately at document processing time.  This lets
            # LightRAG initialize even when no parser is installed (needed for
            # text-only operations like ainsert and aquery).
            kb.rag._parser_installation_checked = True

            result = await kb.rag._ensure_lightrag_initialized()
            if isinstance(result, dict) and not result.get("success", True):
                raise RuntimeError(
                    f"Failed to initialize RAG for KB {kb.kb_id}: {result.get('error', 'unknown')}"
                )
            kb._initialized = True
            self._loaded_order[kb.kb_id] = True
            logger.info("Initialized RAG for KB: %s", kb.kb_id)

    # --- KB CRUD ---

    async def create_kb(self, name: str, description: str = "") -> KBInstance:
        """Create a new knowledgebase."""
        # Check duplicate name — in-memory for speed, DB enforces at repo level too
        for kb in self._kbs.values():
            if kb.name.lower() == name.lower():
                raise KnowledgebaseAlreadyExistsError(name)

        kb_id = self._generate_kb_id(name)
        base_dir = self.kb_storage_dir / kb_id
        base_dir.mkdir(parents=True, exist_ok=True)

        now = datetime.now(timezone.utc)

        # Persist to DB
        if self._db is not None:
            async with self._get_session() as session:
                repo = KnowledgebaseRepository(session)
                await repo.create(id=kb_id, name=name, description=description)
                await session.commit()

        kb = KBInstance(
            kb_id=kb_id, name=name, description=description,
            base_dir=base_dir, created_at=now, updated_at=now,
            max_concurrent_processing=self.settings.max_concurrent_processing,
        )
        self._kbs[kb_id] = kb

        logger.info("Created knowledgebase: %s (%s)", name, kb_id)
        return kb

    def get_kb(self, kb_id: str) -> KBInstance:
        """Get a KB by ID. Raises KnowledgebaseNotFoundError if not found."""
        kb = self._kbs.get(kb_id)
        if kb is None:
            raise KnowledgebaseNotFoundError(kb_id)
        return kb

    def list_kbs(self) -> list[KBInstance]:
        """List all knowledgebases."""
        return list(self._kbs.values())

    async def update_kb(self, kb_id: str, name: Optional[str] = None, description: Optional[str] = None) -> KBInstance:
        """Update KB metadata."""
        kb = self.get_kb(kb_id)

        if name is not None:
            for other in self._kbs.values():
                if other.kb_id != kb_id and other.name.lower() == name.lower():
                    raise KnowledgebaseAlreadyExistsError(name)

        # Persist to DB
        fields: dict[str, Any] = {}
        if name is not None:
            fields["name"] = name
        if description is not None:
            fields["description"] = description

        if self._db is not None and fields:
            async with self._get_session() as session:
                repo = KnowledgebaseRepository(session)
                await repo.update(kb_id, **fields)
                await session.commit()

        # Update in-memory cache
        if name is not None:
            kb.name = name
        if description is not None:
            kb.description = description
        kb.updated_at = datetime.now(timezone.utc)
        return kb

    async def delete_kb(self, kb_id: str) -> None:
        """Delete a KB and all its data."""
        kb = self.get_kb(kb_id)

        # Snapshot task list to avoid dict-mutation during iteration
        tasks = list(kb._processing_tasks.items())
        for task_id, task in tasks:
            if not task.done():
                task.cancel()
        kb._processing_tasks.clear()

        if kb.rag:
            try:
                await kb.rag.finalize_storages()
            except Exception as e:
                logger.warning("Error finalizing KB %s: %s", kb_id, e)

        # Delete from DB (cascade removes documents and batches)
        if self._db is not None:
            async with self._get_session() as session:
                repo = KnowledgebaseRepository(session)
                await repo.delete(kb_id)
                await session.commit()

        del self._kbs[kb_id]
        self._loaded_order.pop(kb_id, None)

        if kb.base_dir.exists():
            shutil.rmtree(kb.base_dir, ignore_errors=True)

        logger.info("Deleted knowledgebase: %s", kb_id)

    # --- KB-scoped Document Operations ---

    async def get_document_count(self, kb: KBInstance) -> int:
        """Count documents in a KB."""
        if self._db is not None:
            async with self._get_session() as session:
                repo = DocumentRepository(session)
                return await repo.count_by_kb(kb.kb_id)

        # Fallback: count from upload dir
        if kb.upload_dir.exists():
            return sum(1 for d in kb.upload_dir.iterdir() if d.is_dir())
        return 0

    async def save_upload(
        self, kb: KBInstance, filename: str, content: bytes,
        batch_id: str | None = None, chunking_mode: str = "general",
    ) -> dict[str, Any]:
        """Save an uploaded file into the KB's upload dir and record in DB."""
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError(ext)

        doc_id = self._generate_doc_id(filename)
        doc_dir = kb.upload_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        file_path = doc_dir / filename
        file_path.write_bytes(content)

        # Persist to DB
        if self._db is not None:
            async with self._get_session() as session:
                repo = DocumentRepository(session)
                await repo.create(
                    id=doc_id,
                    kb_id=kb.kb_id,
                    filename=filename,
                    file_path=str(file_path),
                    content_type=None,
                    size_bytes=len(content),
                    batch_id=batch_id,
                    chunking_mode=chunking_mode,
                )
                await session.commit()

        return {
            "id": doc_id,
            "filename": filename,
            "file_path": str(file_path),
            "size_bytes": len(content),
            "ext": ext,
            "created_at": datetime.now(timezone.utc),
        }

    async def process_document(self, kb: KBInstance, doc_id: str, file_path: str, parse_method: str = "auto") -> None:
        """Process a document in the KB (background task body).

        Uses our HybridParser for parsing, then feeds the pre-parsed
        content into RAGAnything via ``insert_content_list``.  This
        bypasses RAGAnything's hardcoded DoclingParser/MineruParser
        selection in its own ``parse_document`` method.

        A per-KB semaphore limits how many documents process concurrently.
        Tasks are created immediately for tracking but block here until
        a slot is available.
        """
        async with kb._processing_semaphore:
            await self._ensure_rag_initialized(kb)

            # Atomically claim the document for processing (distributed lock).
            # If another pod already claimed it, skip processing silently.
            if self._db is not None:
                async with self._get_session() as session:
                    repo = DocumentRepository(session)
                    rows_updated = await repo.claim_for_processing(doc_id, expected_status="uploaded")
                    await session.commit()
                if rows_updated == 0:
                    logger.info(
                        "KB %s: document %s already claimed by another worker, skipping",
                        kb.kb_id, doc_id,
                    )
                    kb._processing_tasks.pop(doc_id, None)
                    return

            try:
                logger.info("KB %s: processing document %s", kb.kb_id, doc_id)

                ext = Path(file_path).suffix.lower()
                parser_mode = _normalize_parser_mode(self.settings.parser)

                # Plain text / markdown / CSV — read directly, skip heavy parser.
                if ext in (".txt", ".md", ".csv"):
                    text = await asyncio.to_thread(Path(file_path).read_text, "utf-8")
                    if not text.strip():
                        raise ValueError(f"Empty file: {file_path}")
                    logger.info(
                        "KB %s: direct text insert for %s (%d chars)",
                        kb.kb_id, file_path, len(text),
                    )
                    await kb.rag.lightrag.ainsert(text, ids=doc_id)

                elif parser_mode == "vlm" and ext in VLM_SUPPORTED_EXTENSIONS:
                    # VLM path: convert pages to images, extract text via vision model,
                    # then feed extracted text/tables through LightRAG's full pipeline.
                    image_paths = await asyncio.to_thread(
                        self._vlm_convert_to_images, file_path, str(kb.parser_output_dir),
                    )
                    content_list = await self._vlm_extract_content(image_paths, kb)

                    if not content_list:
                        raise ValueError(f"VLM extraction returned no content for {file_path}")

                    logger.info(
                        "KB %s: VLM extracted %d content blocks from %s",
                        kb.kb_id, len(content_list), file_path,
                    )
                    await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                    )

                elif parser_mode == "vlm" and ext in VLM_FALLBACK_EXTENSIONS:
                    # VLM mode can't handle Office docs directly — fall back to text parser.
                    logger.info(
                        "KB %s: VLM mode falling back to text parser for %s",
                        kb.kb_id, file_path,
                    )
                    fallback_parser = self._get_vlm_fallback_parser()
                    content_list = await asyncio.to_thread(
                        fallback_parser.parse_document,
                        file_path,
                        "text",
                        str(kb.parser_output_dir),
                    )
                    if not content_list:
                        raise ValueError(f"Fallback parsing returned no content for {file_path}")
                    await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                    )

                elif parser_mode == "vlm":
                    # VLM mode with unsupported extension
                    raise UnsupportedFileTypeError(
                        f"VLM parser does not support '{ext}' files. "
                        f"Supported: PDF, images ({', '.join(sorted(VLM_IMAGE_EXTENSIONS))}), "
                        f"and Office docs ({', '.join(sorted(VLM_FALLBACK_EXTENSIONS))}) via text parser fallback. "
                        f"For .doc/.html files, use PARSER=external-ocr with PaddleOCR/Docling."
                    )

                elif parser_mode == "auto-vlm" and ext in VLM_PDF_EXTENSIONS:
                    # Auto-VLM: per-page hybrid routing for PDFs.
                    await self._auto_vlm_process_pdf(file_path, kb, doc_id)

                elif parser_mode == "auto-vlm" and ext in VLM_IMAGE_EXTENSIONS:
                    # Auto-VLM + image: route directly to VLM (same as vlm mode).
                    image_paths = [file_path]
                    content_list = await self._vlm_extract_content(image_paths, kb)
                    if not content_list:
                        raise ValueError(f"VLM extraction returned no content for {file_path}")
                    logger.info(
                        "KB %s: auto-vlm VLM extracted %d blocks from image %s",
                        kb.kb_id, len(content_list), file_path,
                    )
                    await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                    )

                elif parser_mode == "auto-vlm" and ext in AUTO_VLM_FALLBACK_EXTENSIONS:
                    # Auto-VLM + Office doc: fall back to text parser.
                    logger.info(
                        "KB %s: auto-vlm falling back to text parser for %s",
                        kb.kb_id, file_path,
                    )
                    fallback_parser = self._get_vlm_fallback_parser()
                    content_list = await asyncio.to_thread(
                        fallback_parser.parse_document,
                        file_path,
                        "text",
                        str(kb.parser_output_dir),
                    )
                    if not content_list:
                        raise ValueError(f"Fallback parsing returned no content for {file_path}")
                    await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                    )

                elif parser_mode == "auto-vlm":
                    # Auto-VLM with unsupported extension
                    raise UnsupportedFileTypeError(
                        f"auto-vlm parser does not support '{ext}' files. "
                        f"Supported: PDF, images ({', '.join(sorted(VLM_IMAGE_EXTENSIONS))}), "
                        f"and Office docs ({', '.join(sorted(AUTO_VLM_FALLBACK_EXTENSIONS))}) via text parser fallback. "
                        f"For .doc/.html files, use PARSER=external-ocr with PaddleOCR/Docling."
                    )

                else:
                    # text / external-ocr: Parse with HybridParser (runs in a thread
                    # because PaddleOCR / Docling parsing is CPU-heavy).
                    if self._shared_parser is None:
                        self._shared_parser = self._create_parser()
                    content_list = await asyncio.to_thread(
                        self._shared_parser.parse_document,
                        file_path,
                        parse_method,
                        str(kb.parser_output_dir),
                    )

                    if not content_list:
                        raise ValueError(f"Parsing returned no content for {file_path}")

                    logger.info(
                        "KB %s: parsed %d content blocks from %s",
                        kb.kb_id, len(content_list), file_path,
                    )

                    # Insert pre-parsed content into RAGAnything.
                    await kb.rag.insert_content_list(
                        content_list=content_list,
                        file_path=file_path,
                        doc_id=doc_id,
                    )

                logger.info("KB %s: document %s processed", kb.kb_id, doc_id)

                # Invalidate graph stats cache after new content insertion
                kb._graph_stats_cache = None

                # Update status to ready in DB
                if self._db is not None:
                    async with self._get_session() as session:
                        repo = DocumentRepository(session)
                        await repo.update_status(doc_id, "ready")
                        await session.commit()
            except Exception as e:
                logger.error("KB %s: document %s failed: %s", kb.kb_id, doc_id, e)
                # Update status to failed in DB
                if self._db is not None:
                    async with self._get_session() as session:
                        repo = DocumentRepository(session)
                        await repo.update_status(doc_id, "failed", error_message=str(e))
                        await session.commit()
                raise
            finally:
                kb._processing_tasks.pop(doc_id, None)

    def start_processing(self, kb: KBInstance, doc_id: str, file_path: str, parse_method: str = "auto") -> None:
        """Fire-and-forget document processing."""
        if doc_id in kb._processing_tasks:
            task = kb._processing_tasks[doc_id]
            if not task.done():
                from inforag.exceptions import DocumentAlreadyProcessingError
                raise DocumentAlreadyProcessingError(doc_id)

        task = asyncio.create_task(self.process_document(kb, doc_id, file_path, parse_method))
        kb._processing_tasks[doc_id] = task

    async def get_document_status(self, kb: KBInstance, doc_id: str) -> dict[str, Any]:
        """Get processing status for a document in the KB."""
        # Check DB first
        if self._db is not None:
            async with self._get_session() as session:
                repo = DocumentRepository(session)
                row = await repo.get_by_kb_and_id(kb.kb_id, doc_id)
                if row is not None:
                    return {
                        "doc_id": row.id,
                        "status": row.status,
                        "content_length": row.content_length,
                        "chunks_count": row.chunks_count,
                        "error_message": row.error_message,
                    }

        # Fallback: check in-memory processing tasks
        if doc_id in kb._processing_tasks:
            task = kb._processing_tasks[doc_id]
            if not task.done():
                return {"doc_id": doc_id, "status": "processing"}
            if task.exception():
                return {"doc_id": doc_id, "status": "failed", "error_message": str(task.exception())}

        # Fallback: check upload directory
        doc_dir = kb.upload_dir / doc_id
        if doc_dir.exists():
            return {"doc_id": doc_id, "status": "uploaded"}

        raise DocumentNotFoundError(doc_id)

    async def list_documents(
        self,
        kb: KBInstance,
        status: str | None = None,
        enabled: bool | None = None,
        search: str | None = None,
        sort_by: str = "created_at",
        sort_order: str = "desc",
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """List documents in a KB with filtering, search, sorting, and pagination.

        Returns (documents, total_count).
        """
        # Use DB if available
        if self._db is not None:
            async with self._get_session() as session:
                repo = DocumentRepository(session)
                rows, total = await repo.list_by_kb(
                    kb.kb_id,
                    status=status,
                    enabled=enabled,
                    search=search,
                    sort_by=sort_by,
                    sort_order=sort_order,
                    page=page,
                    page_size=page_size,
                )
                documents = [
                    {
                        "id": row.id,
                        "filename": row.filename,
                        "status": row.status,
                        "content_type": row.content_type,
                        "size_bytes": row.size_bytes,
                        "content_length": row.content_length,
                        "chunks_count": row.chunks_count,
                        "word_count": row.word_count,
                        "retrieval_count": row.retrieval_count,
                        "enabled": row.enabled,
                        "chunking_mode": row.chunking_mode,
                        "parser": row.parser,
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                    }
                    for row in rows
                ]
                return documents, total

        # Fallback: LightRAG doc_status (no search/sort/enabled support)
        documents: list[dict[str, Any]] = []
        if kb._initialized and kb.rag and kb.rag.lightrag:
            try:
                doc_status_store = kb.rag.lightrag.doc_status
                all_docs = await doc_status_store.get_all()
                for doc_id, doc_data in all_docs.items():
                    documents.append({
                        "id": doc_id,
                        "filename": doc_data.get("file_path", doc_id),
                        "status": doc_data.get("status", "unknown"),
                        "content_length": doc_data.get("content_length"),
                        "chunks_count": doc_data.get("chunks_count"),
                        "created_at": doc_data.get("created_at"),
                        "updated_at": doc_data.get("updated_at"),
                    })
                return documents, len(documents)
            except Exception:
                pass

        # Fallback: scan upload dir
        if kb.upload_dir.exists():
            for doc_dir in kb.upload_dir.iterdir():
                if doc_dir.is_dir():
                    files = list(doc_dir.iterdir())
                    filename = files[0].name if files else doc_dir.name
                    documents.append({
                        "id": doc_dir.name,
                        "filename": filename,
                        "status": "uploaded",
                    })
        return documents, len(documents)

    async def update_document(self, kb: KBInstance, doc_id: str, **fields) -> dict[str, Any]:
        """Update document metadata (e.g. enabled, chunking_mode)."""
        if self._db is not None:
            async with self._get_session() as session:
                repo = DocumentRepository(session)
                row = await repo.get_by_kb_and_id(kb.kb_id, doc_id)
                if row is None:
                    raise DocumentNotFoundError(doc_id)
                updated = await repo.update(doc_id, **fields)
                await session.commit()
                return {
                    "id": updated.id,
                    "filename": updated.filename,
                    "status": updated.status,
                    "enabled": updated.enabled,
                    "chunking_mode": updated.chunking_mode,
                    "word_count": updated.word_count,
                    "retrieval_count": updated.retrieval_count,
                    "updated_at": updated.updated_at.isoformat() if updated.updated_at else None,
                }
        raise DocumentNotFoundError(doc_id)

    async def bulk_document_action(
        self, kb: KBInstance, doc_ids: list[str], action: str,
    ) -> dict[str, Any]:
        """Perform a bulk action (enable/disable/delete) on documents."""
        if self._db is None:
            return {"action": action, "affected_count": 0, "document_ids": []}

        async with self._get_session() as session:
            repo = DocumentRepository(session)
            if action == "enable":
                count = await repo.bulk_update_enabled(kb.kb_id, doc_ids, True)
            elif action == "disable":
                count = await repo.bulk_update_enabled(kb.kb_id, doc_ids, False)
            elif action == "delete":
                count = await repo.bulk_delete(kb.kb_id, doc_ids)
            else:
                raise ValueError(f"Invalid action: {action}")
            await session.commit()

        return {
            "action": action,
            "affected_count": count,
            "document_ids": doc_ids[:count] if count < len(doc_ids) else doc_ids,
        }

    async def get_kb_stats(self, kb: KBInstance) -> dict[str, Any]:
        """Get aggregate statistics for a KB's documents."""
        if self._db is not None:
            async with self._get_session() as session:
                repo = DocumentRepository(session)
                return await repo.get_kb_stats(kb.kb_id)
        # Fallback
        return {
            "total_documents": 0,
            "total_words": 0,
            "status_counts": {},
            "enabled_count": 0,
            "disabled_count": 0,
        }

    # --- Metadata Field & Document Metadata Operations ---

    async def create_metadata_field(
        self, kb: KBInstance, name: str, field_type: str
    ) -> dict[str, Any]:
        """Create a custom metadata field for this KB."""
        if self._db is None:
            raise RuntimeError("Database not available.")

        async with self._get_session() as session:
            repo = MetadataRepository(session)
            # Check for duplicate name
            existing = await repo.get_field_by_kb_and_name(kb.kb_id, name)
            if existing is not None:
                from inforag.exceptions import MetadataFieldAlreadyExistsError
                raise MetadataFieldAlreadyExistsError(name)

            field_id = self._generate_field_id(name)
            row = await repo.create_field(
                id=field_id, kb_id=kb.kb_id, name=name, field_type=field_type
            )
            await session.commit()
            return {
                "id": row.id,
                "name": row.name,
                "field_type": row.field_type,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }

    async def list_metadata_fields(self, kb: KBInstance) -> list[dict[str, Any]]:
        """List all metadata fields defined for a KB."""
        if self._db is None:
            return []

        async with self._get_session() as session:
            repo = MetadataRepository(session)
            rows = await repo.list_fields(kb.kb_id)
            return [
                {
                    "id": row.id,
                    "name": row.name,
                    "field_type": row.field_type,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]

    async def update_metadata_field(
        self, kb: KBInstance, field_id: str, name: str
    ) -> dict[str, Any]:
        """Rename a metadata field."""
        if self._db is None:
            raise RuntimeError("Database not available.")

        async with self._get_session() as session:
            repo = MetadataRepository(session)
            row = await repo.get_field(field_id)
            if row is None or row.kb_id != kb.kb_id:
                from inforag.exceptions import MetadataFieldNotFoundError
                raise MetadataFieldNotFoundError(field_id)

            # Check duplicate name
            existing = await repo.get_field_by_kb_and_name(kb.kb_id, name)
            if existing is not None and existing.id != field_id:
                from inforag.exceptions import MetadataFieldAlreadyExistsError
                raise MetadataFieldAlreadyExistsError(name)

            updated = await repo.update_field(field_id, name)
            await session.commit()
            return {
                "id": updated.id,
                "name": updated.name,
                "field_type": updated.field_type,
                "created_at": updated.created_at.isoformat() if updated.created_at else None,
            }

    async def delete_metadata_field(self, kb: KBInstance, field_id: str) -> None:
        """Delete a metadata field and all its values."""
        if self._db is None:
            raise RuntimeError("Database not available.")

        async with self._get_session() as session:
            repo = MetadataRepository(session)
            row = await repo.get_field(field_id)
            if row is None or row.kb_id != kb.kb_id:
                from inforag.exceptions import MetadataFieldNotFoundError
                raise MetadataFieldNotFoundError(field_id)

            await repo.delete_field(field_id)
            await session.commit()

    async def set_document_metadata(
        self, kb: KBInstance, doc_id: str, metadata_list: list[dict]
    ) -> dict[str, Any]:
        """Set metadata values on a document."""
        if self._db is None:
            raise RuntimeError("Database not available.")

        async with self._get_session() as session:
            doc_repo = DocumentRepository(session)
            doc = await doc_repo.get_by_kb_and_id(kb.kb_id, doc_id)
            if doc is None:
                raise DocumentNotFoundError(doc_id)

            meta_repo = MetadataRepository(session)
            set_count = 0
            for item in metadata_list:
                field = await meta_repo.get_field(item["field_id"])
                if field is None or field.kb_id != kb.kb_id:
                    continue
                await meta_repo.set_document_metadata(
                    doc_id=doc_id,
                    field_id=item["field_id"],
                    value=item["value"],
                    field_type=field.field_type,
                )
                set_count += 1
            await session.commit()

        return {"doc_id": doc_id, "fields_set": set_count}

    async def get_document_metadata(
        self, kb: KBInstance, doc_id: str
    ) -> dict[str, Any]:
        """Get all metadata values for a document."""
        if self._db is None:
            return {"doc_id": doc_id, "metadata": []}

        async with self._get_session() as session:
            doc_repo = DocumentRepository(session)
            doc = await doc_repo.get_by_kb_and_id(kb.kb_id, doc_id)
            if doc is None:
                raise DocumentNotFoundError(doc_id)

            meta_repo = MetadataRepository(session)
            # Single joined query instead of N+1
            rows_with_fields = await meta_repo.get_document_metadata_with_fields(doc_id)

            metadata = []
            for row, field in rows_with_fields:
                if field.field_type == "number":
                    value = row.value_number
                elif field.field_type == "date":
                    value = row.value_date.isoformat() if row.value_date else None
                else:
                    value = row.value_text
                metadata.append({
                    "field_id": field.id,
                    "field_name": field.name,
                    "field_type": field.field_type,
                    "value": value,
                })

        return {"doc_id": doc_id, "metadata": metadata}

    async def batch_set_metadata(
        self, kb: KBInstance, doc_ids: list[str], metadata_list: list[dict]
    ) -> dict[str, Any]:
        """Set metadata across multiple documents."""
        if self._db is None:
            return {"affected_documents": 0, "fields_set": 0}

        async with self._get_session() as session:
            meta_repo = MetadataRepository(session)
            doc_repo = DocumentRepository(session)

            # Prefetch all referenced fields in one query
            field_ids = [item["field_id"] for item in metadata_list]
            fields_map = await meta_repo.get_fields_by_ids(field_ids)

            # Validate all doc_ids exist in this KB in one query
            valid_doc_ids = await doc_repo.get_existing_ids_in_kb(kb.kb_id, doc_ids)

            affected_docs = set()
            fields_set = 0

            for item in metadata_list:
                field = fields_map.get(item["field_id"])
                if field is None or field.kb_id != kb.kb_id:
                    continue
                for doc_id in doc_ids:
                    if doc_id not in valid_doc_ids:
                        continue
                    await meta_repo.set_document_metadata(
                        doc_id=doc_id,
                        field_id=item["field_id"],
                        value=item["value"],
                        field_type=field.field_type,
                    )
                    affected_docs.add(doc_id)
                    fields_set += 1
            await session.commit()

        return {"affected_documents": len(affected_docs), "fields_set": fields_set}

    async def filter_documents_by_metadata(
        self, kb: KBInstance, filters: list[dict]
    ) -> list[str]:
        """Filter document IDs by metadata conditions."""
        if self._db is None:
            return []

        async with self._get_session() as session:
            meta_repo = MetadataRepository(session)
            # Prefetch all referenced fields in one query
            field_ids = [f["field_id"] for f in filters]
            fields_map = await meta_repo.get_fields_by_ids(field_ids)

            resolved = []
            for f in filters:
                field = fields_map.get(f["field_id"])
                if field is None:
                    continue
                resolved.append({
                    "field_id": f["field_id"],
                    "operator": f.get("operator", "eq"),
                    "value": f["value"],
                    "field_type": field.field_type,
                })
            return await meta_repo.filter_doc_ids_by_metadata(kb.kb_id, resolved)

    async def delete_document(self, kb: KBInstance, doc_id: str) -> None:
        """Delete a document from the KB."""
        if doc_id in kb._processing_tasks:
            task = kb._processing_tasks.pop(doc_id)
            if not task.done():
                task.cancel()

        if kb._initialized and kb.rag and kb.rag.lightrag:
            try:
                await kb.rag.lightrag.adelete_by_doc(doc_id)
            except Exception as e:
                logger.warning("Error deleting doc %s from KB %s: %s", doc_id, kb.kb_id, e)

        # Delete from DB
        if self._db is not None:
            async with self._get_session() as session:
                repo = DocumentRepository(session)
                await repo.delete(doc_id)
                await session.commit()

        doc_dir = kb.upload_dir / doc_id
        if doc_dir.exists():
            shutil.rmtree(doc_dir, ignore_errors=True)

    async def insert_text(self, kb: KBInstance, text: str) -> str:
        """Insert raw text into the KB."""
        await self._ensure_rag_initialized(kb)
        doc_id = self._generate_doc_id("text_input")
        await kb.rag.lightrag.ainsert(text, ids=doc_id)

        # Record in DB
        if self._db is not None:
            async with self._get_session() as session:
                repo = DocumentRepository(session)
                await repo.create(
                    id=doc_id,
                    kb_id=kb.kb_id,
                    filename="text_input",
                    status="ready",
                    size_bytes=len(text.encode("utf-8")),
                    word_count=len(text.split()),
                )
                await session.commit()

        return doc_id

    # --- Batch Operations ---

    async def create_batch_upload(
        self, kb: KBInstance, files: list[tuple[str, bytes]]
    ) -> dict[str, Any]:
        """Upload multiple files as a batch."""
        batch_id = self._generate_batch_id()
        now = datetime.now(timezone.utc)

        # Persist batch to DB
        if self._db is not None:
            async with self._get_session() as session:
                batch_repo = BatchRepository(session)
                await batch_repo.create(id=batch_id, kb_id=kb.kb_id)
                await session.commit()

        uploaded = []
        failed = []

        for filename, content in files:
            try:
                doc_info = await self.save_upload(kb, filename, content, batch_id=batch_id)
                uploaded.append({
                    "doc_id": doc_info["id"],
                    "filename": doc_info["filename"],
                    "status": "uploaded",
                    "size_bytes": doc_info["size_bytes"],
                })
            except Exception as e:
                failed.append({"filename": filename, "error": str(e)})
                # Record failure in DB
                if self._db is not None:
                    async with self._get_session() as session:
                        batch_repo = BatchRepository(session)
                        await batch_repo.add_failure(batch_id, filename, str(e))
                        await session.commit()

        batch = {
            "batch_id": batch_id,
            "kb_id": kb.kb_id,
            "documents": uploaded,
            "failed_uploads": failed,
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }

        # In-memory fallback (bounded — evict oldest when full)
        if self._db is None:
            self._mem_batches[batch_id] = batch
            while len(self._mem_batches) > self._max_mem_batches:
                self._mem_batches.popitem(last=False)

        logger.info(
            "KB %s: batch %s created with %d docs (%d failed)",
            kb.kb_id, batch_id, len(uploaded), len(failed),
        )
        return batch

    def get_batch(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        """Get batch metadata (sync, in-memory only). Raises BatchNotFoundError."""
        batch = self._mem_batches.get(batch_id)
        if batch is not None and batch["kb_id"] == kb.kb_id:
            return batch
        raise BatchNotFoundError(batch_id)

    async def get_batch_async(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        """Get batch metadata from DB, falling back to in-memory."""
        if self._db is not None:
            async with self._get_session() as session:
                batch_repo = BatchRepository(session)
                row = await batch_repo.get_by_kb_and_id(kb.kb_id, batch_id)
                if row is not None:
                    doc_repo = DocumentRepository(session)
                    docs = await doc_repo.list_by_batch(batch_id)
                    failures = await batch_repo.get_failures(batch_id)
                    return {
                        "batch_id": row.id,
                        "kb_id": row.kb_id,
                        "documents": [
                            {
                                "doc_id": d.id,
                                "filename": d.filename,
                                "status": d.status,
                                "size_bytes": d.size_bytes,
                                "error_message": d.error_message,
                            }
                            for d in docs
                        ],
                        "failed_uploads": [
                            {"filename": f.filename, "error": f.error}
                            for f in failures
                        ],
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                    }

        # In-memory fallback
        batch = self._mem_batches.get(batch_id)
        if batch is not None and batch["kb_id"] == kb.kb_id:
            return batch

        raise BatchNotFoundError(batch_id)

    async def list_batches(self, kb: KBInstance) -> list[dict[str, Any]]:
        """List all batches for a KB."""
        if self._db is not None:
            async with self._get_session() as session:
                batch_repo = BatchRepository(session)
                rows, _ = await batch_repo.list_by_kb(kb.kb_id, page=1, page_size=10000)
                return [
                    {
                        "batch_id": row.id,
                        "kb_id": row.kb_id,
                        "status": row.status,
                        "created_at": row.created_at.isoformat() if row.created_at else None,
                        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
                    }
                    for row in rows
                ]

        # In-memory fallback
        return [b for b in self._mem_batches.values() if b["kb_id"] == kb.kb_id]

    async def process_batch(self, kb: KBInstance, batch_id: str, parse_method: str = "auto") -> dict[str, Any]:
        """Start processing all documents in a batch."""
        batch = await self.get_batch_async(kb, batch_id)

        started = 0
        for doc in batch["documents"]:
            doc_id = doc["doc_id"]
            doc_dir = kb.upload_dir / doc_id
            if not doc_dir.exists():
                doc["status"] = "failed"
                doc["error_message"] = "Upload directory not found"
                if self._db is not None:
                    async with self._get_session() as session:
                        repo = DocumentRepository(session)
                        await repo.update_status(doc_id, "failed", error_message="Upload directory not found")
                        await session.commit()
                continue

            files = list(doc_dir.iterdir())
            if not files:
                doc["status"] = "failed"
                doc["error_message"] = "No file found in upload directory"
                if self._db is not None:
                    async with self._get_session() as session:
                        repo = DocumentRepository(session)
                        await repo.update_status(doc_id, "failed", error_message="No file found in upload directory")
                        await session.commit()
                continue

            try:
                self.start_processing(kb, doc_id, str(files[0]), parse_method=parse_method)
                doc["status"] = "processing"
                started += 1
            except Exception as e:
                doc["status"] = "failed"
                doc["error_message"] = str(e)

        # Update batch status
        if self._db is not None:
            async with self._get_session() as session:
                batch_repo = BatchRepository(session)
                await batch_repo.update_status(batch_id, "processing")
                await session.commit()

        batch["updated_at"] = datetime.now(timezone.utc).isoformat()

        logger.info(
            "KB %s: batch %s started processing %d/%d docs",
            kb.kb_id, batch_id, started, len(batch["documents"]),
        )
        return batch

    async def get_batch_status(self, kb: KBInstance, batch_id: str) -> dict[str, Any]:
        """Get aggregated batch status with per-document progress."""
        batch = await self.get_batch_async(kb, batch_id)
        total = len(batch["documents"])
        counts = {"uploaded": 0, "processing": 0, "completed": 0, "failed": 0}

        for doc in batch["documents"]:
            doc_id = doc["doc_id"]
            try:
                status_info = await self.get_document_status(kb, doc_id)
                raw_status = status_info.get("status", "unknown")
                if raw_status in ("ready", "processed"):
                    doc["status"] = "completed"
                elif raw_status in ("handling", "processing"):
                    doc["status"] = "processing"
                elif raw_status == "failed":
                    doc["status"] = "failed"
                    doc["error_message"] = status_info.get("error_message")
                else:
                    doc["status"] = raw_status
            except DocumentNotFoundError:
                doc["status"] = "failed"
                doc["error_message"] = "Document not found"
            except Exception as e:
                doc["status"] = "failed"
                doc["error_message"] = str(e)

            bucket = doc["status"] if doc["status"] in counts else "uploaded"
            counts[bucket] = counts.get(bucket, 0) + 1

        if counts["failed"] == total:
            overall = "failed"
        elif counts["completed"] == total:
            overall = "completed"
        elif counts["completed"] > 0 and counts["processing"] == 0 and counts["uploaded"] == 0:
            overall = "partial_failure" if counts["failed"] > 0 else "completed"
        elif counts["processing"] > 0 or counts["completed"] > 0:
            overall = "processing"
        else:
            overall = "uploaded"

        progress = (counts["completed"] / total * 100) if total > 0 else 0.0

        return {
            "batch_id": batch_id,
            "kb_id": kb.kb_id,
            "status": overall,
            "total": total,
            "uploaded": counts["uploaded"],
            "processing": counts["processing"],
            "completed": counts["completed"],
            "failed": counts["failed"],
            "progress_percent": round(progress, 1),
            "documents": batch["documents"],
            "created_at": batch["created_at"],
            "updated_at": batch.get("updated_at"),
        }

    # --- KB-scoped Query Operations ---

    async def _apply_metadata_filters(
        self, kb: KBInstance, filters: list[dict] | None,
    ) -> tuple[list[str] | None, dict]:
        """Resolve metadata filters to allowed doc IDs.

        Returns (allowed_ids_or_None, filter_metadata_dict).
        ``None`` means no restriction (no filters supplied).
        """
        if not filters:
            return None, {}
        allowed = await self.filter_documents_by_metadata(kb, filters)
        meta = {
            "metadata_filters_applied": len(filters),
            "matching_documents": len(allowed),
        }
        return allowed, meta

    def _inject_doc_id_constraint(
        self, kwargs: dict, allowed_doc_ids: list[str] | None,
    ) -> dict:
        """Add a system-prompt constraint limiting LLM to specific doc IDs."""
        if allowed_doc_ids is None:
            return kwargs
        existing = kwargs.get("system_prompt", "") or ""
        constraint = (
            "\n\nIMPORTANT: Only use information from documents with these IDs: "
            + ", ".join(allowed_doc_ids)
            + ". Ignore information from any other documents."
        )
        kwargs["system_prompt"] = (existing + constraint).strip()
        return kwargs

    async def query(
        self, kb: KBInstance, query_text: str, mode: str = "mix",
        metadata_filters: list[dict] | None = None, **kwargs,
    ) -> dict:
        await self._ensure_rag_initialized(kb)
        allowed_ids, filter_meta = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            return {"response": "No documents match the specified metadata filters.", "filter_metadata": filter_meta}

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        # Disable VLM enhanced for standard text queries (VLM has its own endpoint)
        kwargs.setdefault("vlm_enhanced", False)
        result = await kb.rag.aquery(query_text, mode=mode, **kwargs)
        return {"response": result or "", "filter_metadata": filter_meta}

    async def query_stream(
        self, kb: KBInstance, query_text: str, mode: str = "mix",
        metadata_filters: list[dict] | None = None, **kwargs,
    ):
        await self._ensure_rag_initialized(kb)
        allowed_ids, _ = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            yield "No documents match the specified metadata filters."
            return

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        from lightrag.base import QueryParam
        param = QueryParam(mode=mode, stream=True, **kwargs)
        async for chunk in await kb.rag.lightrag.aquery(query_text, param=param):
            yield chunk

    async def query_context_only(
        self, kb: KBInstance, query_text: str, mode: str = "mix",
        metadata_filters: list[dict] | None = None, **kwargs,
    ) -> dict:
        await self._ensure_rag_initialized(kb)
        allowed_ids, filter_meta = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            return {"context": "", "filter_metadata": filter_meta}

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        from lightrag.base import QueryParam
        param = QueryParam(mode=mode, only_need_context=True, **kwargs)
        result = await kb.rag.lightrag.aquery(query_text, param=param)
        return {"context": result, "filter_metadata": filter_meta}

    async def query_multimodal(
        self, kb: KBInstance, query_text: str, multimodal_content: list[dict],
        mode: str = "mix", metadata_filters: list[dict] | None = None, **kwargs,
    ) -> dict:
        await self._ensure_rag_initialized(kb)
        allowed_ids, filter_meta = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            return {"response": "No documents match the specified metadata filters.", "filter_metadata": filter_meta}

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        result = await kb.rag.aquery_with_multimodal(
            query_text, multimodal_content=multimodal_content, mode=mode, **kwargs,
        )
        return {"response": result, "filter_metadata": filter_meta}

    async def query_vlm(
        self, kb: KBInstance, query_text: str, mode: str = "mix",
        metadata_filters: list[dict] | None = None, **kwargs,
    ) -> dict:
        """Execute a VLM-enhanced query against a KB."""
        await self._ensure_rag_initialized(kb)
        allowed_ids, filter_meta = await self._apply_metadata_filters(kb, metadata_filters)

        if allowed_ids is not None and len(allowed_ids) == 0:
            return {"response": "No documents match the specified metadata filters.", "filter_metadata": filter_meta}

        kwargs = self._inject_doc_id_constraint(kwargs, allowed_ids)
        result = await kb.rag.aquery_vlm_enhanced(query_text, mode=mode, **kwargs)
        return {"response": result, "filter_metadata": filter_meta}

    # --- KB-scoped Graph Operations ---

    async def get_graph_stats(self, kb: KBInstance) -> dict[str, Any]:
        """Get knowledge graph statistics for a KB (cached for 60s)."""
        import time

        if kb._graph_stats_cache is not None:
            age = time.monotonic() - kb._graph_stats_cache_time
            if age < 60:
                return kb._graph_stats_cache

        await self._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph

        # get_all_nodes() returns list[dict] with 'id', 'entity_type', etc.
        nodes = await kg.get_all_nodes()
        edges = await kg.get_all_edges()

        entity_types: dict[str, int] = {}
        for node in nodes:
            et = node.get("entity_type", "unknown")
            entity_types[et] = entity_types.get(et, 0) + 1

        stats = {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "entity_types": entity_types,
        }
        kb._graph_stats_cache = stats
        kb._graph_stats_cache_time = time.monotonic()
        return stats

    async def get_graph_data(self, kb: KBInstance, max_nodes: int = 1000) -> dict[str, Any]:
        """Get graph nodes and edges for a KB."""
        await self._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph

        # get_all_nodes() returns list[dict] with 'id', 'entity_type', etc.
        all_nodes = await kg.get_all_nodes()
        node_list = [
            {
                "id": n.get("id"),
                "entity_type": n.get("entity_type"),
                "description": n.get("description"),
                "source_id": n.get("source_id"),
            }
            for n in all_nodes[:max_nodes]
        ]

        # get_all_edges() returns list[dict] with 'source', 'target', etc.
        all_edges = await kg.get_all_edges()
        edge_list = []
        node_ids = {n["id"] for n in node_list}
        for edge in all_edges:
            src, tgt = edge.get("source"), edge.get("target")
            if src in node_ids and tgt in node_ids:
                edge_list.append({
                    "source": src,
                    "target": tgt,
                    "keywords": edge.get("keywords"),
                    "weight": edge.get("weight", 1.0),
                    "description": edge.get("description"),
                })

        return {
            "nodes": node_list,
            "edges": edge_list,
            "stats": {"node_count": len(all_nodes), "edge_count": len(all_edges)},
        }

    async def get_entity(self, kb: KBInstance, entity_name: str) -> Optional[dict[str, Any]]:
        """Get a single entity and its connections from a KB's graph.

        Uses get_node_edges() for O(degree) lookup instead of scanning all edges.
        """
        await self._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph
        node_data = await kg.get_node(entity_name)
        if not node_data:
            return None

        # get_node_edges() returns edges for this specific node — O(degree) vs O(E)
        node_edges = await kg.get_node_edges(entity_name)
        neighbors = []
        edges = []
        for edge in node_edges:
            src, tgt = edge.get("source"), edge.get("target")
            edges.append({
                "source": src,
                "target": tgt,
                "keywords": edge.get("keywords"),
                "weight": edge.get("weight", 1.0),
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

    async def entity_exists(self, kb: KBInstance, entity_name: str) -> bool:
        """Check if an entity exists in a KB's graph."""
        await self._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph
        return await kg.has_node(entity_name)

    async def get_graph_labels(self, kb: KBInstance) -> list[str]:
        """Get all entity labels/types using native storage method."""
        await self._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph
        if hasattr(kg, "get_all_labels"):
            return await kg.get_all_labels()
        # Fallback: compute from stats
        stats = await self.get_graph_stats(kb)
        return list(stats.get("entity_types", {}).keys())

    async def get_popular_labels(self, kb: KBInstance, limit: int = 20) -> list[dict[str, Any]]:
        """Get popular entity labels using native storage method."""
        await self._ensure_rag_initialized(kb)
        kg = kb.rag.lightrag.chunk_entity_relation_graph
        if hasattr(kg, "get_popular_labels"):
            result = await kg.get_popular_labels(limit=limit)
            # Normalize: some backends return list[str] instead of list[dict]
            if result and isinstance(result[0], str):
                return [{"label": lbl, "count": 0} for lbl in result]
            return result
        # Fallback: compute from cached stats
        stats = await self.get_graph_stats(kb)
        entity_types = stats.get("entity_types", {})
        sorted_types = sorted(entity_types.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [{"label": k, "count": v} for k, v in sorted_types]

    # --- Multi-KB Query ---

    DEFAULT_MERGE_PROMPT = (
        "You are a research assistant synthesizing answers from multiple knowledge bases. "
        "Each knowledge base may contain different domains of information. "
        "Combine the individual answers into a single, coherent, comprehensive response. "
        "If answers conflict, note the discrepancy. "
        "If a knowledge base had no relevant information, you may ignore it. "
        "Do not mention the knowledge base names or IDs unless they add clarity."
    )

    async def query_multi(
        self,
        kb_ids: list[str],
        query_text: str,
        mode: str = "mix",
        merge_prompt: Optional[str] = None,
        **kwargs,
    ) -> dict[str, Any]:
        kbs = [self.get_kb(kb_id) for kb_id in kb_ids]

        async def _query_one(kb: KBInstance) -> dict[str, Any]:
            try:
                result = await self.query(kb, query_text, mode=mode, **kwargs)
                return {"kb_id": kb.kb_id, "kb_name": kb.name, "response": result["response"]}
            except Exception as e:
                logger.warning("Multi-KB query failed for %s: %s", kb.kb_id, e)
                return {"kb_id": kb.kb_id, "kb_name": kb.name, "response": f"[Error: {e}]"}

        kb_results = await asyncio.gather(*[_query_one(kb) for kb in kbs])

        if len(kb_results) == 1:
            return {
                "response": kb_results[0]["response"],
                "kb_results": kb_results,
                "knowledgebases_queried": 1,
            }

        merge_input = self._build_merge_prompt(query_text, kb_results)
        system = merge_prompt or self.DEFAULT_MERGE_PROMPT
        llm_func = self._create_llm_func()
        merged = await llm_func(merge_input, system_prompt=system)

        return {
            "response": merged,
            "kb_results": kb_results,
            "knowledgebases_queried": len(kb_results),
        }

    def _build_merge_prompt(self, query: str, kb_results: list[dict]) -> str:
        parts = [f"Original question: {query}\n"]
        for i, r in enumerate(kb_results, 1):
            parts.append(f"--- Answer from '{r['kb_name']}' (KB {i}/{len(kb_results)}) ---")
            parts.append(r["response"])
            parts.append("")
        parts.append("Please synthesize a single unified answer from the above.")
        return "\n".join(parts)

    # --- LLM/Embedding Factory Methods ---

    def _create_llm_func(self):
        from lightrag.llm.openai import openai_complete

        # LightRAG's openai_complete reads model name from hashing_kv.global_config
        # and api_key/base_url from kwargs (passed via llm_model_kwargs).
        # We configure those via lightrag_kwargs in _ensure_rag_initialized().
        return openai_complete

    def _create_vision_func(self):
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
