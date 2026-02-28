"""HybridParser — routes by file type to the best parser.

- PDFs and images → PaddleOCR PP-StructureV3 (layout analysis, tables, formulas)
- Office docs and HTML → Docling (native format support)

No GPL dependencies.
"""

import logging
from pathlib import Path
from typing import Any, Optional, Union

from raganything.parser import DoclingParser, Parser

from inforag.parser.ppstructure_parser import PPStructureV3Parser

logger = logging.getLogger(__name__)


class HybridParser(Parser):
    """Hybrid parser combining PaddleOCR PP-StructureV3 and Docling.

    Routes files to the appropriate parser based on type:
    - PDF, images → PPStructureV3Parser
    - Office documents (DOCX, PPTX, XLSX) → DoclingParser
    - HTML → DoclingParser
    - Text files → PPStructureV3Parser (converts to PDF first)
    """

    DOCLING_FORMATS = {
        ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
        ".html", ".htm", ".xhtml",
    }

    def __init__(self) -> None:
        super().__init__()
        self._paddle: Optional[PPStructureV3Parser] = None
        self._docling: Optional[DoclingParser] = None

    @property
    def paddle(self) -> PPStructureV3Parser:
        if self._paddle is None:
            self._paddle = PPStructureV3Parser()
        return self._paddle

    @property
    def docling(self) -> DoclingParser:
        if self._docling is None:
            self._docling = DoclingParser()
        return self._docling

    def _get_parser_for_ext(self, ext: str) -> tuple[Parser, str]:
        """Return (parser, parser_name) for a given file extension."""
        if ext in self.DOCLING_FORMATS:
            return self.docling, "docling"
        return self.paddle, "ppstructure"

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse PDF using PP-StructureV3."""
        logger.info("HybridParser: routing PDF to PP-StructureV3: %s", pdf_path)
        return self.paddle.parse_pdf(pdf_path, output_dir, method, lang, **kwargs)

    def parse_image(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse image using PP-StructureV3."""
        logger.info("HybridParser: routing image to PP-StructureV3: %s", image_path)
        return self.paddle.parse_image(image_path, output_dir, lang=lang, **kwargs)

    def parse_office_doc(
        self,
        doc_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Parse Office document using Docling."""
        logger.info("HybridParser: routing Office doc to Docling: %s", doc_path)
        return self.docling.parse_office_doc(doc_path, output_dir, lang=lang, **kwargs)

    def parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Route to the appropriate parser based on file extension."""
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        parser, name = self._get_parser_for_ext(ext)
        logger.info("HybridParser: routing %s (%s) to %s", file_path.name, ext, name)
        return parser.parse_document(file_path, method, output_dir, lang, **kwargs)

    def check_installation(self) -> bool:
        """Check if both parsers are available."""
        paddle_ok = self.paddle.check_installation()
        docling_ok = self.docling.check_installation()
        if not paddle_ok:
            logger.warning("PP-StructureV3 (PaddleOCR) is not installed")
        if not docling_ok:
            logger.warning("Docling is not installed")
        return paddle_ok or docling_ok

    def get_routing_info(self) -> dict[str, Any]:
        """Return info about how file types are routed."""
        return {
            "parser": "hybrid",
            "paddle_installed": self.paddle.check_installation(),
            "docling_installed": self.docling.check_installation(),
            "routing": {
                "ppstructure": {
                    "formats": sorted([".pdf"] + list(self.IMAGE_FORMATS) + list(self.TEXT_FORMATS)),
                    "capabilities": [
                        "layout_analysis", "table_recognition", "formula_recognition",
                        "chart_understanding", "ocr", "reading_order",
                    ],
                },
                "docling": {
                    "formats": sorted(self.DOCLING_FORMATS),
                    "capabilities": [
                        "office_documents", "html", "layout_analysis",
                        "table_recognition", "image_extraction",
                    ],
                },
            },
        }
