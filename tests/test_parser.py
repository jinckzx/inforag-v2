"""Tests for HybridParser routing logic (advanced, simple, auto modes).

Includes:
- Unit tests: mock-based routing verification (no real parsers needed)
- Docling integration tests: real parsing of .docx, .pptx, .html fixtures
  (require ``pip install -e ".[docling]"``, skipped otherwise)
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Detect whether Docling is installed for real-parsing tests
# ---------------------------------------------------------------------------
_docling_available = False
try:
    from raganything.parser import DoclingParser as _DoclingParser

    _docling_available = _DoclingParser().check_installation()
except Exception:
    pass

requires_docling = pytest.mark.skipif(
    not _docling_available,
    reason="Docling is not installed (pip install -e '.[docling]')",
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class TestHybridParserRouting:
    """Test that HybridParser routes files to the correct backend (advanced mode)."""

    @pytest.fixture
    def hybrid_parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        parser = HybridParser(mode="advanced")
        # Mock the internal parsers to avoid needing real installations
        parser._paddle = MagicMock()
        parser._paddle.check_installation.return_value = True
        parser._paddle.parse_pdf.return_value = [{"type": "text", "text": "pdf content"}]
        parser._paddle.parse_image.return_value = [{"type": "text", "text": "image content"}]
        parser._paddle.parse_document.return_value = [{"type": "text", "text": "doc content"}]

        parser._docling = MagicMock()
        parser._docling.check_installation.return_value = True
        parser._docling.parse_office_doc.return_value = [{"type": "text", "text": "office content"}]
        parser._docling.parse_document.return_value = [{"type": "text", "text": "docling content"}]
        return parser

    def test_pdf_routes_to_paddle(self, hybrid_parser):
        hybrid_parser.parse_pdf("test.pdf")
        hybrid_parser._paddle.parse_pdf.assert_called_once()
        hybrid_parser._docling.parse_office_doc.assert_not_called()

    def test_image_routes_to_paddle(self, hybrid_parser):
        hybrid_parser.parse_image("photo.png")
        hybrid_parser._paddle.parse_image.assert_called_once()

    def test_docx_routes_to_docling(self, hybrid_parser):
        hybrid_parser.parse_office_doc("report.docx")
        hybrid_parser._docling.parse_office_doc.assert_called_once()
        hybrid_parser._paddle.parse_pdf.assert_not_called()

    def test_pptx_routes_to_docling(self, hybrid_parser):
        hybrid_parser.parse_office_doc("slides.pptx")
        hybrid_parser._docling.parse_office_doc.assert_called_once()

    def test_xlsx_routes_to_docling(self, hybrid_parser):
        hybrid_parser.parse_office_doc("data.xlsx")
        hybrid_parser._docling.parse_office_doc.assert_called_once()

    def test_html_routes_to_docling_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("page.html"))
        hybrid_parser._docling.parse_document.assert_called_once()

    def test_pdf_routes_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("report.pdf"))
        hybrid_parser._paddle.parse_document.assert_called_once()

    def test_png_routes_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("scan.png"))
        hybrid_parser._paddle.parse_document.assert_called_once()

    def test_jpg_routes_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("photo.jpg"))
        hybrid_parser._paddle.parse_document.assert_called_once()

    def test_docx_routes_via_parse_document(self, hybrid_parser):
        hybrid_parser.parse_document(Path("memo.docx"))
        hybrid_parser._docling.parse_document.assert_called_once()

    def test_check_installation_both_ok(self, hybrid_parser):
        assert hybrid_parser.check_installation() is True

    def test_check_installation_paddle_only(self, hybrid_parser):
        hybrid_parser._docling.check_installation.return_value = False
        assert hybrid_parser.check_installation() is True  # one is enough

    def test_check_installation_neither(self, hybrid_parser):
        hybrid_parser._paddle.check_installation.return_value = False
        hybrid_parser._docling.check_installation.return_value = False
        assert hybrid_parser.check_installation() is False

    def test_get_routing_info(self, hybrid_parser):
        info = hybrid_parser.get_routing_info()
        assert info["parser"] == "advanced"
        assert info["paddle_installed"] is True
        assert info["docling_installed"] is True
        assert ".pdf" in info["routing"]["ppstructure"]["formats"]
        assert ".docx" in info["routing"]["docling"]["formats"]
        assert "simple" in info["routing"]
        assert "text_direct" in info["routing"]


class TestDoclingFormats:
    """Test that all expected formats route to the correct parser."""

    @pytest.fixture
    def hybrid_parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        parser = HybridParser(mode="advanced")
        parser._paddle = MagicMock()
        parser._docling = MagicMock()
        parser._paddle.parse_document.return_value = []
        parser._docling.parse_document.return_value = []
        return parser

    @pytest.mark.parametrize("ext", [".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".html", ".htm", ".xhtml"])
    def test_office_html_formats_route_to_docling(self, hybrid_parser, ext):
        hybrid_parser.parse_document(Path(f"file{ext}"))
        hybrid_parser._docling.parse_document.assert_called_once()

    @pytest.mark.parametrize("ext", [".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".gif", ".webp"])
    def test_image_formats_route_to_paddle(self, hybrid_parser, ext):
        hybrid_parser.parse_document(Path(f"file{ext}"))
        hybrid_parser._paddle.parse_document.assert_called_once()


class TestHybridParserSimpleMode:
    """Test that mode='simple' always routes to SimpleParser."""

    @pytest.fixture
    def parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        p = HybridParser(mode="simple")
        p._simple = MagicMock()
        p._simple.check_installation.return_value = True
        p._simple.can_handle.return_value = True
        p._simple.parse_document.return_value = [{"type": "text", "text": "simple"}]
        p._simple.parse_pdf.return_value = [{"type": "text", "text": "simple pdf"}]
        p._simple.parse_office_doc.return_value = [{"type": "text", "text": "simple office"}]
        p._simple.parse_image.side_effect = Exception("no OCR")
        return p

    def test_pdf_routes_to_simple(self, parser):
        parser.parse_document(Path("report.pdf"))
        parser._simple.parse_document.assert_called_once()

    def test_docx_routes_to_simple(self, parser):
        parser.parse_document(Path("memo.docx"))
        parser._simple.parse_document.assert_called_once()

    def test_xlsx_routes_to_simple(self, parser):
        parser.parse_document(Path("data.xlsx"))
        parser._simple.parse_document.assert_called_once()

    def test_image_routes_to_simple(self, parser):
        """In simple mode, even images go to simple (which will raise)."""
        parser._simple.parse_document.side_effect = Exception("no OCR")
        with pytest.raises(Exception, match="no OCR"):
            parser.parse_document(Path("scan.png"))

    def test_check_installation_simple_mode(self, parser):
        assert parser.check_installation() is True

    def test_check_installation_simple_mode_not_installed(self, parser):
        parser._simple.check_installation.return_value = False
        assert parser.check_installation() is False


class TestHybridParserAutoMode:
    """Test auto mode: prefer advanced, fall back to simple."""

    @pytest.fixture
    def parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        p = HybridParser(mode="auto")
        # Advanced parsers
        p._paddle = MagicMock()
        p._paddle.check_installation.return_value = True
        p._paddle.parse_document.return_value = [{"type": "text", "text": "advanced"}]
        p._docling = MagicMock()
        p._docling.check_installation.return_value = True
        p._docling.parse_document.return_value = [{"type": "text", "text": "docling"}]
        p._docling.parse_office_doc.return_value = [{"type": "text", "text": "docling office"}]
        # Simple parser
        p._simple = MagicMock()
        p._simple.check_installation.return_value = True
        p._simple.can_handle.return_value = True
        p._simple.parse_document.return_value = [{"type": "text", "text": "simple"}]
        return p

    def test_prefers_advanced_for_pdf(self, parser):
        """When paddle is available, PDF uses paddle."""
        parser.parse_document(Path("report.pdf"))
        parser._paddle.parse_document.assert_called_once()
        parser._simple.parse_document.assert_not_called()

    def test_prefers_docling_for_docx(self, parser):
        """When docling is available, DOCX uses docling."""
        parser.parse_document(Path("memo.docx"))
        parser._docling.parse_document.assert_called_once()
        parser._simple.parse_document.assert_not_called()

    def test_falls_back_to_simple_for_pdf(self, parser):
        """When paddle not installed, PDF falls back to simple."""
        parser._paddle.check_installation.return_value = False
        result_parser, name = parser._get_parser_for_ext(".pdf")
        assert name == "simple"

    def test_falls_back_to_simple_for_docx(self, parser):
        """When docling not installed, DOCX falls back to simple."""
        parser._docling.check_installation.return_value = False
        result_parser, name = parser._get_parser_for_ext(".docx")
        assert name == "simple"

    def test_falls_back_to_simple_for_xlsx(self, parser):
        parser._docling.check_installation.return_value = False
        result_parser, name = parser._get_parser_for_ext(".xlsx")
        assert name == "simple"

    def test_no_fallback_for_images(self, parser):
        """Images can't fall back to simple (need OCR). Falls through to paddle."""
        parser._paddle.check_installation.return_value = False
        result_parser, name = parser._get_parser_for_ext(".png")
        # Should still return paddle (which will fail on check_installation)
        assert name == "ppstructure"

    def test_no_fallback_for_legacy_doc(self, parser):
        """Legacy .doc can't fall back to simple (need Docling)."""
        parser._docling.check_installation.return_value = False
        result_parser, name = parser._get_parser_for_ext(".doc")
        # Should still return docling (which will fail on access)
        assert name == "docling"

    def test_no_fallback_for_html(self, parser):
        """HTML can't fall back to simple."""
        parser._docling.check_installation.return_value = False
        result_parser, name = parser._get_parser_for_ext(".html")
        assert name == "docling"

    def test_check_installation_all_available(self, parser):
        assert parser.check_installation() is True

    def test_check_installation_only_simple(self, parser):
        """Auto mode returns True even with only simple available."""
        parser._paddle.check_installation.return_value = False
        parser._docling.check_installation.return_value = False
        assert parser.check_installation() is True

    def test_check_installation_nothing(self, parser):
        parser._paddle.check_installation.return_value = False
        parser._docling.check_installation.return_value = False
        parser._simple.check_installation.return_value = False
        assert parser.check_installation() is False

    def test_routing_info_includes_mode(self, parser):
        info = parser.get_routing_info()
        assert info["parser"] == "auto"
        assert "simple_installed" in info
        assert info["simple_installed"] is True


# ═══════════════════════════════════════════════════════════════════════════
# Docling Integration Tests — Real parsing with actual files
# ═══════════════════════════════════════════════════════════════════════════


@requires_docling
class TestDoclingDocxParsing:
    """Test real Docling parsing of .docx files."""

    @pytest.fixture
    def docx_path(self):
        return FIXTURES_DIR / "sample_architecture.docx"

    @pytest.fixture
    def output_dir(self, tmp_path):
        return str(tmp_path / "docling_docx_output")

    def test_docx_returns_content_blocks(self, docx_path, output_dir):
        """Docling parses .docx and returns non-empty content list."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_docx_extracts_title(self, docx_path, output_dir):
        """Docling extracts the document title from heading."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "InfoRAG Technical Architecture" in all_text

    def test_docx_extracts_body_text(self, docx_path, output_dir):
        """Docling extracts paragraph body text."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "enterprise-grade multimodal RAG" in all_text

    def test_docx_extracts_bullet_items(self, docx_path, output_dir):
        """Docling extracts bulleted list items as text blocks."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "NanoVectorDB" in all_text
        assert "Qdrant" in all_text

    def test_docx_extracts_tables(self, docx_path, output_dir):
        """Docling extracts tables with correct structure."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) >= 2, f"Expected at least 2 tables, got {len(tables)}"

    def test_docx_table_has_cells(self, docx_path, output_dir):
        """Table blocks contain table_body with cell data."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) > 0

        # First table should be the Storage Backend Matrix (5x4)
        table_body = tables[0].get("table_body", {})
        assert isinstance(table_body, dict)
        cells = table_body.get("table_cells", [])
        assert len(cells) > 0
        cell_texts = [c.get("text", "") for c in cells]
        assert "Dimension" in cell_texts
        assert "NetworkXStorage" in cell_texts

    def test_docx_all_blocks_have_type(self, docx_path, output_dir):
        """Every content block has a 'type' field."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        for i, block in enumerate(result):
            assert "type" in block, f"Block {i} missing 'type': {block}"
            assert block["type"] in ("text", "table", "equation", "image"), (
                f"Block {i} has unexpected type: {block['type']}"
            )

    def test_docx_text_blocks_have_page_idx(self, docx_path, output_dir):
        """Text blocks include page_idx metadata."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(docx_path, output_dir=output_dir)
        text_blocks = [b for b in result if b.get("type") == "text"]
        for block in text_blocks:
            assert "page_idx" in block, f"Text block missing page_idx: {block}"


@requires_docling
class TestDoclingPptxParsing:
    """Test real Docling parsing of .pptx files."""

    @pytest.fixture
    def pptx_path(self):
        return FIXTURES_DIR / "sample_presentation.pptx"

    @pytest.fixture
    def output_dir(self, tmp_path):
        return str(tmp_path / "docling_pptx_output")

    def test_pptx_returns_content_blocks(self, pptx_path, output_dir):
        """Docling parses .pptx and returns non-empty content list."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_pptx_extracts_slide_titles(self, pptx_path, output_dir):
        """Docling extracts slide title text."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "InfoRAG Platform Overview" in all_text
        assert "System Architecture" in all_text

    def test_pptx_extracts_bullet_points(self, pptx_path, output_dir):
        """Docling extracts bullet point content from slides."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "55 REST endpoints" in all_text
        assert "RAGService" in all_text

    def test_pptx_extracts_table(self, pptx_path, output_dir):
        """Docling extracts tables from slides."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) >= 1, f"Expected at least 1 table, got {len(tables)}"

        # Verify the Storage Backend Options table content
        table_body = tables[0].get("table_body", {})
        cells = table_body.get("table_cells", []) if isinstance(table_body, dict) else []
        cell_texts = [c.get("text", "") for c in cells]
        assert "Dimension" in cell_texts
        assert "NanoVectorDB" in cell_texts

    def test_pptx_extracts_multiple_slides(self, pptx_path, output_dir):
        """Docling captures content from all slides, not just the first."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        # Slide 1
        assert "InfoRAG Platform Overview" in all_text
        # Slide 3
        assert "Three-Tier Parser System" in all_text
        # Slide 5
        assert "Horizontal Scaling" in all_text

    def test_pptx_all_blocks_have_type(self, pptx_path, output_dir):
        """Every content block has a valid type field."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(pptx_path, output_dir=output_dir)
        for i, block in enumerate(result):
            assert "type" in block, f"Block {i} missing 'type'"
            assert block["type"] in ("text", "table", "equation", "image")


@requires_docling
class TestDoclingHtmlParsing:
    """Test real Docling parsing of .html files."""

    @pytest.fixture
    def html_path(self):
        return FIXTURES_DIR / "sample_api_reference.html"

    @pytest.fixture
    def output_dir(self, tmp_path):
        return str(tmp_path / "docling_html_output")

    def test_html_returns_content_blocks(self, html_path, output_dir):
        """Docling parses .html and returns non-empty content list."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        assert isinstance(result, list)
        assert len(result) > 0

    def test_html_extracts_headings(self, html_path, output_dir):
        """Docling extracts heading text from HTML."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "InfoRAG API Reference" in all_text
        assert "Authentication" in all_text

    def test_html_extracts_paragraph_text(self, html_path, output_dir):
        """Docling extracts paragraph content from HTML."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        assert "55 REST endpoints" in all_text

    def test_html_extracts_table(self, html_path, output_dir):
        """Docling extracts HTML tables."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) >= 1, f"Expected at least 1 table, got {len(tables)}"

    def test_html_table_contains_api_groups(self, html_path, output_dir):
        """The API endpoint table has expected content."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        tables = [b for b in result if b.get("type") == "table"]
        assert len(tables) > 0

        table_body = tables[0].get("table_body", {})
        cells = table_body.get("table_cells", []) if isinstance(table_body, dict) else []
        cell_texts = [c.get("text", "") for c in cells]
        assert "Group" in cell_texts
        assert "Knowledge Graph" in cell_texts

    def test_html_extracts_list_items(self, html_path, output_dir):
        """Docling extracts list items from HTML."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        result = parser.parse_document(html_path, output_dir=output_dir)
        all_text = " ".join(
            b.get("text", "") for b in result if b.get("type") == "text"
        )
        # Query modes from <ul>
        assert "local" in all_text.lower()
        assert "global" in all_text.lower()
        assert "hybrid" in all_text.lower()


@requires_docling
class TestDoclingViaAutoMode:
    """Test that auto mode correctly routes to Docling when available."""

    @pytest.fixture
    def output_dir(self, tmp_path):
        return str(tmp_path / "auto_output")

    def test_auto_mode_routes_docx_to_docling(self, output_dir):
        """Auto mode uses Docling for .docx when Docling is installed."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        resolved_parser, name = parser._get_parser_for_ext(".docx")
        assert name == "docling"

    def test_auto_mode_routes_pptx_to_docling(self, output_dir):
        """Auto mode uses Docling for .pptx when Docling is installed."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        _, name = parser._get_parser_for_ext(".pptx")
        assert name == "docling"

    def test_auto_mode_routes_html_to_docling(self, output_dir):
        """Auto mode uses Docling for .html when Docling is installed."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        _, name = parser._get_parser_for_ext(".html")
        assert name == "docling"

    def test_auto_mode_parses_docx(self, output_dir):
        """Auto mode actually parses .docx via Docling."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        result = parser.parse_document(
            FIXTURES_DIR / "sample_architecture.docx",
            output_dir=output_dir,
        )
        assert len(result) > 0
        text_blocks = [b for b in result if b.get("type") == "text"]
        assert any("InfoRAG" in b.get("text", "") for b in text_blocks)

    def test_auto_mode_parses_pptx(self, output_dir):
        """Auto mode actually parses .pptx via Docling."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        result = parser.parse_document(
            FIXTURES_DIR / "sample_presentation.pptx",
            output_dir=output_dir,
        )
        assert len(result) > 0
        text_blocks = [b for b in result if b.get("type") == "text"]
        assert any("InfoRAG" in b.get("text", "") for b in text_blocks)

    def test_docling_check_installation_true(self):
        """Verify check_installation() reports True for Docling."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="advanced")
        assert parser._check_docling() is True

    def test_routing_info_shows_docling_installed(self):
        """get_routing_info() correctly reports Docling as installed."""
        from inforag.parser import HybridParser

        parser = HybridParser(mode="auto")
        info = parser.get_routing_info()
        assert info["docling_installed"] is True
        assert ".docx" in info["routing"]["docling"]["formats"]
        assert ".pptx" in info["routing"]["docling"]["formats"]
        assert ".html" in info["routing"]["docling"]["formats"]
