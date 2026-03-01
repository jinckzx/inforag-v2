"""Tests for HybridParser routing logic (advanced, simple, auto modes).

Unit tests only — mock-based routing verification (no real parsers needed).
Docling integration tests live in test_docling.py.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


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

