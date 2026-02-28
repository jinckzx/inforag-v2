"""Tests for HybridParser routing logic."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestHybridParserRouting:
    """Test that HybridParser routes files to the correct backend."""

    @pytest.fixture
    def hybrid_parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        parser = HybridParser()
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
        assert info["parser"] == "hybrid"
        assert info["paddle_installed"] is True
        assert info["docling_installed"] is True
        assert ".pdf" in info["routing"]["ppstructure"]["formats"]
        assert ".docx" in info["routing"]["docling"]["formats"]


class TestDoclingFormats:
    """Test that all expected formats route to the correct parser."""

    @pytest.fixture
    def hybrid_parser(self):
        from inforag.parser.hybrid_parser import HybridParser

        parser = HybridParser()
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
