"""Tests for SimpleParser — lightweight PDF/DOCX/PPTX/XLSX text extraction."""

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestSimpleParserPDF:
    """Test PDF text extraction via pypdf."""

    @pytest.fixture
    def simple_parser(self):
        from inforag.parser.simple_parser import SimpleParser
        return SimpleParser()

    def test_parse_pdf_extracts_text(self, simple_parser, tmp_path):
        """Create a real tiny PDF and verify text extraction."""
        pypdf = pytest.importorskip("pypdf")
        writer = pypdf.PdfWriter()
        page = pypdf.PageObject.create_blank_page(width=200, height=200)
        writer.add_page(page)
        # pypdf blank pages have no text, so we test the flow works
        pdf_path = tmp_path / "test.pdf"
        with open(pdf_path, "wb") as f:
            writer.write(f)
        result = simple_parser.parse_pdf(pdf_path)
        # Blank page → empty list (no extractable text)
        assert isinstance(result, list)

    def test_parse_pdf_file_not_found(self, simple_parser):
        with pytest.raises(FileNotFoundError):
            simple_parser.parse_pdf("/nonexistent/file.pdf")

    def test_parse_pdf_returns_content_list_format(self, simple_parser, tmp_path):
        """Verify the output dict format with a mocked pypdf reader."""
        from inforag.parser import simple_parser as sp_module

        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Hello world page one."
        mock_page2 = MagicMock()
        mock_page2.extract_text.return_value = "Second page content."

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page, mock_page2]

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch.object(sp_module, "_pypdf") as mock_pypdf:
            mock_pypdf.PdfReader.return_value = mock_reader
            result = simple_parser.parse_pdf(pdf_path)

        assert len(result) == 2
        assert result[0] == {"type": "text", "text": "Hello world page one.", "page_idx": 0}
        assert result[1] == {"type": "text", "text": "Second page content.", "page_idx": 1}

    def test_parse_pdf_empty_pages_skipped(self, simple_parser, tmp_path):
        from inforag.parser import simple_parser as sp_module

        mock_page = MagicMock()
        mock_page.extract_text.return_value = ""
        mock_page2 = MagicMock()
        mock_page2.extract_text.return_value = "Has text"

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page, mock_page2]

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch.object(sp_module, "_pypdf") as mock_pypdf:
            mock_pypdf.PdfReader.return_value = mock_reader
            result = simple_parser.parse_pdf(pdf_path)

        assert len(result) == 1
        assert result[0]["page_idx"] == 1


class TestSimpleParserDOCX:
    """Test DOCX text extraction via python-docx."""

    @pytest.fixture
    def simple_parser(self):
        from inforag.parser.simple_parser import SimpleParser
        return SimpleParser()

    def test_parse_docx_paragraphs(self, simple_parser, tmp_path):
        docx_mod = pytest.importorskip("docx")
        doc = docx_mod.Document()
        doc.add_paragraph("First paragraph.")
        doc.add_paragraph("Second paragraph.")
        path = tmp_path / "test.docx"
        doc.save(str(path))

        result = simple_parser._parse_docx(path)
        assert len(result) >= 1
        text_blocks = [b for b in result if b["type"] == "text"]
        assert len(text_blocks) == 1
        assert "First paragraph." in text_blocks[0]["text"]
        assert "Second paragraph." in text_blocks[0]["text"]

    def test_parse_docx_tables(self, simple_parser, tmp_path):
        docx_mod = pytest.importorskip("docx")
        doc = docx_mod.Document()
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "A1"
        table.cell(0, 1).text = "B1"
        table.cell(1, 0).text = "A2"
        table.cell(1, 1).text = "B2"
        path = tmp_path / "table.docx"
        doc.save(str(path))

        result = simple_parser._parse_docx(path)
        table_blocks = [b for b in result if b["type"] == "table"]
        assert len(table_blocks) == 1
        assert "A1" in table_blocks[0]["table_body"]
        assert "B2" in table_blocks[0]["table_body"]

    def test_parse_docx_file_not_found(self, simple_parser):
        with pytest.raises(FileNotFoundError):
            simple_parser._parse_docx("/nonexistent/file.docx")

    def test_parse_docx_empty(self, simple_parser, tmp_path):
        docx_mod = pytest.importorskip("docx")
        doc = docx_mod.Document()
        path = tmp_path / "empty.docx"
        doc.save(str(path))

        result = simple_parser._parse_docx(path)
        assert result == []


class TestSimpleParserPPTX:
    """Test PPTX text extraction via python-pptx."""

    @pytest.fixture
    def simple_parser(self):
        from inforag.parser.simple_parser import SimpleParser
        return SimpleParser()

    def test_parse_pptx_slide_text(self, simple_parser, tmp_path):
        pptx_mod = pytest.importorskip("pptx")
        prs = pptx_mod.Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[5])  # blank layout
        txBox = slide.shapes.add_textbox(
            pptx_mod.util.Inches(1), pptx_mod.util.Inches(1),
            pptx_mod.util.Inches(3), pptx_mod.util.Inches(1),
        )
        txBox.text_frame.paragraphs[0].text = "Slide one content"
        path = tmp_path / "test.pptx"
        prs.save(str(path))

        result = simple_parser._parse_pptx(path)
        text_blocks = [b for b in result if b["type"] == "text"]
        assert len(text_blocks) >= 1
        assert "Slide one content" in text_blocks[0]["text"]
        assert text_blocks[0]["page_idx"] == 0

    def test_parse_pptx_multi_slide(self, simple_parser, tmp_path):
        pptx_mod = pytest.importorskip("pptx")
        prs = pptx_mod.Presentation()
        for i in range(3):
            slide = prs.slides.add_slide(prs.slide_layouts[5])
            txBox = slide.shapes.add_textbox(
                pptx_mod.util.Inches(1), pptx_mod.util.Inches(1),
                pptx_mod.util.Inches(3), pptx_mod.util.Inches(1),
            )
            txBox.text_frame.paragraphs[0].text = f"Slide {i}"
        path = tmp_path / "multi.pptx"
        prs.save(str(path))

        result = simple_parser._parse_pptx(path)
        text_blocks = [b for b in result if b["type"] == "text"]
        assert len(text_blocks) == 3
        page_indices = [b["page_idx"] for b in text_blocks]
        assert page_indices == [0, 1, 2]

    def test_parse_pptx_file_not_found(self, simple_parser):
        with pytest.raises(FileNotFoundError):
            simple_parser._parse_pptx("/nonexistent/file.pptx")


class TestSimpleParserXLSX:
    """Test XLSX text extraction via openpyxl."""

    @pytest.fixture
    def simple_parser(self):
        from inforag.parser.simple_parser import SimpleParser
        return SimpleParser()

    def test_parse_xlsx_single_sheet(self, simple_parser, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Data"
        ws.append(["Name", "Value"])
        ws.append(["Foo", "123"])
        ws.append(["Bar", "456"])
        path = tmp_path / "test.xlsx"
        wb.save(str(path))

        result = simple_parser._parse_xlsx(path)
        assert len(result) == 1
        assert result[0]["type"] == "table"
        assert "Foo" in result[0]["table_body"]
        assert "456" in result[0]["table_body"]
        assert result[0]["table_caption"] == ["Data"]

    def test_parse_xlsx_multi_sheet(self, simple_parser, tmp_path):
        openpyxl = pytest.importorskip("openpyxl")
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Sheet1"
        ws1.append(["A", "B"])
        ws2 = wb.create_sheet("Sheet2")
        ws2.append(["C", "D"])
        path = tmp_path / "multi.xlsx"
        wb.save(str(path))

        result = simple_parser._parse_xlsx(path)
        assert len(result) == 2
        assert result[0]["table_caption"] == ["Sheet1"]
        assert result[1]["table_caption"] == ["Sheet2"]
        assert result[0]["page_idx"] == 0
        assert result[1]["page_idx"] == 1

    def test_parse_xlsx_file_not_found(self, simple_parser):
        with pytest.raises(FileNotFoundError):
            simple_parser._parse_xlsx("/nonexistent/file.xlsx")


class TestSimpleParserRouting:
    """Test parse_document routing by extension."""

    @pytest.fixture
    def simple_parser(self):
        from inforag.parser.simple_parser import SimpleParser
        parser = SimpleParser()
        return parser

    def test_routes_pdf(self, simple_parser, tmp_path):
        from inforag.parser import simple_parser as sp_module
        mock_reader = MagicMock()
        mock_reader.pages = []
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch.object(sp_module, "_pypdf") as mock_pypdf:
            mock_pypdf.PdfReader.return_value = mock_reader
            result = simple_parser.parse_document(pdf_path)
            mock_pypdf.PdfReader.assert_called_once()

    def test_routes_docx(self, simple_parser, tmp_path):
        docx_mod = pytest.importorskip("docx")
        doc = docx_mod.Document()
        doc.add_paragraph("Test")
        path = tmp_path / "test.docx"
        doc.save(str(path))
        result = simple_parser.parse_document(path)
        assert any(b["type"] == "text" for b in result)

    def test_image_raises(self, simple_parser):
        from inforag.exceptions import ParserNotAvailableError
        with pytest.raises(ParserNotAvailableError, match="OCR"):
            simple_parser.parse_image("photo.png")

    def test_unsupported_extension_raises(self, simple_parser):
        with pytest.raises(ValueError, match="does not support"):
            simple_parser.parse_document(Path("file.xyz"))

    def test_legacy_doc_raises(self, simple_parser):
        from inforag.exceptions import ParserNotAvailableError
        with pytest.raises(ParserNotAvailableError, match="Docling"):
            simple_parser.parse_office_doc(Path("file.doc"))


class TestSimpleParserInstallation:
    """Test check_installation and can_handle."""

    @pytest.fixture
    def simple_parser(self):
        from inforag.parser.simple_parser import SimpleParser
        return SimpleParser()

    def test_check_installation(self, simple_parser):
        # At least pypdf should be available (transitive dep of raganything)
        result = simple_parser.check_installation()
        assert isinstance(result, bool)

    def test_can_handle_pdf(self, simple_parser):
        from inforag.parser import simple_parser as sp_module
        if sp_module._pypdf is not None:
            assert simple_parser.can_handle(".pdf") is True
        else:
            assert simple_parser.can_handle(".pdf") is False

    def test_can_handle_unsupported(self, simple_parser):
        assert simple_parser.can_handle(".png") is False
        assert simple_parser.can_handle(".html") is False

    def test_get_routing_info(self, simple_parser):
        info = simple_parser.get_routing_info()
        assert info["parser"] == "simple"
        assert "routing" in info
        assert "simple" in info["routing"]
        assert ".pdf" in info["routing"]["simple"]["formats"]
        assert ".docx" in info["routing"]["simple"]["formats"]
        assert "text_direct" in info["routing"]
