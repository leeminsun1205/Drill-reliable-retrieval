import unittest

from drill_ir.data.legal_source_text import extract_archive_text, extract_legal_text, extract_snapshot_text


_HTML = """
<head><title>Trang tra cứu</title></head>
<table><tr><td>Số: 1/2026/NQ-CP</td><td>Hà Nội, ngày 2 tháng 3 năm 2026</td></tr></table>
<p>NGHỊ QUYẾT</p>
<p>Quy định <b>thử nghiệm</b></p>
<p>Căn cứ quy định của pháp luật;</p>
<p>Điều 1. Công thức</p>
<table><tr><td>G =</td><td>x + 2</td></tr></table>
<p>Điều 2. Thi hành</p>
<p>Nội dung cuối.</p>
<p>Nơi nhận:</p>
<p>Ban Thư ký</p>
<p>PHỤ LỤC</p>
<p>Điều 1. Mẫu</p>
"""


class LegalSourceTextTest(unittest.TestCase):
    def test_trims_preamble_header_and_closing_but_keeps_body(self) -> None:
        text, issue_date, headings = extract_legal_text(_HTML, "1/2026/NQ-CP")

        self.assertTrue(text.startswith("NGHỊ QUYẾT\n\nQUY ĐỊNH THỬ NGHIỆM\n\nCăn cứ"))
        self.assertTrue(text.endswith("Điều 2. Thi hành\n\nNội dung cuối.\n"))
        self.assertIn("G =\tx + 2", text)
        self.assertEqual((issue_date, headings), ("02/03/2026", 2))

    def test_rejects_a_different_number_in_the_header(self) -> None:
        with self.assertRaisesRegex(ValueError, "exact document number"):
            extract_legal_text(_HTML, "11/2026/NQ-CP")

    def test_snapshot_uses_joined_metadata_for_a_body_without_header_or_footer(self) -> None:
        html = _HTML[_HTML.index("<p>NGHỊ QUYẾT"):_HTML.index("<p>Nơi nhận:")]

        text, headings = extract_snapshot_text(html, "1/2026/NQ-CP")

        self.assertEqual(headings, 2)
        self.assertTrue(text.endswith("Nội dung cuối.\n"))
        with self.assertRaisesRegex(ValueError, "differs from the snapshot metadata"):
            extract_snapshot_text(_HTML, "11/2026/NQ-CP")

    def test_archive_accepts_document_number_and_date_in_one_table_row(self) -> None:
        raw = (
            "Số: 1/2026/NQ-CP | Hà Nội, ngày 2 tháng 3 năm 2026\n\nNGHỊ QUYẾT\n"
            "Quy định thử nghiệm\nCăn cứ Luật;\nĐiều 1. Thi hành\nNội dung cuối.\n"
            "Nơi nhận: Ban Thư ký | TM. CHÍNH PHỦ"
        )

        text, headings = extract_archive_text(raw, "1/2026/NQ-CP")

        self.assertEqual(headings, 1)
        self.assertTrue(text.endswith("Nội dung cuối.\n"))
