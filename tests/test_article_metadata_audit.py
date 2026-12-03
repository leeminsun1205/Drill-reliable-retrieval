from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from drill_ir.data.article_metadata_audit import audit_document


class ArticleMetadataAuditTest(unittest.TestCase):
    def audit(self, records, source):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            if source is not None:
                (folder / "7.txt").write_text(source, encoding="utf-8")
            doc = {"id": 7, "law_id": "EXAMPLE", "content": [
                {"aid": i, "article_number": n, "article_title": t, "content_Article": b}
                for i, (n, t, b) in enumerate(records, start=1)
            ]}
            return audit_document(doc, [folder])

    def test_cross_checks_body_even_when_stored_heading_exists(self):
        actual = "Người lao động phải nộp hồ sơ đăng ký hợp lệ và giấy chứng nhận tại cơ quan có thẩm quyền."
        source = f"Điều 1. Phạm vi\nLuật này áp dụng với cơ quan và tổ chức có liên quan.\nĐiều 28. Hồ sơ\n{actual}"
        row, = self.audit([("1", "Phạm vi", actual)], source)
        self.assertEqual(row.status, "number_mismatch")
        self.assertEqual((row.source_number, row.source_similarity_pct), ("28", 100.0))

    def test_does_not_shift_quoted_amendment_to_inner_number(self):
        body = "Cơ quan tiếp nhận kiểm tra giấy chứng nhận và phản hồi bằng văn bản trong thời hạn nêu trên."
        source = f"Điều 1. Sửa đổi\nSửa đổi Điều 9 như sau:\n“Điều 9. Tiếp nhận\n{body}”\nĐiều 2. Thi hành\nNội dung."
        row, = self.audit([("1", "Sửa đổi", body)], source)
        self.assertEqual((row.status, row.source_number, row.quoted_number), ("quoted_amendment", "1", "9"))

    def test_distinguishes_fragment_from_shift_and_preserves_cohort(self):
        body = "Người lao động nộp hồ sơ có đầy đủ tài liệu chứng minh tại cơ quan tiếp nhận."
        source = f"Điều 1. Hồ sơ\n{body} Giấy xác nhận thời điểm nhận hồ sơ do cơ quan lập."
        row, = self.audit([("1", "Hồ sơ", body)], source)
        self.assertEqual(row.status, "same_heading_fragment")
        self.assertGreater(row.prior_heading_similarity_pct, 0)
        self.assertLess(row.prior_heading_similarity_pct, 100)

    def test_detects_later_quoted_heading_after_inline_double_quotes(self):
        body = "Người đăng ký nộp bản sao giấy chứng nhận có xác nhận của cơ quan có thẩm quyền."
        source = (
            'Điều 1. Bổ sung các điều\n"Điều 9. Tài liệu\nTệp ".pdf" được chấp nhận.\n'
            f'Điều 10. Hồ sơ\n{body}"\nĐiều 2. Thi hành\nHướng dẫn.'
        )
        row, = self.audit([("1", "Bổ sung các điều", body)], source)
        self.assertEqual((row.status, row.quoted_number), ("quoted_amendment", "10"))

    def test_verifies_number_for_source_heading_without_title(self):
        body = "Cơ quan tiếp nhận lưu hồ sơ đăng ký và bàn giao kết quả giải quyết cho người yêu cầu."
        row, = self.audit([("1", "Tiếp nhận hồ sơ", body)], f"Điều 1.\n{body}")
        self.assertEqual((row.status, row.source_number), ("source_heading_without_title", "1"))

    def test_competing_exact_alternatives_are_ambiguous(self):
        body = "Người đăng ký nộp một bản sao giấy chứng nhận có xác nhận của cơ quan nhà nước."
        row, = self.audit([("1", "Hồ sơ", body)],
                          f"Điều 2. Tiếp nhận\n{body}\nĐiều 3. Nộp tài liệu\n{body}")
        self.assertEqual(row.status, "ambiguous")

    def test_already_verified_target_is_reported_as_body_conflict(self):
        body = "Người đăng ký nộp một bản sao giấy chứng nhận có xác nhận của cơ quan nhà nước."
        source = f"Điều 1. Hồ sơ\nCơ quan chuẩn bị danh sách cán bộ được phân công.\nĐiều 2. Tiếp nhận\n{body}"
        first, second = self.audit([("1", "Hồ sơ", body), ("2", "Tiếp nhận", body)], source)
        self.assertEqual((first.status, second.status), ("body_matches_other_article", "exact"))

    def test_scans_titled_records_even_if_another_title_is_blank(self):
        row, = self.audit([("1", "Hồ sơ", ""), ("2", "", "")], None)
        self.assertEqual((row.aid, row.status), (1, "no_source"))
        self.assertIsNone(row.prior_heading_similarity_pct)


if __name__ == "__main__":
    unittest.main()
