import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from drill_ir.data.article_alignment import align_article_numbers


class ArticleAlignmentTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.corpus = self.root / "corpus.json"
        self.source = self.root / "10.txt"

    def _write_corpus(self, bodies: list[str]) -> list[dict]:
        articles = [
            {"aid": 100 + i, "article_number": str(i), "article_title": "", "content_Article": body}
            for i, body in enumerate(bodies, 1)
        ]
        docs = [{"id": 10, "law_id": "1/2024/QH15", "law_name": "", "content": articles}]
        self.corpus.write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
        return docs

    def _write_source(self, bodies: list[str]) -> None:
        self.source.write_text(
            "\n".join(f"Điều {i}. Tiêu đề {i}\n{body}\n" for i, body in enumerate(bodies, 1)),
            encoding="utf-8",
        )

    def test_split_and_merge_detected_with_equal_counts(self) -> None:
        first = "Phạm vi áp dụng gồm các tổ chức thuộc nhóm thứ nhất."
        part_one = "1. Các đơn vị phải nộp hồ sơ theo đúng thời hạn quy định."
        part_two = "3. Cơ quan tiếp nhận hồ sơ phân công người xử lý và trả lời."
        third = "Việc kiểm tra phải được tiến hành vào ngày làm việc."
        fourth = "Tài sản được giao cho đơn vị có thẩm quyền để quản lý."
        fifth = "Ủy ban nhân dân tổ chức thực hiện quyết định tại địa phương."
        last = "Luật này được công bố trên Cổng thông tin điện tử."
        expected = self._write_corpus([
            first, part_one, part_two, third, fourth + "\nĐiều 5. Tiêu đề 5\n" + fifth, last,
        ])
        self._write_source([first, part_one + "\n2. Thời hạn được tính theo ngày.\n" + part_two, third,
                            fourth, fifth, last])
        original = self.corpus.read_bytes()

        report = align_article_numbers(self.corpus, self.source, 10)

        self.assertEqual(self.corpus.read_bytes(), original)
        self.assertEqual([group.method for group in report.groups], ["exact", "split", "exact", "merged", "exact"])
        self.assertEqual(report.groups[3].source_numbers, ("4", "5"))
        self.assertEqual(report.unmatched_aids, ())
        self.assertEqual(report.unmatched_source_numbers, ())

        script = Path(__file__).resolve().parents[1] / "scripts" / "align_article_numbers.py"
        process = subprocess.run(
            [sys.executable, str(script), "10", "--source-dir", str(self.root), "--corpus", str(self.corpus), "--apply"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn("merged | TXT articles=4, 5 | aids=105", process.stdout)
        self.assertIn("aid=104 | 4 -> 3", process.stdout)
        for article, number in zip(expected[0]["content"], (1,2,2,3,4,6), strict=True):
            article["article_number"] = str(number)
            article["article_title"] = f"Tiêu đề {number}"
        self.assertEqual(json.loads(self.corpus.read_bytes()), expected)

    def test_formula_cut_and_missing_article(self) -> None:
        head = "Điều này quy định đối tượng tham gia chương trình thí điểm."
        prefix = (
            "Mức chi được xác định dựa trên kinh phí thực tế phát sinh của chương trình trong kỳ báo cáo. "
            "Cơ quan có thẩm quyền xác định khoản chi theo công thức sau:"
        )
        omitted = "M = A × B. Trong đó: A là số người, B là mức chi cơ bản."
        tail = "Giá trị tính được là căn cứ để đơn vị tổng hợp dự toán ngân sách của năm sau."
        last = "Cơ quan có thẩm quyền chịu trách nhiệm hướng dẫn thi hành."
        for body in (prefix, prefix + "\n" + tail):
            with self.subTest(body_length=len(body)):
                self._write_corpus([head, body, last])
                self._write_source([head, prefix + "\n" + omitted + "\n" + tail,
                                    "Người đứng đầu quyết định trình tự cấp giấy phép.", last])

                report = align_article_numbers(self.corpus, self.source, 10)

                self.assertEqual([group.method for group in report.groups], ["exact", "formula_truncated", "exact"])
                self.assertEqual(report.unmatched_source_numbers, ("3",))
                self.assertEqual(report.groups[-1].records[0].number, "4")

    def test_accepts_heading_artifact_and_missing_title(self) -> None:
        first, second = "Thân điều thứ nhất là một mốc trùng khớp.", "Thân điều thứ hai là một mốc trùng khớp."
        third, fourth = "Báo cáo được lập hằng năm.", "Hồ sơ được gửi trước ngày làm việc cuối cùng."
        fifth = "Quyết định được thi hành theo nội dung đã công bố."
        expected = self._write_corpus([first, second, third, fourth, fifth])
        self.source.write_text(
            f"Điều 1. Phạm vi\na\nĐiều 1 . Phạm vi\n{first}\nĐiều 2.\n{second}\n"
            f"Điều 3: Báo cáo\n{third}\nĐiều 4, Quy định về hồ sơ\n{fourth}\n"
            f"Điều 5\n{fifth}\n",
            encoding="utf-8",
        )

        report = align_article_numbers(self.corpus, self.source, 10, apply=True)

        self.assertEqual(report.discarded_headings, 1)
        self.assertEqual(report.source_count, 5)
        self.assertEqual(report.groups[1].records[0].title_status, "missing")
        self.assertEqual(report.groups[4].records[0].title_status, "missing")
        expected[0]["content"][0]["article_title"] = "Phạm vi"
        expected[0]["content"][2]["article_title"] = "Báo cáo"
        expected[0]["content"][3]["article_title"] = "Quy định về hồ sơ"
        self.assertEqual(json.loads(self.corpus.read_bytes()), expected)

    def test_rejects_crossed_anchors_and_count_difference_over_three(self) -> None:
        first = "Thân điều thứ nhất có nội dung riêng."
        second = "Thân điều thứ hai có nội dung riêng."
        self._write_corpus([first, second])
        original = self.corpus.read_bytes()
        for bodies, message in (
            ([second, first], "disagree on the article order"),
            ([first, second, "Một.", "Hai.", "Ba.", "Bốn."], "count difference exceeds 3"),
        ):
            with self.subTest(message=message):
                self._write_source(bodies)
                with self.assertRaisesRegex(ValueError, message):
                    align_article_numbers(self.corpus, self.source, 10, apply=True)
                self.assertEqual(self.corpus.read_bytes(), original)
