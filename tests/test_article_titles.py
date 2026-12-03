import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unicodedata import normalize
import unittest

from drill_ir.data.article_titles import extract_law_name, fill_article_titles, fill_document_titles


class ArticleTitleTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.corpus = Path(directory.name) / "corpus.json"
        self.source = Path(directory.name) / "0.txt"

    def _set_corpus(self, bodies: list[str]) -> None:
        articles = [
            {
                "aid": number + 10,
                "article_number": str(number),
                "article_title": "",
                "content_Article": body,
            }
            for number, body in enumerate(bodies, start=1)
        ]
        documents = [
            {"id": 0, "law_id": "A", "law_name": "", "content": articles},
            {"id": 1, "law_id": "B", "law_name": "", "content": [articles[0] | {"aid": 99}]},
        ]
        self.corpus.write_text(json.dumps(documents, ensure_ascii=False), encoding="utf-8")

    def _set_source(self, bodies: list[str]) -> None:
        self.source.write_text(
            "\n".join(f"Điều {number}. Tiêu đề {number}\n{body}\n" for number, body in enumerate(bodies, 1)),
            encoding="utf-8",
        )

    def test_matches_bodies_and_preserves_other_fields(self) -> None:
        self._set_corpus(["Nội dung thứ nhất.", "Nội dung thứ hai.", "Dòng 1.Dòng 2."])
        self.source.write_text(
            "THÔNG TƯ\n\nQUY ĐỊNH\nVỀ BẢO LÃNH NGÂN HÀNG\nCăn cứ Luật Ngân hàng.\n\n"
            "Điều 1. Tiêu đề một\nNội dung thứ nhất.\n\nChương II\nTÊN CHƯƠNG\n\n"
            "Điều 2. Tiêu đề hai\nNội dung khác corpus.\n"
            "Điều 8. Tiêu đề ba\nDòng 1.\nDòng 2.\n",
            encoding="utf-8-sig",
        )
        original = self.corpus.read_text(encoding="utf-8")

        preview = fill_article_titles(self.corpus, self.source, 0, dry_run=True)
        self.assertEqual(self.corpus.read_text(encoding="utf-8"), original)
        report = fill_article_titles(self.corpus, self.source, 0)
        self.assertEqual(report, preview)
        self.assertEqual(report.law_name_status, "filled")
        self.assertEqual([item.status for item in report.articles], ["filled", "missing", "filled"])
        self.assertEqual(report.articles[-1].source_number, "8")

        expected = json.loads(original)
        expected[0]["law_name"] = "QUY ĐỊNH VỀ BẢO LÃNH NGÂN HÀNG"
        expected[0]["content"][0]["article_title"] = "Tiêu đề một"
        expected[0]["content"][2]["article_title"] = "Tiêu đề ba"
        self.assertEqual(json.loads(self.corpus.read_text(encoding="utf-8")), expected)
        repeated = fill_article_titles(self.corpus, self.source, 0)
        self.assertEqual(repeated.law_name_status, "already_set")
        self.assertEqual([item.status for item in repeated.articles], ["already_set", "missing", "already_set"])

    def test_skips_merged_and_ambiguous_bodies(self) -> None:
        self._set_corpus(["Một. Hai.", "Thân trùng.", "Chỉ có ở corpus.", ""])
        self.source.write_text(
            "Điều 1. Tiêu đề một\nMột.\nĐiều 2. Tiêu đề hai\nHai.\n"
            "Điều 3. Tiêu đề ba\nThân trùng.\nĐiều 4. Tiêu đề bốn\nThân trùng.\n",
            encoding="utf-8",
        )
        original = self.corpus.read_bytes()

        report = fill_article_titles(self.corpus, self.source, 0)

        self.assertEqual([item.status for item in report.articles], ["missing", "ambiguous", "missing", "missing"])
        self.assertEqual(self.corpus.read_bytes(), original)

    def test_fills_a_similar_body_after_enough_exact_matches(self) -> None:
        bodies = [f"Quy định về tỷ lệ dự trữ bắt buộc của nhóm {number}." for number in range(10)]
        self._set_corpus(bodies)
        self._set_source([bodies[0] + "Bổ sung", *bodies[1:9], "Hiệu lực."])

        report = fill_article_titles(self.corpus, self.source, 0)

        self.assertEqual([item.status for item in report.articles], ["filled"] * 9 + ["missing"])
        self.assertIsNotNone(report.articles[0].similarity)
        self.assertIsNone(report.articles[1].similarity)
        saved = json.loads(self.corpus.read_text(encoding="utf-8"))[0]["content"]
        self.assertEqual(saved[0]["article_title"], "Tiêu đề 1")
        self.assertEqual(saved[0]["content_Article"], bodies[0])
        repeated = fill_article_titles(self.corpus, self.source, 0)
        self.assertEqual(repeated.articles[0].status, "already_set")

    def test_approximate_matching_accepts_exactly_30_percent(self) -> None:
        bodies = [f"Quy định về tỷ lệ dự trữ bắt buộc của nhóm {number}." for number in range(10)]
        self._set_corpus(bodies)
        self._set_source(bodies[:3] + [body + "Bổ sung" for body in bodies[3:]])

        report = fill_article_titles(self.corpus, self.source, 0, dry_run=True)

        self.assertEqual(report.exact_match_count, 3)
        self.assertTrue(all(item.status == "filled" for item in report.articles))
        self.assertTrue(all(item.similarity is not None for item in report.articles[3:]))

    def test_approximate_matching_requires_30_percent_and_agreeing_positions(self) -> None:
        bodies = [f"Quy định về tỷ lệ dự trữ bắt buộc của nhóm {number}." for number in range(10)]
        cases = {
            "below 30 percent": bodies[:2] + [body + "Bổ sung" for body in bodies[2:]],
            "shifted exact matches": [bodies[1], bodies[0], *bodies[2:9], bodies[9] + "Bổ sung"],
        }
        for case, source_bodies in cases.items():
            with self.subTest(case=case):
                self._set_corpus(bodies)
                self._set_source(source_bodies)

                report = fill_article_titles(self.corpus, self.source, 0, dry_run=True)

                self.assertEqual(report.articles[-1].status, "missing")
                self.assertTrue(all(item.similarity is None for item in report.articles))

    def test_normalizes_case_and_typography_only_for_body_comparison(self) -> None:
        self._set_corpus(['Áp dụng Khoản 1 – “nhóm A”…', 'Mức phạt là 5.000 đồng.'])
        self._set_source(['áp dụng khoản 1 - "nhóm a"...', 'Mức phạt là 6.000 đồng.'])

        report = fill_article_titles(self.corpus, self.source, 0, dry_run=True)

        self.assertEqual(report.exact_match_count, 1)
        self.assertEqual(report.articles[0].status, "filled")
        self.assertIsNone(report.articles[0].similarity)
        self.assertEqual(report.articles[1].status, "filled")
        self.assertIsNotNone(report.articles[1].similarity)

    def test_approximate_matching_skips_duplicate_bodies(self) -> None:
        anchors = [f"Quy định về tỷ lệ dự trữ bắt buộc của nhóm {number}." for number in range(8)]
        repeated = "Tiêu chuẩn áp dụng cho các tổ chức tín dụng."
        self._set_corpus([*anchors, repeated, repeated])
        self._set_source([*anchors, repeated, repeated + "Bổ sung"])

        report = fill_article_titles(self.corpus, self.source, 0, dry_run=True)

        self.assertEqual([item.status for item in report.articles[-2:]], ["ambiguous", "ambiguous"])

    def test_rejects_mismatched_heading_counts_before_writing(self) -> None:
        self._set_corpus(["Một.", "", "Hai."])
        original = self.corpus.read_bytes()
        first_article = "THÔNG TƯ\n\nQUY ĐỊNH THỬ\n\nĐiều 1. Tiêu đề một\nMột.\n"
        two_headings = first_article + "Điều 2. Tiêu đề hai\nHai.\n"
        four_headings = two_headings + "Điều 3. Tiêu đề ba\nBa.\nĐiều 4. Tiêu đề bốn\nBốn.\n"

        for count, text in [(0, ""), (2, two_headings), (4, four_headings)]:
            with self.subTest(headings=count):
                self.source.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, f"source has {count} headings, corpus has 3 article records",
                ):
                    fill_article_titles(self.corpus, self.source, 0)
                self.assertEqual(self.corpus.read_bytes(), original)

    def test_single_document_fills_unique_exact_matches_above_80_percent(self) -> None:
        bodies = [f"Nội dung riêng của nhóm {number}." for number in range(10)]
        self._set_corpus(bodies)
        self._set_source(["Nội dung đầu chỉ có ở nguồn.", *bodies[:9], bodies[9] + " Bổ sung."])
        original = self.corpus.read_bytes()

        batch = fill_document_titles(self.corpus, {0: self.source})
        self.assertIsInstance(batch[0], ValueError)
        self.assertEqual(self.corpus.read_bytes(), original)

        report = fill_article_titles(self.corpus, self.source, 0)

        self.assertEqual((report.heading_count, report.exact_match_count), (11, 9))
        self.assertEqual([item.status for item in report.articles], ["filled"] * 9 + ["missing"])
        self.assertEqual([item.source_number for item in report.articles[:9]], list(map(str, range(2, 11))))
        expected = json.loads(original)
        for number, article in enumerate(expected[0]["content"][:9], 2):
            article["article_title"] = f"Tiêu đề {number}"
        self.assertEqual(json.loads(self.corpus.read_bytes()), expected)

    def test_single_document_rejects_unequal_counts_at_exactly_80_percent(self) -> None:
        bodies = [f"Nội dung riêng của nhóm {number}." for number in range(9)]
        self._set_corpus(bodies)
        self._set_source([*bodies[:8], "Nội dung mới một.", "Nội dung mới hai."])
        original = self.corpus.read_bytes()

        with self.assertRaisesRegex(ValueError, "Exact matches: 8/10, require more than 80%"):
            fill_article_titles(self.corpus, self.source, 0)

        self.assertEqual(self.corpus.read_bytes(), original)

    def test_easy_cli_fills_by_position_after_one_regular_match(self) -> None:
        self._set_corpus(["Điều khớp.", "Một.", "Hai.", "Ba."])
        self._set_source(["Điều khớp.", "Thân khác.", "Thân khác.", "Thân khác."])
        documents = json.loads(self.corpus.read_bytes())
        documents[0]["content"][0]["article_title"] = "Tiêu đề 1"
        documents[0]["content"][3]["article_title"] = "Tiêu đề nhập tay"
        self.corpus.write_text(json.dumps(documents, ensure_ascii=False), encoding="utf-8")
        original = self.corpus.read_bytes()
        remain = self.corpus.with_name("remain.txt")
        remain.write_text("0\n", encoding="utf-8")

        script = Path(__file__).resolve().parents[1] / "scripts" / "fill_article_titles.py"
        command = [sys.executable, str(script), "0", "--source-dir", str(self.source.parent),
                   "--corpus", str(self.corpus)]
        preview = subprocess.run([*command, "--dry-run", "easy"], check=True, capture_output=True, text=True)
        self.assertEqual(self.corpus.read_bytes(), original)
        self.assertIn("aid=11 | already_set | Điều 1.", preview.stdout)
        self.assertIn("aid=12 | would_fill | Điều 2. Tiêu đề 2 | positional (easy)", preview.stdout)
        self.assertIn("aid=14 | conflict | Điều 4. Tiêu đề 4 | positional (easy)", preview.stdout)

        subprocess.run([*command, "easy"], check=True, capture_output=True, text=True)
        documents[0]["content"][1]["article_title"] = "Tiêu đề 2"
        documents[0]["content"][2]["article_title"] = "Tiêu đề 3"
        self.assertEqual(json.loads(self.corpus.read_bytes()), documents)
        self.assertEqual(remain.read_text(), "0\n")

    def test_easy_requires_equal_counts_and_a_regular_match_at_the_same_position(self) -> None:
        self._set_corpus(["Một.", "Hai.", "Ba.", "Bốn."])
        original = self.corpus.read_bytes()
        cases = (
            (["Một.", "Hai.", "Ba.", "Bốn.", "Năm."], "Article count mismatch"),
            (["Khác một.", "Khác hai.", "Khác ba.", "Khác bốn."], "at least one title matched"),
            (["Một.", "Ba.", "Hai.", "Bốn."], "at a different position"),
        )
        for source, message in cases:
            with self.subTest(message=message):
                self._set_source(source)
                with self.assertRaisesRegex(ValueError, message):
                    fill_article_titles(self.corpus, self.source, 0, easy=True)
                self.assertEqual(self.corpus.read_bytes(), original)

    def test_easy_counts_body_only_articles_as_filled_with_a_blank_title(self) -> None:
        self._set_corpus([
            "Thân điều khớp với nguồn.",
            "Thông tư có hiệu lực\n từ ngày ký.",
            "Trách nhiệm thi hành.\n1. Cơ quan chịu trách nhiệm.",
        ])
        self.source.write_text(
            "THÔNG TƯ\nTÊN VĂN BẢN\n\nĐiều 1. Phạm vi\nThân điều khớp với nguồn.\n"
            "Điều 2. Thông tư có hiệu lực từ ngày ký.\nĐiều 3. Trách nhiệm thi hành.\n",
            encoding="utf-8",
        )

        report = fill_article_titles(self.corpus, self.source, 0, easy=True)
        self.assertTrue(report.is_complete)
        self.assertEqual(report.articles[1].status, "filled")
        self.assertEqual(report.articles[1].title, "")
        articles = json.loads(self.corpus.read_bytes())[0]["content"]
        self.assertEqual([article["article_title"] for article in articles], ["Phạm vi", "", "Trách nhiệm thi hành."])
        self.assertEqual(articles[1]["content_Article"], "Thông tư có hiệu lực\n từ ngày ký.")

        saved = self.corpus.read_bytes()
        repeated = fill_article_titles(self.corpus, self.source, 0, easy=True)
        self.assertEqual(repeated.articles[1].status, "filled")
        self.assertFalse(repeated.has_changes)
        self.assertEqual(self.corpus.read_bytes(), saved)

    def test_missing_cli_runs_easy_only_for_listed_ids(self) -> None:
        directory = self.corpus.parent
        self._set_corpus(["Nội dung khớp.", "Điều này có hiệu lực ngay.", "Một.", "Hai."])
        self.source.write_text(
            "Điều 1. Phạm vi\nNội dung khớp.\nĐiều 2. Điều này có hiệu lực ngay.\n"
            "Điều 3. Tiêu đề mới\nThân khác.\nĐiều 4. Tổ chức thực hiện\nThân khác.\n",
            encoding="utf-8",
        )
        (directory / "1.txt").write_bytes(self.source.read_bytes())
        ids_file = directory / "missing.txt"
        ids_file.write_text("0\n1\n0\n", encoding="utf-8")
        original = self.corpus.read_bytes()
        script = Path(__file__).resolve().parents[1] / "scripts" / "fill_missing_titles.py"
        command = [sys.executable, str(script), "--ids-file", str(ids_file), "--source-dir", str(directory),
                   "--corpus", str(self.corpus)]

        preview = subprocess.run([*command, "--dry-run"], capture_output=True, text=True)
        self.assertIn("0.txt | would fill=3 | positional=2 | blank=1", preview.stdout)
        self.assertEqual(self.corpus.read_bytes(), original)
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("1.txt | skipped | Article count mismatch", result.stdout)
        self.assertIn("Documents updated=1 | skipped=1", result.stdout)
        self.assertEqual(ids_file.read_text(), "0\n1\n0\n")

        expected = json.loads(original)
        for article, title in zip(expected[0]["content"], ["Phạm vi", "", "Tiêu đề mới", "Tổ chức thực hiện"], strict=True):
            article["article_title"] = title
        self.assertEqual(json.loads(self.corpus.read_bytes()), expected)

    def test_range_saves_valid_documents_and_reports_skipped_sources(self) -> None:
        self._set_corpus(["Một.", "Hai."])
        self._set_source(["Một."])
        original = json.loads(self.corpus.read_bytes())
        original.append(original[1] | {"id": 2, "law_id": "C", "content": [original[1]["content"][0].copy()]})
        self.corpus.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
        original_bytes = self.corpus.read_bytes()
        second_source = self.source.with_name("1.txt")
        second_source.write_text("Điều 1. Tiêu đề hợp lệ\nMột.\n", encoding="utf-8")
        sources = {0: self.source, 1: second_source, 2: self.source.with_name("2.txt")}

        preview = fill_document_titles(self.corpus, sources, dry_run=True)
        self.assertEqual(self.corpus.read_bytes(), original_bytes)
        reports = fill_document_titles(self.corpus, sources)

        self.assertIsInstance(reports[0], ValueError)
        self.assertIn("Article count mismatch", str(reports[0]))
        self.assertIsInstance(reports[2], FileNotFoundError)
        self.assertEqual(preview[1], reports[1])
        original[1]["content"][0]["article_title"] = "Tiêu đề hợp lệ"
        self.assertEqual(json.loads(self.corpus.read_bytes()), original)

    def test_remaining_cli_saves_only_complete_documents(self) -> None:
        directory = self.corpus.parent
        documents = [
            {"id": doc_id, "law_id": str(doc_id), "law_name": "", "content": [
                {"aid": doc_id, "article_title": "", "content_Article": "Nội dung chuẩn."},
            ]}
            for doc_id in (2156, 180, 181, 182, 183, 184, 185)
        ]
        documents[3]["content"].append({"aid": 5000, "article_title": "", "content_Article": "Một nội dung khác."})
        documents[-1]["content"][0]["article_title"] = "Tiêu đề đã nhập"
        self.corpus.write_text(json.dumps(documents, ensure_ascii=False), encoding="utf-8")
        source = "THÔNG TƯ\nTÊN VĂN BẢN\n\nĐiều 1. Tiêu đề mới\nNội dung chuẩn.\n"
        for doc_id in (180, 181, 184, 185, 2156):
            (directory / f"{doc_id}.txt").write_text(source, encoding="utf-8")
        second_article = "\nĐiều 2. Tiêu đề thứ hai\nBan hành quyết định.\n"
        (directory / "182.txt").write_text(source + second_article, encoding="utf-8")
        (directory / "184.txt").write_text(source + second_article, encoding="utf-8")

        script = Path(__file__).resolve().parents[1] / "scripts" / "fill_remaining_titles.py"
        command = [sys.executable, str(script), "--corpus", str(self.corpus), "--source-dir", str(directory)]
        first = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertEqual(first.stdout, "181.txt\n2156.txt\n")
        self.assertEqual((directory / "remain.txt").read_text(), "182\n183\n184\n185\n")
        for document in documents:
            if document["id"] in {181, 2156}:
                document["law_name"] = "TÊN VĂN BẢN"
                document["content"][0]["article_title"] = "Tiêu đề mới"
        self.assertEqual(json.loads(self.corpus.read_bytes()), documents)

        second = subprocess.run(command, check=True, capture_output=True, text=True)
        self.assertEqual(second.stdout, "")
        self.assertEqual((directory / "remain.txt").read_text(), "182\n183\n184\n185\n")

    def test_reads_heading_with_no_space_after_period(self) -> None:
        self._set_corpus(["Theo quy định sau:\nĐiều 16.1 về thông tin báo cáo."])
        self.source.write_text(
            "Điều 1.Phạm vi điều chỉnh\nTheo quy định sau:\nĐiều 16.1 về thông tin báo cáo.\n",
            encoding="utf-8",
        )

        report = fill_article_titles(self.corpus, self.source, 0, dry_run=True)

        self.assertEqual(report.articles[0].status, "filled")
        self.assertEqual(report.articles[0].title, "Phạm vi điều chỉnh")

    def test_reads_decomposed_vietnamese_headings(self) -> None:
        self._set_corpus(["Nội dung thứ nhất.", "Nội dung thứ hai."])
        self.source.write_text(
            normalize("NFD", "Điều 1. Phạm vi điều chỉnh\nNội dung thứ nhất.\n"
                      "Chương II\nNỘI DUNG\nĐiều 2. Đối tượng áp dụng\nNội dung thứ hai.\n"),
            encoding="utf-8",
        )

        report = fill_article_titles(self.corpus, self.source, 0, dry_run=True)

        self.assertEqual(report.exact_match_count, 2)
        self.assertEqual([item.title for item in report.articles], ["Phạm vi điều chỉnh", "Đối tượng áp dụng"])

    def test_keeps_suffixed_heading_inside_preceding_article_body(self) -> None:
        first_body = "Sửa đổi, bổ sung như sau:\nĐiều 1a. Quy định bổ sung\nNội dung được bổ sung."
        self._set_corpus([first_body, "Nội dung điều hai."])
        self.source.write_text(
            f"Điều 1. Sửa đổi, bổ sung\n{first_body}\n\nĐiều 2. Hiệu lực thi hành\nNội dung điều hai.\n",
            encoding="utf-8",
        )

        report = fill_article_titles(self.corpus, self.source, 0, dry_run=True)

        self.assertEqual((report.heading_count, report.exact_match_count), (2, 2))
        self.assertEqual([item.source_number for item in report.articles], ["1", "2"])

    def test_preserves_manually_entered_document_name(self) -> None:
        self._set_corpus(["Một."])
        documents = json.loads(self.corpus.read_text(encoding="utf-8"))
        documents[0]["law_name"] = "Tên đã nhập"
        documents[0]["content"][0]["article_title"] = "Tiêu đề một"
        self.corpus.write_text(json.dumps(documents, ensure_ascii=False), encoding="utf-8")
        self.source.write_text(
            "NGHỊ ĐỊNH\nQUY ĐỊNH KHÁC\n\nĐiều 1. Tiêu đề một\nMột.\n",
            encoding="utf-8",
        )
        original = self.corpus.read_bytes()

        report = fill_article_titles(self.corpus, self.source, 0)

        self.assertEqual(report.law_name_status, "conflict")
        self.assertEqual(report.law_name, "QUY ĐỊNH KHÁC")
        self.assertEqual(self.corpus.read_bytes(), original)

    def test_does_not_read_preamble_or_section_as_document_name(self) -> None:
        self.assertIsNone(extract_law_name("THÔNG TƯ\n\nCĂN CỨ LUẬT NGÂN HÀNG\n"))
        self.assertIsNone(extract_law_name("THÔNG TƯ\n\nI. PHẠM VI ÁP DỤNG\n"))
