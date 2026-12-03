import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from drill_ir.data.vbpl_snapshot import export_vbpl_snapshot


class VbplSnapshotTest(unittest.TestCase):
    def test_export_uses_exact_bodies_to_choose_version_and_preserves_corpus(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.json"
            output = root / "out"
            article = {"aid": 10, "article_title": "", "content_Article": "Nội dung chuẩn."}
            corpus.write_text(json.dumps([
                {"id": 100, "law_id": "1/2020/NĐ-CP", "content": [article]},
                {"id": 101, "law_id": "2/2020/NĐ-CP", "content": [article]},
                {"id": 102, "law_id": "3/2020/NĐ-CP", "content": [article]},
            ]), encoding="utf-8")
            original = corpus.read_bytes()
            pq.write_table(pa.Table.from_pylist([
                {"id": candidate, "so_ky_hieu": "2/2020/NĐ-CP", "ngay_ban_hanh": "01/01/2020", "loai_van_ban": "Nghị định"}
                for candidate in ("bad", "good")
            ]), root / "metadata.parquet")
            template = "<p>NGHỊ ĐỊNH</p><p>Văn bản mẫu</p><p>Căn cứ Luật;</p><p>Điều 1. Phạm vi</p><p>{}</p>"
            pq.write_table(pa.Table.from_pylist([
                {"id": "bad", "content_html": template.format("Nội dung lệch.")},
                {"id": "good", "content_html": template.format("Nội dung chuẩn.")},
            ]), root / "content.parquet")

            counts = export_vbpl_snapshot(corpus, root, output, 101, 102, source_revision="test")

            report = json.loads((output / "vbpl-report.json").read_text())
            self.assertEqual(counts, {"exact": 1, "missing_document_number": 1})
            self.assertEqual(report["documents"][0]["source_id"], "good")
            self.assertTrue((output / "101.txt").read_text().endswith("Nội dung chuẩn.\n"))
            self.assertFalse((output / "100.txt").exists())
            self.assertEqual(corpus.read_bytes(), original)

            pq.write_table(pa.Table.from_pylist([{
                "id": 77, "document_number": "3/2020/NĐ-CP", "issuance_date": "2020-01-01", "legal_type": "Decree",
            }]), root / "legacy-metadata.parquet")
            pq.write_table(pa.Table.from_pylist([{
                "id": 77, "content": "NGHỊ ĐỊNH\nVăn bản lưu trữ\nCăn cứ Luật;\nĐiều 1. Phạm vi\nNội dung chuẩn.",
            }]), root / "legacy-content.parquet")

            counts = export_vbpl_snapshot(corpus, root, output, 101, 102, source_revision="test", include_archive=True)

            report = json.loads((output / "vbpl-report.json").read_text())
            self.assertEqual(counts, {"exact": 2})
            self.assertEqual(report["documents"][1]["source_config"], "legacy_content")
            self.assertEqual(corpus.read_bytes(), original)
