"""Synthetic registry tests; no native pySCENIC or real resources required."""
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

import pandas as pd

from sctidy.sc_regulon_resources import create_resource_db, register_resources, query_resources


class ResourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db = self.root / "resources.sqlite"
        create_resource_db(self.db)
        self.path = self.root / "hg38_fixture.feather"
        # An envelope fixture is not a native Arrow validity fixture.
        self.path.write_bytes(b"ARROW1" + b"synthetic" * 4 + b"ARROW1")
        self.record = dict(species="human", assembly="hg38", resource_kind="ranking",
                           path=self.path, window="500bp_up_100bp_down", version="fixture",
                           source_url=None, source_date=None)

    def register(self, **changes):
        register_resources(self.db, [dict(self.record, **changes)])

    def test_empty_and_limit_zero(self):
        frame = query_resources(self.db)
        self.assertIsInstance(frame, pd.DataFrame)
        self.assertEqual(len(frame), 0)
        self.register()
        self.assertEqual(len(query_resources(self.db, limit=0)), 0)
        self.assertEqual(str(frame.hash_verified.dtype), "boolean")

    def test_duplicate_and_no_source_changes(self):
        before = self.path.read_bytes(), self.path.stat()
        self.register()
        original_db = self.db.read_bytes()
        self.register()
        self.assertEqual(original_db, self.db.read_bytes())
        frame = query_resources(self.db)
        self.assertEqual(len(frame), 1)
        self.assertTrue(pd.isna(frame.hash_verified.iloc[0]))
        self.assertEqual(frame.license_status.iloc[0], "unverified")
        self.assertEqual(frame.sha256.iloc[0], hashlib.sha256(before[0]).hexdigest())
        self.assertTrue(query_resources(self.db, verify_hash=True).hash_verified.iloc[0])
        after = self.path.stat()
        self.assertEqual(self.path.read_bytes(), before[0])
        self.assertEqual((after.st_mode, after.st_mtime_ns), (before[1].st_mode, before[1].st_mtime_ns))

    def test_conflicting_bytes(self):
        self.register()
        data = self.path.read_bytes().replace(b"synthetic", b"different")
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.register()
        # Size-only availability does not establish current hash equality.
        self.assertTrue(pd.isna(query_resources(self.db).hash_verified.iloc[0]))
        with self.assertRaisesRegex(ValueError, "SHA256"):
            query_resources(self.db, verify_hash=True)

    def test_conflicting_path_and_metadata(self):
        self.register()
        other = self.root / "other.feather"
        other.write_bytes(self.path.read_bytes())
        for changes in ({"path": other}, {"source_url": "https://example.org/a"}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "Conflicting"):
                self.register(**changes)

    def test_validation_rollback(self):
        before = self.db.read_bytes()
        with self.assertRaises(FileNotFoundError):
            register_resources(self.db, [self.record, dict(self.record, path=self.root / "missing")])
        self.assertEqual(before, self.db.read_bytes())
        self.assertTrue(query_resources(self.db).empty)

    def test_transaction_rollback(self):
        self.register()
        before = self.db.read_bytes()
        mouse = self.root / "mm10_fixture.feather"
        mouse.write_bytes(self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            register_resources(self.db, [dict(self.record, species="mouse", assembly="mm10", path=mouse),
                                         dict(self.record, source_url="https://example.org/conflict")])
        self.assertEqual(before, self.db.read_bytes())
        self.assertEqual(len(query_resources(self.db)), 1)

    def test_invalid_metadata(self):
        cases = [dict(species="rat"), dict(assembly="mm10"), dict(resource_kind="result"),
                 dict(version=""), dict(window=None), dict(source_date="2024-02-30"),
                 dict(source_date="20240101"), dict(source_url="file:///tmp/a"),
                 dict(source_url="https://user:password@example.org/x"),
                 dict(expected_sha256="x"), dict(expected_sha256="0" * 64),
                 dict(license_status="verified")]
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises((ValueError, TypeError)):
                self.register(**changes)
        for invalid in ([], {}, None, [None]):
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, TypeError)):
                register_resources(self.db, invalid)
        self.assertTrue(query_resources(self.db).empty)

    def test_missing_empty_partial_wrong_envelope(self):
        for name, data in (("empty.feather", b""), ("x.feather.part", b"ARROW1" * 3),
                           ("bad.feather", b"not arrow"), ("short.feather", b"ARROW1abc"),
                           ("mm10_wrong.feather", self.path.read_bytes())):
            path = self.root / name
            path.write_bytes(data)
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.register(path=path)
        with self.assertRaises(FileNotFoundError):
            self.register(path=self.root / "absent.feather")

    def test_query_validation(self):
        for key, values in {"verify_hash": [0, 1, None, "false"], "limit": [-1, True, 1.0],
                            "species": ["Human", "rat"], "assembly": ["hg19"],
                            "resource_kind": ["results"]}.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises((ValueError, TypeError)):
                    query_resources(self.db, **{key: value})
        with self.assertRaises(ValueError):
            query_resources(self.db, species="human", assembly="mm10")

    def test_query_missing_size_and_selected_only(self):
        self.register()
        self.path.unlink()
        self.assertTrue(query_resources(self.db, species="mouse").empty)
        with self.assertRaises(FileNotFoundError):
            query_resources(self.db)
        self.path.write_bytes(b"ARROW1" + b"x" * 80 + b"ARROW1")
        with self.assertRaisesRegex(ValueError, "size"):
            query_resources(self.db)

    def test_text_resource_kinds_and_filters(self):
        for kind in ("tf", "motif_annotations"):
            p = self.root / (kind + ".tbl")
            p.write_text("unmodified reference fixture\n")
            self.register(resource_kind=kind, path=p, window=None)
        self.assertEqual(len(query_resources(self.db, species="human", assembly="hg38")), 2)
        self.assertEqual(len(query_resources(self.db, resource_kind="tf", limit=1)), 1)

    def test_database_creation_explicit_and_no_overwrite(self):
        before = self.db.read_bytes()
        with self.assertRaises(FileExistsError):
            create_resource_db(self.db)
        self.assertEqual(before, self.db.read_bytes())
        missing = self.root / "absent.sqlite"
        with self.assertRaises(FileNotFoundError):
            query_resources(missing)
        self.assertFalse(missing.exists())
        with self.assertRaises(FileNotFoundError):
            register_resources(missing, [self.record])
        self.assertFalse(missing.exists())
        other = self.root / "other.sqlite"
        with sqlite3.connect(other) as con:
            con.execute("CREATE TABLE unrelated(x)")
        with self.assertRaisesRegex(ValueError, "schema"):
            query_resources(other)


if __name__ == "__main__":
    unittest.main()
