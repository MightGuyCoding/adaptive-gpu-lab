"""Checks for repeatable research sweep storage."""
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

import research

ROOT = Path(__file__).parent


class ResearchIdempotencyTests(unittest.TestCase):
    def test_research_write_path_does_not_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "research.sqlite"
            shutil.copyfile(ROOT / "research.sqlite", db_path)
            version = "test-idempotency"
            batch = [dict(model="7", quant=0, policy="realistic")]
            con = sqlite3.connect(db_path)
            try:
                con.execute("""create table if not exists trials(
                    version text, phase text, result text)""")
                con.commit()
                before = con.execute("select count(*) from trials").fetchone()[0]
                research.run(con, "train", batch, version)
                first_count = con.execute(
                    "select count(*) from trials where version=? and phase='train'", (version,)).fetchone()[0]
                total_after_first = con.execute("select count(*) from trials").fetchone()[0]
                research.run(con, "train", batch, version)
                second_count = con.execute(
                    "select count(*) from trials where version=? and phase='train'", (version,)).fetchone()[0]
                total_after_second = con.execute("select count(*) from trials").fetchone()[0]
            finally:
                con.close()
            self.assertEqual(first_count, 1)
            self.assertEqual(second_count, 1)
            self.assertEqual(total_after_first, before + 1)
            self.assertEqual(total_after_second, total_after_first)


if __name__ == "__main__":
    unittest.main()
