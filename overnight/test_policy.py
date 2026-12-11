import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from policy import replay, HERE


class SelectorTests(unittest.TestCase):
    def test_archive(self):
        with contextlib.redirect_stdout(io.StringIO()):
            selected, fixed = replay(HERE.parent / "sample/selector.jsonl")
        self.assertAlmostEqual(selected, 1479.74, places=2)
        self.assertAlmostEqual(min(fixed.values()), 1500.09, places=2)

    def test_rejects_bad_trials(self):
        rows = (HERE.parent / "sample/selector.jsonl").read_text().splitlines()
        changed = json.loads(rows[1])
        changed["rows"][0] = (
            changed["rows"][0].rsplit(",", 1)[0]
            + ",0 "
            + changed["rows"][0].rsplit(",", 1)[1].split(" ", 1)[1]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            for bad in (
                rows[:-1],
                rows + [rows[1]],
                [rows[0], json.dumps(changed), *rows[2:]],
            ):
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    replay(path)
