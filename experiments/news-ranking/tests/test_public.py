import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import check
from materialize import render


class PublicTest(unittest.TestCase):
    def test_published_results(self):
        check.check()

    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            render(root)
            sys.path.insert(0, tmp)
            import v3

            v3.ROOT = root
            v3.synthetic(False)
            v3.synthetic(True)
            (score,) = (root / "smoke").glob("*.npy")
            data = score.read_bytes()
            score.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                v3.synthetic(True)

    def test_bad_gap(self):
        from unittest.mock import patch

        original = check.table

        def changed(name, keys):
            data = original(name, keys)
            if name == "curves":
                data[("mind", "xgb", "F0", "10")]["gap"] = "0.5"
            return data

        with patch.object(check, "table", changed), self.assertRaises(ValueError):
            check.check()

    def test_duplicate_job(self):
        from unittest.mock import patch

        original = check.load

        def changed(name):
            data = original(name)
            if name == "manifest.public.json":
                data[1] = data[0]
            return data

        with patch.object(check, "load", changed), self.assertRaises(ValueError):
            check.check()

    def test_worker_checkpoint(self):
        import os
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            render(root)
            program = Path(__file__).with_name("worker_fixture.py")
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([tmp, str(check.HERE)]))
            subprocess.run([sys.executable, str(program), tmp], check=True, env=env)
