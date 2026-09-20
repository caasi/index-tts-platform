import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/assets.py'


class AssetsTests(unittest.TestCase):
    def load(self):
        self.assertTrue(SCRIPT.is_file(), 'asset verifier must exist')
        spec = importlib.util.spec_from_file_location('source_assets', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_verified_copy_and_corruption_refusal(self):
        assets = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            supplied = root / 'input.pt'
            supplied.write_bytes(b'known public asset')
            item = {'source': 'snapshot', 'path': 'auxiliary/stats.pt',
                    'sha256': hashlib.sha256(supplied.read_bytes()).hexdigest(),
                    'bytes': supplied.stat().st_size}
            assets.install(root, item, supplied.read_bytes())
            dest = root / 'sources/snapshot/auxiliary/stats.pt'
            self.assertEqual(dest.read_bytes(), supplied.read_bytes())
            with self.assertRaises(ValueError):
                assets.install(root, item, b'wrong content')
            self.assertEqual(dest.read_bytes(), supplied.read_bytes())

    def test_rejects_paths_outside_source_root(self):
        assets = self.load()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                assets.install(Path(directory), {'source': 'snapshot', 'path': '../../escape',
                    'sha256': hashlib.sha256(b'x').hexdigest(), 'bytes': 1}, b'x')


if __name__ == '__main__':
    unittest.main()
