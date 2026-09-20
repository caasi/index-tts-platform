"""Source distribution boundaries, tested without models or network access."""
import importlib.util
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/release.py'


class ReleaseTests(unittest.TestCase):
    def load(self):
        self.assertTrue(SCRIPT.is_file(), 'release builder must exist')
        spec = importlib.util.spec_from_file_location('source_release', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_audit_blocks_private_files_links_and_sensitive_content(self):
        release = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'safe.py').write_text('answer = 42\n')
            (root / '.env').write_text('SAMPLE=not-a-secret\n')
            (root / 'recording.wav').write_bytes(b'RIFF')
            (root / 'link.py').symlink_to(root / 'safe.py')
            (root / 'example.py').write_text('host = "' + '192.168.' + '7.9"\n')
            report = release.audit(root)
            paths = {item['path'] for item in report['findings']}
            self.assertTrue({'.env', 'recording.wav', 'link.py', 'example.py'} <= paths)
            self.assertFalse(report['ok'])
            self.assertNotIn('192.168.' + '7.9', json.dumps(report))

    def test_external_denylist_covers_unicode_content_and_filenames(self):
        release = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'CustomerExample.txt').write_text('Example')
            (root / 'notes.md').write_text('ＣＵＳＴＯＭＥＲＥＸＡＭＰＬＥ')
            report = release.audit(root, deny_terms=['CustomerExample'])
            self.assertEqual({x['path'] for x in report['findings']}, {'CustomerExample.txt', 'notes.md'})

    def test_runtime_paths_are_rejected_without_blocking_model_source(self):
        release = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'runtime').mkdir()
            (root / 'runtime/session.json').write_text('{}')
            (root / 'sources/models').mkdir(parents=True)
            (root / 'sources/models/decoder.py').write_text('pass\n')
            report = release.audit(root)
            self.assertEqual({x['path'] for x in report['findings']}, {'runtime/session.json'})

    def test_archive_is_deterministic_and_has_verified_manifest(self):
        release = self.load()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'source'
            root.mkdir()
            (root / 'README.md').write_text('Public source\n')
            (root / 'module.py').write_text('value = 42\n')
            a, b = base / 'a.tar.gz', base / 'b.tar.gz'
            release.build(root, a)
            release.build(root, b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            with tarfile.open(a) as archive:
                members = archive.getmembers()
                self.assertTrue(all(x.uid == x.gid == 0 and not x.uname and not x.gname for x in members))
                self.assertIn('index-tts-platform/SHA256SUMS', archive.getnames())
                self.assertNotIn(str(root).encode(), a.read_bytes())
            self.assertTrue(release.verify(a)['ok'])

    def test_build_refuses_sensitive_source(self):
        release = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'source'
            root.mkdir()
            (root / '.env').write_text('SAMPLE=value')
            with self.assertRaises(ValueError):
                release.build(root, root.parent / 'bad.tar.gz')
            self.assertFalse((root.parent / 'bad.tar.gz').exists())

    def test_shared_address_space_and_credential_files_are_blocked(self):
        release = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'notes.md').write_text('host: ' + '100.120.' + '1.2')
            (root / 'credentials.json').write_text('{}')
            report = release.audit(root)
            self.assertEqual({x['path'] for x in report['findings']}, {'notes.md', 'credentials.json'})

    def test_archive_uses_exactly_the_audited_content_snapshot(self):
        release = self.load()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'source'
            root.mkdir()
            (root / 'module.py').write_text('value = 42\n')
            original_audit = release.audit
            def changing_audit(*args, **kwargs):
                result = original_audit(*args, **kwargs)
                (root / '.env').write_text('SAMPLE=changed-during-audit\n')
                (root / 'module.py').write_text('value = 99\n')
                return result
            output = root.parent / 'release.tar.gz'
            with patch.object(release, 'audit', side_effect=changing_audit):
                release.build(root, output)
            with tarfile.open(output) as archive:
                self.assertNotIn('index-tts-platform/.env', archive.getnames())
                self.assertEqual(archive.extractfile('index-tts-platform/module.py').read(), b'value = 42\n')


if __name__ == '__main__':
    unittest.main()
