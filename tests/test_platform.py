"""CPU regressions for relocatable profiles and conservative lifecycle handling."""
import json
import errno
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import platform_lib
from platform_lib import configuration, reference_path, split_segments
import ttsctl


class PlatformTests(unittest.TestCase):
    def test_relative_paths_follow_release_root(self):
        with tempfile.TemporaryDirectory(prefix='tts release ') as directory:
            root = Path(directory)
            (root / 'versions.json').write_text(json.dumps({'versions': {'2': {
                'source': 'sources/runtime', 'model': 'models/2', 'python': 'envs/test/bin/python',
                'reference': 'references/my voice.wav', 'port': 18201}}}))
            with patch.object(platform_lib, 'ROOT', root), patch.dict(os.environ, {}, clear=True):
                cfg = configuration('2')
            for key, relative in [('source', 'sources/runtime'), ('model', 'models/2'),
                                  ('python', 'envs/test/bin/python'), ('reference', 'references/my voice.wav')]:
                self.assertEqual(cfg[key], str(root / relative))

    def test_config_override_merges_profile_and_handles_spaces(self):
        with tempfile.TemporaryDirectory(prefix='tts override ') as directory:
            root = Path(directory)
            (root / 'versions.json').write_text(json.dumps({'versions': {'2': {
                'source': 'sources/runtime', 'model': 'models/2', 'python': 'envs/test/bin/python',
                'reference': 'references/reference.wav', 'port': 18201}}}))
            (root / 'local config.json').write_text(json.dumps({'versions': {'2': {
                'reference': 'voices/my reference.wav', 'port': 19201, 'cuda_home': '/opt/cuda toolkit'}}}))
            with patch.object(platform_lib, 'ROOT', root), patch.dict(os.environ, {'INDEX_TTS_CONFIG': 'local config.json'}):
                cfg = configuration('2')
            self.assertEqual(cfg['model'], str(root / 'models/2'))
            self.assertEqual(cfg['reference'], str(root / 'voices/my reference.wav'))
            self.assertEqual(cfg['port'], 19201)
            self.assertEqual(cfg['cuda_home'], '/opt/cuda toolkit')

    def test_missing_reference_gives_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, 'reference.*INDEX_TTS_CONFIG'):
                reference_path({'reference': str(Path(directory) / 'missing.wav')})

    def test_environment_preserves_override_after_child_cwd_changes(self):
        cfg = configuration('2')
        with patch.dict(os.environ, {'INDEX_TTS_CONFIG': 'local config.json'}, clear=True):
            env = ttsctl.environment(cfg)
        self.assertEqual(env['INDEX_TTS_CONFIG'], str(platform_lib.ROOT / 'local config.json'))
        self.assertNotIn('CUDA_HOME', env)
        self.assertNotIn('toolchains', env['PATH'])

    def test_optional_toolchains_are_profile_scoped(self):
        cfg = dict(configuration('1.5'), cuda_home='/opt/cuda toolkit', ffmpeg_lib='/opt/ffmpeg lib')
        with patch.dict(os.environ, {}, clear=True):
            env = ttsctl.environment(cfg)
        self.assertEqual(env['CUDA_HOME'], '/opt/cuda toolkit')
        self.assertIn('/opt/cuda toolkit/bin', env['PATH'])
        self.assertEqual(env['LD_LIBRARY_PATH'], '/opt/ffmpeg lib')

    def test_missing_checks_files_without_migration_markers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = {'python': str(root / 'python'), 'source': str(root / 'source'),
                   'model': str(root / 'model'), 'reference': str(root / 'reference.wav')}
            (root / 'python').touch(mode=0o755)
            (root / 'source').mkdir()
            (root / 'model').mkdir()
            (root / 'reference.wav').touch()
            self.assertEqual(ttsctl.missing(cfg), [])

    def test_empty_model_directory_does_not_pass_prerequisites(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = {'version': '2', 'python': str(root / 'python'), 'source': str(root / 'source'),
                   'model': str(root / 'model'), 'reference': str(root / 'reference.wav')}
            (root / 'python').touch(mode=0o755)
            (root / 'source').mkdir()
            (root / 'model').mkdir()
            (root / 'reference.wav').touch()
            self.assertIn('model/config.yaml', ttsctl.missing(cfg))
            self.assertIn('model/gpt/config.json', ttsctl.missing(cfg))

    def test_smoke_and_benchmark_require_reference_before_network(self):
        import benchmark
        cfg = dict(configuration('2'), reference='/nonexistent/reference.wav')
        with patch.object(ttsctl, 'configuration', return_value=cfg), patch('http.client.HTTPConnection') as connection:
            with self.assertRaisesRegex(FileNotFoundError, 'reference audio is required'):
                ttsctl.smoke('2')
            connection.assert_not_called()
        with patch.object(benchmark, 'configuration', return_value=cfg), patch('http.client.HTTPConnection') as connection:
            with self.assertRaisesRegex(FileNotFoundError, 'reference audio is required'):
                benchmark.main('2', 1, [1])
            connection.assert_not_called()

    def test_stop_does_not_signal_reused_or_missing_pid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'runtime').mkdir()
            record = root / 'runtime/2.json'
            for saved_ticks, current_ticks in [('old', 'new'), (None, None)]:
                record.write_text(json.dumps({'pid': 12345, 'start_ticks': saved_ticks}))
                with patch.object(ttsctl, 'ROOT', root), patch.object(ttsctl, 'identity', return_value=current_ticks), patch('os.killpg') as kill:
                    ttsctl.stop('2')
                    kill.assert_not_called()

    def test_start_refuses_occupied_port_before_launch(self):
        cfg = configuration('2')
        with tempfile.TemporaryDirectory() as directory, patch.object(ttsctl, 'ROOT', Path(directory)), patch('socket.socket') as socket_factory:
            socket_factory.return_value.__enter__.return_value.bind.side_effect = OSError(errno.EADDRINUSE, 'Address already in use')
            with patch.object(ttsctl, 'configuration', return_value=cfg), patch.object(ttsctl, 'missing', return_value=[]), patch.object(ttsctl, 'status', return_value={'running': False}), patch('subprocess.Popen') as popen:
                with self.assertRaisesRegex(RuntimeError, 'port already used'):
                    ttsctl.start('2')
                popen.assert_not_called()

    def test_profiles_and_segments(self):
        profiles = [configuration(v) for v in ['1.5', '2', '2.5']]
        self.assertEqual(len({p['port'] for p in profiles}), 3)
        self.assertEqual(len({p['model'] for p in profiles}), 3)
        self.assertNotEqual(profiles[0]['python'], profiles[2]['python'])
        for text in ['', '你好，欢迎使用语音合成。', '长' * 180, '第一句话。第二句话，第三句！末尾', '，。！？', 'line one\nline two']:
            self.assertEqual(''.join(split_segments(text)), text)
        with self.assertRaises(ValueError):
            split_segments('文本', first=0)

    def test_benchmark_quantile_and_errors(self):
        from benchmark import quantile, summarize
        self.assertAlmostEqual(quantile([1, 2, 3, 4], .95), 3.85)
        self.assertIsNone(quantile([], .5))
        self.assertEqual(summarize([{'ok': False, 'error': 'timeout'}])['errors'], ['timeout'])


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack
        from unittest.mock import Mock
        self.context = ExitStack()
        self.addCleanup(self.context.close)
        self.root = Path(self.context.enter_context(tempfile.TemporaryDirectory()))
        self.cfg = configuration('2')
        self.context.enter_context(patch.object(ttsctl, 'ROOT', self.root))
        self.context.enter_context(patch.object(ttsctl, 'configuration', return_value=self.cfg))
        self.context.enter_context(patch.object(ttsctl, 'missing', return_value=[]))
        self.context.enter_context(patch.object(ttsctl, 'emit'))
        self.context.enter_context(patch('socket.socket'))
        self.context.enter_context(patch('subprocess.check_output', return_value='50000\n'))
        self.process = Mock(pid=12345, returncode=None)
        self.process.poll.return_value = None
        self.popen = self.context.enter_context(patch('subprocess.Popen', return_value=self.process))
        self.identity = self.context.enter_context(patch.object(ttsctl, 'identity', return_value='ticks'))
        self.health = self.context.enter_context(patch.object(ttsctl, 'health', return_value=True))
        self.kill = self.context.enter_context(patch('os.killpg'))

    def record(self, **overrides):
        saved = {'pid': 12345, 'start_ticks': 'ticks', 'port': self.cfg['port'],
                 'profile_fingerprint': platform_lib.profile_fingerprint(self.cfg)}
        saved.update(overrides)
        ttsctl.write_json(self.root / 'runtime/2.json', saved)
        return saved

    def test_start_persists_actual_profile_and_port(self):
        ttsctl.start('2')
        saved = json.loads((self.root / 'runtime/2.json').read_text())
        self.assertEqual(saved['profile_fingerprint'], platform_lib.profile_fingerprint(self.cfg))
        self.assertEqual(saved['port'], self.cfg['port'])
        self.assertTrue(ttsctl.status('2')['running_profile_matches'])

    def test_start_reuses_only_matching_live_profile(self):
        self.record()
        ttsctl.start('2')
        self.popen.assert_not_called()
        self.kill.assert_not_called()

    def test_changed_or_legacy_profile_is_reported_and_refused(self):
        for fingerprint in ['older-profile', None]:
            self.record(profile_fingerprint=fingerprint, port=19123)
            result = ttsctl.status('2')
            self.assertTrue(result['running'])
            self.assertFalse(result['running_profile_matches'])
            self.assertEqual(result['running_port'], 19123)
            with self.assertRaisesRegex(RuntimeError, 'different profile.*stop 2'):
                ttsctl.start('2')
        self.popen.assert_not_called()
        self.kill.assert_not_called()

    def test_stop_still_targets_owned_process_after_profile_change(self):
        self.record(profile_fingerprint='older-profile')
        self.kill.side_effect = lambda *_: setattr(self.identity, 'return_value', None)
        ttsctl.stop('2')
        self.kill.assert_called_once_with(12345, ttsctl.signal.SIGTERM)

    def test_concurrent_start_and_stop_cannot_enter_same_version(self):
        with ttsctl.lifecycle_lock('2'):
            for operation in [ttsctl.start, ttsctl.stop]:
                with self.assertRaisesRegex(RuntimeError, 'lifecycle operation.*in progress'):
                    operation('2')
            # Independent versions have independent locks.
            with ttsctl.lifecycle_lock('1.5'):
                pass
        self.popen.assert_not_called()
        self.kill.assert_not_called()
        # The lock releases after normal exit and can be acquired again.
        with ttsctl.lifecycle_lock('2'):
            pass

    def test_failed_launch_cleanup_targets_local_process_not_runtime_record(self):
        def fail_health(_):
            self.record(pid=67890, start_ticks='other ticks')
            raise RuntimeError('startup probe failed')
        self.health.side_effect = fail_health
        self.kill.side_effect = lambda *_: setattr(self.identity, 'return_value', None)
        with self.assertRaisesRegex(RuntimeError, 'startup probe failed'):
            ttsctl.start('2')
        self.kill.assert_called_once_with(12345, ttsctl.signal.SIGTERM)
        saved = json.loads((self.root / 'runtime/2.json').read_text())
        self.assertEqual(saved['pid'], 67890)
        with ttsctl.lifecycle_lock('2'):
            pass

    def enable_audio_probes(self):
        import benchmark
        reference = self.root / 'reference.wav'
        reference.write_bytes(b'caller supplied reference')
        self.cfg['reference'] = str(reference)
        self.context.enter_context(patch.object(benchmark, 'ROOT', self.root))
        self.context.enter_context(patch.object(benchmark, 'configuration', return_value=self.cfg))
        connection = self.context.enter_context(patch('http.client.HTTPConnection'))
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{}'
        response.read1.side_effect = [b'\x01\x00', b'']
        return benchmark, connection

    def test_audio_probes_reject_unowned_or_mismatched_service_before_http(self):
        benchmark, connection = self.enable_audio_probes()
        for overrides in [{'profile_fingerprint': 'old profile'}, {'port': 19321}, {'start_ticks': 'reused pid'}]:
            self.record(**overrides)
            for probe in [lambda: ttsctl.smoke('2'), lambda: benchmark.main('2', 1, [1])]:
                with self.assertRaisesRegex(RuntimeError, 'running profile'):
                    probe()
        connection.assert_not_called()
        self.assertFalse((self.root / 'state').exists())
        self.assertFalse((self.root / 'results').exists())

    def test_smoke_does_not_certify_process_changed_during_response(self):
        _, connection = self.enable_audio_probes()
        self.record()
        connection.return_value.close.side_effect = lambda: self.record(pid=67890)
        with self.assertRaisesRegex(RuntimeError, 'running profile'):
            ttsctl.smoke('2')
        self.assertFalse((self.root / 'state/validation/2.json').exists())

    def test_matching_smoke_records_captured_launch_identity(self):
        self.enable_audio_probes()
        self.record()
        ttsctl.smoke('2')
        report = json.loads((self.root / 'state/validation/2.json').read_text())
        self.assertTrue(report['ok'])
        self.assertEqual(report['launch']['pid'], 12345)
        self.assertEqual(report['profile_fingerprint'], platform_lib.profile_fingerprint(self.cfg))

    def test_benchmark_invalidates_report_if_profile_changes_during_request(self):
        benchmark, _ = self.enable_audio_probes()
        self.record()
        self.context.enter_context(patch('threading.Thread'))
        def changed_request(*args, **kwargs):
            self.record(profile_fingerprint='changed profile')
            return {'ok': False, 'error': 'request failed'}, b''
        self.context.enter_context(patch.object(benchmark, 'request', side_effect=changed_request))
        with self.assertRaisesRegex(RuntimeError, 'running profile'):
            benchmark.main('2', 1, [1])
        reports = list((self.root / 'results/concurrency').rglob('results.json'))
        self.assertEqual(len(reports), 1)
        report = json.loads(reports[0].read_text())
        self.assertNotIn('profile_fingerprint', report)
        self.assertFalse(report['profile_verified'])
        marker = json.loads((self.root / 'state/benchmark-2.json').read_text())
        self.assertEqual(marker['phase'], 'failed')
