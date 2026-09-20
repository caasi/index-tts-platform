import ast
import os
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class SourceDistributionTests(unittest.TestCase):
    def test_omni_version_is_installable_without_git_history(self):
        path = ROOT / 'sources/index-tts-2.5-vllm-omni/setup.py'
        tree = ast.parse(path.read_text())
        function = next(x for x in tree.body if isinstance(x, ast.FunctionDef)
                        and x.name == 'get_vllm_omni_version')
        def scm(**kwargs):
            if 'SETUPTOOLS_SCM_PRETEND_VERSION' in os.environ:
                return os.environ['SETUPTOOLS_SCM_PRETEND_VERSION']
            raise LookupError('no Git metadata in source archive')
        namespace = {'os': os, 'get_version': scm, 'detect_target_device': lambda: 'cuda'}
        with patch.dict(os.environ, {}, clear=True):
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
            version = namespace['get_vllm_omni_version']()
        self.assertRegex(version, r'^\d+\.\d+\.\d+(?:[.+][a-zA-Z0-9.]+)?$')


if __name__ == '__main__':
    unittest.main()
