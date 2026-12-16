import importlib.util
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from package_plan import prepare_version_hook, stale_latest_keys, wheel_identity
from wheel_contract import version_for, wheel_name, verify_wheel_version


class VersionTests(unittest.TestCase):
    def test_main_is_independent_and_uses_first_seven(self):
        sha = 'abcdef01' + '9' * 24 + '00123456'
        self.assertEqual(version_for('main', '20261102', sha), '0.dev20261102+main.abcdef0')
        self.assertEqual(version_for('v26.10.0', '20261103', sha), '26.10.0.dev20261103+abcdef0')

    def test_requested_filename_has_only_seven_commit_characters(self):
        sha = 'ea56c7ae033494c74926edda1e1ad13bf39b66ad'
        self.assertEqual(wheel_name('flash_linear_attention_npu_a5', 'v26.10.0', '20261103', sha, 'x86_64'),
                         'flash_linear_attention_npu_a5-26.10.0.dev20261103+ea56c7a-py3-none-manylinux_2_34_x86_64.whl')
        self.assertEqual(wheel_identity('flash_linear_attention_npu_a5-26.10.0.dev20261103+gea56c7a-py3-none-manylinux_2_34_x86_64.whl', 'flash_linear_attention_npu_a5'),
                         ('v26.10.0', '20261103', 'x86_64'))
        self.assertIsNone(wheel_identity('flash_linear_attention_npu_a5-26.10.0.dev20261103+ea56c7ae-py3-none-manylinux_2_34_x86_64.whl', 'flash_linear_attention_npu_a5'))

    def test_invalid_identity_is_rejected(self):
        for branch, day, sha in [('main', '20260230', 'a' * 40), ('bad', '20261102', 'a' * 40),
                                 ('main', '20261102', 'a' * 8)]:
            with self.assertRaises(ValueError):
                version_for(branch, day, sha)

    def test_filename_and_metadata_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            version = version_for('main', '20261102', 'a' * 40)
            path = Path(tmp) / wheel_name('flash_linear_attention_npu_a2', 'main', '20261102', 'a' * 40, 'aarch64')
            with zipfile.ZipFile(path, 'w') as wheel:
                wheel.writestr(f'flash_linear_attention_npu_a2-{version}.dist-info/METADATA',
                               f'Name: flash-linear-attention-npu-a2\nVersion: {version}\n')
            verify_wheel_version(path, version)
            with self.assertRaises(RuntimeError):
                verify_wheel_version(path, '0.dev20261103+main.aaaaaaa')

    def test_hook_updates_packaging_version_and_preserves_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / 'scripts').mkdir()
            path = repo / 'scripts/fla_npu_artifacts.py'
            path.write_text('import os\nfrom pathlib import Path\ndef get_package_version(repo_root: Path) -> str:\n    """Version hook."""\n    return "26.10.0"\n')
            prepare_version_hook(repo)
            original = path.read_text()
            prepare_version_hook(repo)
            self.assertEqual(path.read_text(), original)
            spec = importlib.util.spec_from_file_location('test_artifacts', path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            with patch.dict(os.environ, {'FLA_PKG_BUILD_TYPE': 'daily', 'FLA_NPU_PACKAGE_VERSION': '0.dev20261102+main.aaaaaaa'}):
                self.assertEqual(mod.get_package_version(repo), '0.dev20261102+main.aaaaaaa')
            with patch.dict(os.environ, {'FLA_PKG_BUILD_TYPE': 'release', 'FLA_NPU_PACKAGE_VERSION': '0.dev20261102+main.aaaaaaa'}):
                self.assertEqual(mod.get_package_version(repo), '26.10.0')


class LatestTests(unittest.TestCase):
    package = "flash_linear_attention_npu_a2"
    prefix = "nightly/flash-linear-attention-npu-a2/latest"

    def name(self, branch='main', day='20261102', sha='a' * 40, arch='aarch64'):
        return wheel_name(self.package, branch, day, sha, arch)

    def test_only_same_branch_same_arch_can_be_pruned(self):
        old = self.prefix + '/' + self.name(day='20261101')
        remote = {self.prefix + '/' + name: 1 for name in [self.name(), self.name(day='20261101'),
                  self.name(arch='x86_64', day='20261101'), self.name(branch='v26.10.0', day='20261101'),
                  'unrelated.whl', 'nested/' + self.name(day='20261101')]}
        self.assertEqual(stale_latest_keys(remote, self.prefix, [self.name()]), [old])

    def test_newer_daily_blocks_cleanup(self):
        remote = {self.prefix + '/' + self.name(day='20261103'): 1}
        with self.assertRaisesRegex(ValueError, '更晚日期'):
            stale_latest_keys(remote, self.prefix, [self.name()])

    def test_same_day_conflict_blocks_cleanup(self):
        remote = {self.prefix + '/' + self.name(sha='b' * 40): 1}
        with self.assertRaisesRegex(ValueError, '同日版本冲突'):
            stale_latest_keys(remote, self.prefix, [self.name()])
