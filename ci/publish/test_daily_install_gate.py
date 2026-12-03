import argparse
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import daily_install_gate as gate
import make_packages as driver
import publish_from_manifest as publisher


class InstallGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wheel = self.root / 'flash_linear_attention_npu_a2-0.dev20261126+main.abcdef0-py3-none-manylinux_2_34_aarch64.whl'
        self.wheel.write_bytes(b'fixture')

    def test_receipt_is_bound_to_bytes_and_policy(self):
        receipt = {'policy': gate.POLICY, 'policy_sha256': gate.policy_digest(),
                   'wheel': self.wheel.name, 'sha256': gate.digest(self.wheel), 'arch': 'arm', 'status': 'success'}
        self.wheel.with_suffix('.cpu-install.json').write_text(json.dumps(receipt))
        with patch.object(gate.platform, 'machine', return_value='aarch64'), patch.object(gate.subprocess, 'check_output', side_effect=RuntimeError('must revalidate')):
            self.assertEqual(gate.ensure_cpu_install(self.wheel, 'arm'), receipt)
            self.wheel.write_bytes(b'replaced')
            with self.assertRaisesRegex(RuntimeError, 'must revalidate'):
                gate.ensure_cpu_install(self.wheel, 'arm')

    def test_cross_arch_refused(self):
        with patch.object(gate.platform, 'machine', return_value='x86_64'):
            with self.assertRaisesRegex(RuntimeError, 'native architecture'):
                gate.ensure_cpu_install(self.wheel, 'arm')

    def test_unknown_destination_refused(self):
        with patch.dict(os.environ, FLA_PKG_DAILY_DESTINATIONS='typo'):
            with self.assertRaises(RuntimeError):
                gate.daily_latest_enabled()

    def test_gate_failure_blocks_incremental_upload(self):
        (self.root / 'obs_publish.py').write_text('# test')
        with patch.dict(os.environ, FLA_PKG_INCREMENTAL_OBS='1', FLA_PKG_BUILD_TYPE='daily'), patch.object(driver, 'PACKAGE_DIR', self.root), patch.object(gate, 'ensure_cpu_install', side_effect=RuntimeError('GPU dependency')), patch.object(driver.subprocess, 'run') as upload:
            with self.assertRaisesRegex(RuntimeError, 'GPU dependency'):
                driver.publish_incremental_obs('ascend910b', 'arm', self.root, self.root)
            upload.assert_not_called()

    def test_history_rebuild_never_uploads_latest(self):
        (self.root / 'obs_publish.py').write_text('# test')
        with patch.dict(os.environ, FLA_PKG_INCREMENTAL_OBS='1', FLA_PKG_BUILD_TYPE='daily', FLA_PKG_DAILY_DESTINATIONS='history', FLA_PKG_OBS_FORCE='1'), patch.object(driver, 'PACKAGE_DIR', self.root), patch.object(gate, 'ensure_cpu_install') as check, patch.object(driver.subprocess, 'run', return_value=argparse.Namespace(returncode=0)) as upload:
            driver.publish_incremental_obs('ascend910b', 'arm', self.root, self.root)
            check.assert_called_once()
            self.assertEqual(upload.call_count, 1)
            command = upload.call_args.args[0]
            self.assertIn('--force', command)
            self.assertFalse(command[command.index('--prefix') + 1].endswith('/latest'))

    def test_gate_failure_blocks_final_publisher(self):
        wheel_dir = self.root / 'wheels/ascend910b-arm'
        wheel_dir.mkdir(parents=True)
        self.wheel.rename(wheel_dir / self.wheel.name)
        args = argparse.Namespace(build_type='daily', dry_run=False, manifest=self.root/'manifest.json')
        with patch.dict(os.environ, OBS_ACCESS_KEY='test', OBS_SECRET_KEY='test'), patch.object(gate, 'ensure_cpu_install', side_effect=RuntimeError('GPU dependency')), patch.object(publisher.subprocess, 'run') as upload:
            with self.assertRaisesRegex(RuntimeError, 'GPU dependency'):
                publisher.publish_obs(args, {'flash_linear_attention_npu_a2': wheel_dir}, {})
            upload.assert_not_called()


if __name__ == '__main__':
    unittest.main()
