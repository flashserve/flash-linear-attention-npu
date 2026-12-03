"""Offline regression tests for interrupted Git ref advertisements."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import make_packages as driver

FLUSH_ERROR = ("fatal: could not read Username for 'https://github.com': "
               "terminal prompts disabled\nfatal: expected flush after ref listing")


class GitRetryTests(unittest.TestCase):
    def test_interrupted_ref_listing_recovers_without_changing_command(self):
        failed = subprocess.CompletedProcess([], 128, '', FLUSH_ERROR)
        success = subprocess.CompletedProcess([], 0, '', '')
        with patch.object(driver.subprocess, 'run', side_effect=[failed, success]) as run, \
                patch.object(driver.time, 'sleep') as sleep, \
                patch.dict(os.environ, {'FLA_PKG_GIT_RETRIES': '6'}), \
                contextlib.redirect_stdout(io.StringIO()):
            driver.run_git(Path('.'), 'fetch', 'origin', '+refs/heads/v26.11.0:refs/remotes/origin/v26.11.0')
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args, run.call_args_list[1].args)
        self.assertEqual(run.call_args.kwargs['env']['GIT_TERMINAL_PROMPT'], '0')
        sleep.assert_called_once_with(5)

    def test_protocol_failure_stops_after_configured_attempts(self):
        failed = subprocess.CompletedProcess([], 128, '', FLUSH_ERROR)
        with patch.object(driver.subprocess, 'run', return_value=failed) as run, \
                patch.object(driver.time, 'sleep') as sleep, \
                patch.dict(os.environ, {'FLA_PKG_GIT_RETRIES': '6'}), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'expected flush'):
                driver.run_git(Path('.'), 'clone', 'https://github.com/example/public', 'fixture')
        self.assertEqual(run.call_count, 6)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [5, 10, 20, 40, 60])

    def test_authentication_error_alone_does_not_retry(self):
        failed = subprocess.CompletedProcess([], 128, '',
            "fatal: could not read Username for 'https://github.com': terminal prompts disabled")
        with patch.object(driver.subprocess, 'run', return_value=failed) as run, \
                patch.object(driver.time, 'sleep') as sleep, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                driver.run_git(Path('.'), 'fetch', 'origin', 'main')
        self.assertEqual(run.call_count, 1)
        sleep.assert_not_called()

    def test_local_git_operation_is_not_retried(self):
        failed = subprocess.CompletedProcess([], 128, '', FLUSH_ERROR)
        with patch.object(driver.subprocess, 'run', return_value=failed) as run, \
                patch.object(driver.time, 'sleep') as sleep, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError):
                driver.run_git(Path('.'), 'checkout', 'main')
        self.assertEqual(run.call_count, 1)
        sleep.assert_not_called()


if __name__ == '__main__':
    unittest.main()
