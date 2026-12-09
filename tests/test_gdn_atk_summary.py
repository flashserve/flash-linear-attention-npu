"""A complete set of case IDs must not hide a failed ATK or role audit."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).parent / 'atk/chunk_gated_delta_rule_fwd/scripts/aggregate_matrix_summaries.py'
spec = importlib.util.spec_from_file_location('gdn_matrix_summary', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class MatrixAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.shard = self.root / 'shard_0_1'
        self.shard.mkdir()
        self.write('summary.json', {'expected_cases': 1, 'passed': True, 'statistic': {
            'case_ids': [0], 'execution_failed_case_ids': [], 'accuracy_failed_case_ids': []}})
        self.write('runtime_role_contract.json', {
            'expected_cases': 1, 'observed_case_ids': [0], 'passed': True})

    def write(self, name, value):
        (self.shard / name).write_text(json.dumps(value), encoding='utf-8')

    def test_legacy_success_with_role_audit(self):
        self.assertTrue(module.aggregate(self.root, 1)['passed'])

    def test_complete_report_cannot_hide_failed_task(self):
        self.write('execution_status.json', {
            'atk_exit': 7, 'runtime_roles_exit': 0, 'report_exit': 0, 'passed': False})
        result = module.aggregate(self.root, 1)
        self.assertTrue(result['complete'])
        self.assertFalse(result['passed'])

    def test_role_audit_must_match_report_case_ids(self):
        self.write('runtime_role_contract.json', {
            'expected_cases': 1, 'observed_case_ids': [1], 'passed': True})
        self.assertFalse(module.aggregate(self.root, 1)['passed'])

    def test_missing_role_audit_is_not_a_pass(self):
        (self.shard / 'runtime_role_contract.json').unlink()
        self.assertFalse(module.aggregate(self.root, 1)['passed'])

    def test_summary_failure_without_per_case_errors_is_not_a_pass(self):
        self.write('summary.json', {'expected_cases': 1, 'passed': False,
                                   'statistic': {'case_ids': [0]}})
        self.assertFalse(module.aggregate(self.root, 1)['passed'])


if __name__ == '__main__':
    unittest.main()
