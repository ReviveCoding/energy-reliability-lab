"""Exclusive final execution and independent paired-family accounting."""
from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy import stats
import run as runner
from verify import contrast, holm


class LockAndStatistics(unittest.TestCase):
    def args(self, confirm=True):
        return Namespace(confirm_locked_final=confirm, resume=False, external_source=Path('fixture'))

    def test_final_refuses_without_explicit_unlock(self):
        with self.assertRaisesRegex(RuntimeError, 'sealed'):
            runner.final_guard(self.args(False))

    def test_final_refuses_missing_lock(self):
        with tempfile.TemporaryDirectory() as td, patch.object(runner, 'HERE', Path(td)):
            with self.assertRaisesRegex(RuntimeError, 'lock missing'):
                runner.final_guard(self.args())

    def test_final_refuses_source_poison(self):
        with tempfile.TemporaryDirectory() as td, patch.object(runner, 'HERE', Path(td)):
            (Path(td)/'pre_final_lock.json').write_text(json.dumps({'source_hashes':{'code':'old'}}))
            with patch.object(runner, 'sources', return_value={'code':'new'}):
                with self.assertRaisesRegex(RuntimeError, 'hash mismatch'):
                    runner.final_guard(self.args())

    def test_completed_or_started_final_cannot_be_overwritten(self):
        for name, error in [('completion.json', RuntimeError), ('final_run_started.json', FileExistsError)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as td:
                root = Path(td); here = root/'source'; art = root/'artifacts'
                here.mkdir(); (art/'final').mkdir(parents=True)
                env = dict(python='test', dependencies={})
                lock = dict(source_hashes={}, environment=env, final_seeds=runner.REG['final'])
                (here/'pre_final_lock.json').write_text(json.dumps(lock))
                (art/'final'/name).write_text('{}')
                with patch.object(runner, 'HERE', here), patch.object(runner, 'ART', art), \
                     patch.object(runner, 'sources', return_value={}), patch.object(runner, 'environment', return_value=env), \
                     patch.object(runner, 'sha', return_value=runner.CONTRACT['csv_sha256']), \
                     patch('verify.baseline_preserved', return_value={}):
                    with self.assertRaises(error):
                        runner.final_guard(self.args())
                self.assertEqual((art/'final'/name).read_text(), '{}')

    def test_lock_scope_includes_plan_and_data_contract(self):
        paths = runner.sources()
        for name in ['plans/v15-market-time-aware-direct.md', 'config/v15_external_contract.json',
                     'config/v15_external_eligibility.json', 'v14/market/methods.py']:
            self.assertIn(name, paths)

    def test_holm_order_and_monotonicity(self):
        np.testing.assert_allclose(holm([.03, .01, .04]), [.06, .03, .06])

    def test_paired_t_and_seed_count_match_scipy(self):
        candidate = np.array([1., 1.4, 2.1, 2.8, 2.9])
        reference = np.array([1.1, 1.3, 2.3, 2.9, 3.2])
        result = contrast(candidate, reference)
        self.assertEqual(result['n'], 5)
        self.assertAlmostEqual(result['paired_t_p'], float(stats.ttest_rel(candidate, reference).pvalue), places=14)
        self.assertEqual(result['wins']+result['ties']+result['losses'], 5)

    def test_constant_difference_and_exact_sign(self):
        result = contrast([1., 2., 3., 4.], [2., 3., 4., 5.])
        self.assertEqual(result['paired_t_p'], 0.)
        self.assertEqual(result['exact_sign_p'], .125)
        self.assertEqual(result['ci95_low'], -1.)
        self.assertEqual(result['ci95_high'], -1.)


if __name__ == '__main__':
    unittest.main()
