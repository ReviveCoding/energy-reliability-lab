"""Synthetic missing-evidence checks; no dataset or experiment import."""
import json
import unittest
import numpy as np
import pandas as pd
from verify import required_harm, comparison, holm


def example():
    rows = []
    for seed in (1, 2, 3):
        for condition in ('site_a', 'site_b'):
            for method in ('candidate', 'latent_direct'):
                for phase in ('first120', 'later'):
                    rows.append(dict(seed=seed, track='external', condition=condition, scenario='independent',
                        method=method, phase=phase, n_observed=120, mean_interval_score=1., lower_tail_penalty=.1))
    return pd.DataFrame(rows)


class MissingEvidenceContracts(unittest.TestCase):
    def test_empty_phase_fails_without_nan_json(self):
        table = example()
        ix = (table.condition == 'site_a') & (table.phase == 'first120')
        table.loc[ix, 'n_observed'] = 0
        table.loc[ix, 'mean_interval_score'] = np.nan
        row = required_harm(table, 'external', 'first120', 'mean_interval_score', 'candidate')
        self.assertFalse(row['passed'])
        self.assertEqual(row['status'], 'NOT_VERIFIED_MISSING_REQUIRED_CELLS')
        self.assertIsNone(row['relative_change'])
        self.assertEqual(len(row['missing_cells']), 6)
        json.dumps(row, allow_nan=False)

    def test_deleted_phase_cells_cannot_disappear_from_mean(self):
        table = example()
        table = table[~((table.condition == 'site_a') & (table.phase == 'first120'))]
        row = required_harm(table, 'external', 'first120', 'mean_interval_score', 'candidate')
        self.assertFalse(row['passed'])
        self.assertEqual(len(row['missing_cells']), 6)
        good = required_harm(table, 'external', 'later', 'mean_interval_score', 'candidate')
        self.assertTrue(good['passed'])

    def test_missing_full_cell_blocks_primary_and_tail_claim(self):
        table = example(); table = table[table.phase == 'later'].copy()
        table.loc[table.condition == 'site_a', ['mean_interval_score', 'lower_tail_penalty']] = np.nan
        table.loc[table.condition == 'site_a', 'n_observed'] = 0
        row = comparison(table, 'external', 'candidate', 'latent_direct', 'primary', 'missing')
        self.assertFalse(row['verified'])
        holm([row])
        self.assertIsNone(row['holm_p'])
        self.assertFalse(required_harm(table, 'external', 'all', 'lower_tail_penalty', 'candidate')['passed'])
        json.dumps(row, allow_nan=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
