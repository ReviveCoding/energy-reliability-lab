"""Cumulative meter and pre-final numeric-read boundaries."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import external_adapter as adapter


class ExternalContracts(unittest.TestCase):
    @staticmethod
    def frame(n=400, start='2016-01-01T00:00:00Z'):
        frame = pd.DataFrame(dict(utc_timestamp=pd.date_range(start, periods=n, freq='h'), interpolated=['']*n))
        for suffix in ['grid_import']+adapter.AUXILIARY['DE_KN_residential3']:
            frame['DE_KN_residential3_'+suffix] = np.arange(n)*.2
        return frame

    def test_both_cumulative_endpoints_must_be_clean(self):
        frame = self.frame()
        frame.loc[80, 'interpolated'] = 'DE_KN_Residential3_grid_import;'
        y, valid = adapter.increments(frame, 'DE_KN_residential3_grid_import')
        self.assertFalse(valid[80]); self.assertFalse(valid[81]); self.assertTrue(valid[82])
        self.assertAlmostEqual(y.iloc[82], .2)

    def test_reset_is_excluded(self):
        frame = self.frame()
        frame.loc[100:, 'DE_KN_residential3_grid_import'] -= 19.
        _, valid = adapter.increments(frame, 'DE_KN_residential3_grid_import')
        self.assertFalse(valid[100]); self.assertTrue(valid[101])

    def test_imputed_values_cannot_enter_features(self):
        frame = self.frame()
        frame.loc[80, 'interpolated'] = 'DE_KN_residential3_grid_import;'
        first = adapter.raw_site(frame, 'DE_KN_residential3', 'development')
        frame.loc[80, 'DE_KN_residential3_grid_import'] = 1e9
        second = adapter.raw_site(frame, 'DE_KN_residential3', 'development')
        np.testing.assert_array_equal(first['x'], second['x'])
        np.testing.assert_array_equal(first['y'], second['y'])

    def test_disconnected_observations_keep_original_clock(self):
        frame = self.frame()
        frame.loc[80:90, 'interpolated'] = 'DE_KN_residential3_grid_import;'
        result = adapter.raw_site(frame, 'DE_KN_residential3', 'development')
        self.assertNotIn(85, result['origins'])
        self.assertTrue((np.diff(result['origins']) > 1).any())

    def test_future_meter_values_cannot_change_earlier_features(self):
        frame = self.frame()
        a = adapter.raw_site(frame, 'DE_KN_residential3', 'development')
        frame.loc[200:, 'DE_KN_residential3_grid_import'] += 1e5
        b = adapter.raw_site(frame, 'DE_KN_residential3', 'development')
        np.testing.assert_array_equal(a['x'][a['origins'] < 200], b['x'][b['origins'] < 200])

    def test_final_numeric_read_refused_without_permission(self):
        with self.assertRaisesRegex(RuntimeError, 'locked-final'):
            adapter.input_frame('not-read', 'DE_KN_residential3', 'final')

    def test_development_never_parses_2017_values(self):
        frame = self.frame(100, '2016-12-30T00:00:00Z')
        frame['utc_timestamp'] = frame.utc_timestamp.dt.strftime('%Y-%m-%dT%H:%M:%SZ')
        col = 'DE_KN_residential3_grid_import'
        frame[col] = frame[col].astype(object)
        frame.loc[frame.utc_timestamp >= '2017-01-01', col] = 'FORBIDDEN_FINAL_TARGET'
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'fixture.csv'
            frame.to_csv(path, index=False)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.dict(adapter.CONTRACT, csv_sha256=digest):
                data = adapter.input_frame(path, 'DE_KN_residential3', 'development')
        self.assertLess(data.utc_timestamp.max(), pd.Timestamp('2017-01-01T00:00:00Z'))
        self.assertEqual(data[col].dtype.kind, 'f')

    def test_training_scalers_and_purged_stages(self):
        frame = self.frame(8809, '2015-12-30T23:00:00Z')
        with patch.object(adapter, 'input_frame', return_value=frame):
            a = adapter.data_for_site('fixture', 'DE_KN_residential3', {'horizon_purge':5}, 'development')
        frame.loc[frame.utc_timestamp >= pd.Timestamp('2016-07-01T00:00:00Z'), 'DE_KN_residential3_grid_import'] += 1e5
        with patch.object(adapter, 'input_frame', return_value=frame):
            b = adapter.data_for_site('fixture', 'DE_KN_residential3', {'horizon_purge':5}, 'development')
        np.testing.assert_array_equal(a['target_mean'], b['target_mean'])
        np.testing.assert_array_equal(a['target_scale'], b['target_scale'])
        np.testing.assert_array_equal(a['X'][:, a['train']], b['X'][:, b['train']])
        self.assertEqual(a['X'].shape[-1], 16)
        self.assertGreater(a['origins'][a['dev'][0]]-a['origins'][a['train'][-1]], 5)
        self.assertGreater(a['origins'][a['test'][0]]-a['origins'][a['dev'][-1]], 5)


if __name__ == '__main__':
    unittest.main()
