"""Synthetic counterexamples for cumulative-meter timing and exclusion rules."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import external_adapter as a

class ExternalContracts(unittest.TestCase):
    @staticmethod
    def frame(n=400,start='2015-12-30T00:00:00Z'):
        d=pd.date_range(start,periods=n,freq='h')
        f=pd.DataFrame({'utc_timestamp':d,'interpolated':['']*n})
        for name in ('grid_import','dishwasher','refrigerator','washing_machine'):
            f['DE_KN_residential5_'+name]=np.cumsum(np.ones(n)*.2)
        return f
    def test_increment_and_endpoint_imputation(self):
        f=self.frame();f.loc[80,'interpolated']='DE_KN_Residential5_grid_import;'
        y,valid=a.increments(f,'DE_KN_residential5_grid_import')
        self.assertFalse(valid[80]);self.assertFalse(valid[81]);self.assertTrue(valid[82])
        self.assertAlmostEqual(y.iloc[82],.2)
    def test_reset_is_not_negative_consumption(self):
        f=self.frame();f.loc[100:,'DE_KN_residential5_grid_import']-=19.
        y,valid=a.increments(f,'DE_KN_residential5_grid_import')
        self.assertFalse(valid[100]);self.assertTrue(valid[101])
    def test_publisher_gap_not_a_forecast_input(self):
        f=self.frame();f.loc[80,'interpolated']='DE_KN_residential5_grid_import;'
        p=a.raw_site(f,'DE_KN_residential5')
        g=f.copy();g.loc[80,'DE_KN_residential5_grid_import']=1e8
        q=a.raw_site(g,'DE_KN_residential5')
        np.testing.assert_array_equal(p['x'],q['x'])
        np.testing.assert_array_equal(p['y'],q['y'])
    def test_disconnected_valid_rows_keep_clock(self):
        f=self.frame();f.loc[80:90,'interpolated']='DE_KN_residential5_grid_import;'
        p=a.raw_site(f,'DE_KN_residential5')
        self.assertTrue((np.diff(p['origins'])>1).any())
        self.assertNotIn(85,p['origins'])
    def test_future_value_cannot_change_previous_features(self):
        f=self.frame();p=a.raw_site(f,'DE_KN_residential5')
        f.loc[200:,'DE_KN_residential5_grid_import']+=1e4
        q=a.raw_site(f,'DE_KN_residential5')
        left=p['origins']<200;right=q['origins']<200
        np.testing.assert_array_equal(p['x'][left],q['x'][right])
    def test_only_training_rows_set_scalers(self):
        f=self.frame(26400)
        with patch.object(a,'input_frame',return_value=f):p=a.data_for_site('synthetic','DE_KN_residential5',{'horizon_purge':5})
        future=f.utc_timestamp>=pd.Timestamp('2018-01-01T00:00:00Z')
        f.loc[future,'DE_KN_residential5_grid_import']+=1e5
        with patch.object(a,'input_frame',return_value=f):q=a.data_for_site('synthetic','DE_KN_residential5',{'horizon_purge':5})
        np.testing.assert_array_equal(p['target_mean'],q['target_mean'])
        np.testing.assert_array_equal(p['target_scale'],q['target_scale'])
        np.testing.assert_array_equal(p['X'][:,p['train']],q['X'][:,q['train']])
        self.assertEqual(p['X'].shape[-1],16)
        self.assertGreater(p['origins'][p['dev'][0]]-p['origins'][p['train'][-1]],5)

if __name__=='__main__':unittest.main()
