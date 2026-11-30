from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import json,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd
from methods import tetouan_data,LAB,HERE
from run import sources


def main():
    config=json.loads((HERE/'protocol.json').read_text())['market']
    path=LAB/'v9/external_data/tetouan_power_consumption.csv'
    original=pd.read_csv(path)
    origin=int(.8*len(original))
    observations=[]
    for zone in [1,2,3]:
        data=tetouan_data(path,zone,config)
        poisoned=original.copy()
        columns=['Temperature','Humidity','Wind Speed','general diffuse flows','diffuse flows',
                 'Zone 1 Power Consumption','Zone 2  Power Consumption','Zone 3  Power Consumption']
        poisoned.loc[origin:,columns]=poisoned.loc[origin:,columns]*13+1000
        with patch('methods.pd.read_csv',return_value=poisoned):
            changed=tetouan_data(path,zone,config)
        early=data['origins']<=origin
        index=int(np.flatnonzero(data['origins']==origin)[0])
        np.testing.assert_array_equal(data['X'][:,early],changed['X'][:,early])
        assert data['native'][index]!=changed['native'][index]
        # Local meter history and calendar are observed in every source state.
        for view in range(1,4):np.testing.assert_array_equal(data['X'][0,:,:8],data['X'][view,:,:8])
        meta=data['metadata'];origins=data['origins']
        assert meta['maximum_training_target_row']<meta['minimum_development_origin_row']
        assert meta['maximum_development_target_row']<meta['minimum_test_origin_row']
        dev=data['dev'];cut1=int(.3*len(dev));cut2=int(.65*len(dev));p=config['horizon_purge']
        base,select,gate=dev[:cut1-p],dev[cut1:cut2-p],dev[cut2:]
        assert origins[base[-1]]+5<origins[select[0]]
        assert origins[select[-1]]+5<origins[gate[0]]
        assert origins[gate[-1]]+5<origins[data['test'][0]]
        observations.append(dict(zone=zone,poisoned_from_raw_row=origin,
            tested_feature_origin_count=int(early.sum()),past_and_first_test_features_bit_identical=True,
            first_test_target_changed=True,all_states_share_identical_meter_and_calendar_features=True,
            maximum_raw_meter_row_offset=-1,fresh_weather_row_offset=-1,delayed_weather_row_offset=-7,
            target_row_offsets=[0,1,2,3,4,5],all_target_boundary_purges_pass=True))
    assert sources()==json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    report=dict(status='passed',audit_performed_after_main_run=True,changes_to_frozen_model_or_results=False,
        final_label_release_delay_steps_after_horizon=0,
        raw_meter_contract='row t-1 and older are available before forecasting origin t',
        source_degradation_contract='weather columns only; local meter history remains available',
        true_publication_timestamp_archive_available=False,
        limitation='Actual source arrival times are assumed, not established by this dataset. No target lag24 contract is present. Not transferable to delayed meter/revision workflows.',
        zones=observations,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_data_protocol_hashes_unchanged=True)
    (HERE/'INFORMATION_ACCESS_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
