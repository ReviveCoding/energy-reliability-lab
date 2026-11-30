"""Verify archived parent preservation, result identity and evidence inventory."""
from __future__ import annotations
import hashlib,json,re
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    snapshot=json.loads((HERE/'PARENT_SNAPSHOT.json').read_text());changed=[]
    for item in snapshot['files']:
        p=ROOT/item['path']
        if not p.is_file() or sha(p)!=item['sha256']:changed.append(item['path'])
    assert not changed,changed
    paths={'deviceguard':'deviceguard/results','physical':'physical/results',
           'market_signal':'market_signal/results','twinresolve':'twinresolve/results',
           'twin_geometry':'twinresolve/geometry_results'}
    reproduction=[]
    for project,relative in paths.items():
        record=json.loads((HERE/'verification'/f'{project}_reproduction.json').read_text())
        assert record['all_identical'] and record['full_fresh_output_rerun']
        for entry in record['csv_checks']:
            assert entry['identical'] and entry['sha256']==entry['rerun_sha256']
            assert sha(HERE/relative/entry['file'])==entry['sha256'],(project,entry['file'])
        reproduction.append({'project':project,'identical_csvs':len(record['csv_checks'])})
    logs={'deviceguard':'deviceguard/TEST_RESULTS.txt','physical':'physical/results/invariant_tests.txt',
          'market_signal':'market_signal/test_run.log','twinresolve':'twinresolve/mechanism_tests.txt'}
    tests=[]
    for project,relative in logs.items():
        content=(HERE/relative).read_text();matches=re.findall(r'Ran (\d+) tests',content)
        assert matches and '\nOK' in content and '\nFAILED' not in content
        tests.append({'project':project,'passed':int(matches[-1]),'log':relative})
    specs=[('DeviceGuard','main','deviceguard/results/per_seed.csv',1872),
           ('DeviceGuard','private_probe','deviceguard/results/probe_per_seed.csv',16),
           ('DeviceGuard','acquisition','deviceguard/results/acquisition_per_seed.csv',336),
           ('MarketForge-QTR','main','market_signal/results/market_rows.csv',216),
           ('MarketForge-QTR','linear_diagnostic','market_signal/results/diagnostic_rows.csv',192),
           ('SignalForge-QX','offline','market_signal/results/offline_rows.csv',1152),
           ('SignalForge-QX','online','market_signal/results/online_rows.csv',336),
           ('Physical','all_three_suites','physical/results/per_seed.csv',4392),
           ('TwinResolve','stream','twinresolve/results/per_seed.csv',1920)]
    counts=[]
    for project,suite,relative,expected in specs:
        d=pd.read_csv(HERE/relative,keep_default_na=False,na_values=[''])
        assert len(d)==expected and d.seed.nunique()==8,(relative,len(d))
        counts.append({'project':project,'suite':suite,'rows':len(d),'seeds':8,'file':relative})
    offline=pd.read_csv(HERE/'market_signal/results/offline_rows.csv',keep_default_na=False,na_values=[''])
    assert (offline.dgp=='null').sum()==384
    a=json.loads((HERE/'market_signal/audit_results.json').read_text());assert a['passed']
    t=json.loads((HERE/'twinresolve/results/summary.json').read_text());assert t['status']=='complete'
    assert max(t['checks'].values())<1e-7
    g=json.loads((HERE/'twinresolve/geometry_results/summary.json').read_text())
    assert g['conditional_coherent_noop_max_movement_squared']==0.
    result={'status':'passed','parent_files_preserved':len(snapshot['files']),'parent_changed':changed,
            'unit_tests':tests,'total_unit_tests_passed':sum(x['passed'] for x in tests),
            'full_rerun_comparisons':reproduction,'total_byte_identical_csvs':sum(x['identical_csvs'] for x in reproduction),
            'result_inventory':counts,'method_condition_seed_rows':sum(x['rows'] for x in counts),
            'projection_main_issue_rows':t['projection_rows'],'projection_addendum_issue_rows':g['rows'],
            'null_rows_preserved':int((offline.dgp=='null').sum()),
            'scope':'Local deterministic reproduction and mechanism checks; not external deployment validation.',
            'retained_corrections':['Physical initial ellipsoid coverage statement corrected, raw results unchanged',
              'Twin relative-score hull structural clarification and separately locked addendum',
              'Twin addendum initial numerical noop failure retained; membership preservation fix, same seeds/DGP',
              'Twin squared-L2 wording and numerical vertex-rounding tolerance clarified'],
            'same_seeds_repeated_are_not_new_independent_evidence':True}
    (HERE/'VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','parent_files_preserved','total_unit_tests_passed',
          'total_byte_identical_csvs','method_condition_seed_rows','projection_main_issue_rows','projection_addendum_issue_rows']}))


if __name__=='__main__':verify()
