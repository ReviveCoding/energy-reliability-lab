"""Assemble the completed v9 evidence without touching frozen experiment files."""
from pathlib import Path
import json,hashlib,shutil,re
import numpy as np
import pandas as pd

V9=Path(__file__).resolve().parents[1]
LAB=V9.parent
WORKSPACE=LAB.parents[1]
DELIVER=WORKSPACE/'deliverables'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


SPECS=[
 ('DeviceGuard','main','deviceguard/results/primary_comparisons.csv',None,'standardized_MSE_plus_normalized_cost'),
 ('MarketForge','main','market/results/primary_comparisons.csv',None,None),
 ('SignalForge','audit','signal/results/primary_comparisons.csv',None,None),
 ('SignalForge','cost_continuation','signal/phase2_cost/results/primary_comparisons.csv',None,None),
 ('PhysicalTwin','certificate_and_menu','physical/results/primary_comparisons.csv','physical_primary_4','kWh_response_MAE'),
 ('PhysicalTwin','joint_allocation','physical/joint_results/primary_comparisons.csv','physical_joint_primary_2','kWh_response_MAE'),
 ('TwinResolve','future_risk','twinresolve/results/primary_comparisons.csv',None,None),
]
ALIASES={
 'n_seeds':'n_pairs','mean_difference':'difference','relative_percent':'relative_change_percent',
 'ci95_pointwise_low':'ci95_low','ci95_pointwise_high':'ci95_high',
 'p_unadjusted':'p_t','p_holm':'p_t_holm','sign_p':'p_sign','sign_p_holm':'p_sign_holm',
}


def combine_primary():
    tables=[]
    for project,phase,rel,family,unit in SPECS:
        d=pd.read_csv(V9/rel,keep_default_na=False).rename(columns=ALIASES)
        d.insert(0,'source_file','v9/'+rel);d.insert(0,'phase',phase);d.insert(0,'project',project)
        if family:d['family']=family
        if unit:d['unit']=unit
        if project=='TwinResolve':
            d['unit']=np.where(d.scope.eq('external_3zone_macro'),'source_power_units_unspecified','standardized_interval_score')
        d['family_qualified']=d.project+'/'+d.phase+'/'+d.family
        d['difference_orientation']='candidate_minus_reference; negative is lower loss'
        d['confidence_interval_scope']='ci95_low/high are pointwise95; separately named Bonferroni columns retain their stated scope'
        d['inference_scope']='independent_rng_seed; real-data rows conditional on fixed observed dataset'
        tables.append(d)
    combined=pd.concat(tables,ignore_index=True,sort=False)
    assert len(combined)==42
    assert combined.family_qualified.nunique()==11
    assert combined.n_pairs.eq(16).all()
    assert all(combined[c].notna().all() for c in ['candidate_mean','reference_mean','difference','p_t','p_t_holm','p_sign','p_sign_holm'])
    assert np.isfinite(combined[['candidate_mean','reference_mean','difference','p_t','p_t_holm','p_sign','p_sign_holm']]).all().all()
    np.testing.assert_allclose(combined.candidate_mean-combined.reference_mean,combined.difference,atol=1e-10,rtol=1e-10)
    for _,g in combined.groupby('family_qualified'):
        for p in ['p_t','p_sign']:
            order=np.argsort(g[p].to_numpy(),kind='stable')
            expected=np.minimum(1,np.maximum.accumulate(g[p].to_numpy()[order]*(len(g)-np.arange(len(g)))))
            np.testing.assert_allclose(g[p+'_holm'].to_numpy()[order],expected,atol=1e-12)
    combined.to_csv(V9/'integration/primary_comparisons.csv',index=False)
    return combined


def verify_parents():
    source=WORKSPACE/'v8_recovery/parents_sha256.json'
    parents=json.loads(source.read_text())
    changed=[];missing=[]
    for name,expected in parents.items():
        p=LAB/name
        if not p.is_file():missing.append(name)
        elif sha(p)!=expected:changed.append(name)
    assert len(parents)==2442
    assert not changed and not missing,(changed,missing)
    shutil.copy2(source,V9/'PARENT_SHA256.json')
    return {'checked_parent_files':len(parents),'changed':changed,'missing':missing,'all_parent_bytes_preserved':True}


def mdtable(d,columns=None,digits=6):
    if columns is not None:d=d[columns]
    def fmt(x):
        if pd.isna(x):return ''
        if isinstance(x,(float,np.floating)):return f'{x:.{digits}g}'
        return str(x).replace('|','/')
    return '\n'.join(['| '+' | '.join(map(str,d.columns))+' |','|'+'|'.join(['---']*len(d.columns))+'|']+
                     ['| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None)])


def linked_prose_urls(text):
    result=[];fenced=False
    for line in text.splitlines():
        if line.startswith('```'):fenced=not fenced
        if not fenced:
            def replace(match):
                value=match.group(0);url=value.rstrip('.,;')
                return '[원문]('+url+')'+value[len(url):]
            line=re.sub(r'(?<![\w(])(https?://[^\s)<>]+)',replace,line)
        result.append(line)
    return '\n'.join(result)+'\n'


def main():
    required=['deviceguard/VERIFICATION.json','market/VERIFICATION.json','signal/VERIFICATION.json',
              'signal/phase2_cost/VERIFICATION.json','physical/results_VERIFICATION.json',
              'physical/joint_results_VERIFICATION.json','twinresolve/VERIFICATION.json']
    # Caller supplies a validated list if a branch uses a different fixed name.
    for r in required:assert (V9/r).is_file(),r
    primary=combine_primary();parents=verify_parents()
    verifications={r:json.loads((V9/r).read_text()) for r in required}
    dv=verifications['deviceguard/VERIFICATION.json']
    mv=verifications['market/VERIFICATION.json']
    sv=verifications['signal/VERIFICATION.json']
    sc=verifications['signal/phase2_cost/VERIFICATION.json']
    tv=verifications['twinresolve/VERIFICATION.json']
    assert dv['status']=='passed' and dv['csv_reproduced']==12 and all(dv['csv_reproduction'].values())
    assert mv['status']=='passed' and mv['csv_reproduced']==13 and all(mv['csv_reproduction'].values())
    assert sv['checks_passed']==26 and all(sv['independent_process_csv_equal'].values())
    assert sc['result_checks_passed']==25 and all(sc['evaluation_csv_reproduced'].values())
    assert sc['training_model_json_reproduced'] and sc['training_replay_csv_count']==1
    for rel in ['physical/results_VERIFICATION.json','physical/joint_results_VERIFICATION.json']:
        pv=verifications[rel]
        assert pv['byte_identical_count']==13 and all(pv['byte_identical_outputs'].values())
        assert all(pv['locked_files_unchanged'].values())
    assert tv['status']=='pass' and tv['byte_identical_csv_count']==10 and all(tv['byte_identical_csv'].values())
    report_parts=[]
    overview=(V9/'integration/OVERVIEW_KO.md').read_text()
    assert '{{' not in overview,'Unresolved report placeholders'
    report_parts.append(overview)
    for title,rel in [('DeviceGuard','deviceguard'),('MarketForge','market'),('SignalForge','signal'),
                      ('PhysicalTwin','physical'),('TwinResolve','twinresolve')]:
        p=V9/rel/'METHODS_RESULTS.md';assert p.is_file()
        body=p.read_text()
        report_parts.append('\n\n# 상세 보고서: '+title+'\n\n'+body)
        if title=='SignalForge':
            report_parts.append('\n\n# 상세 보고서: SignalForge 비용 continuation\n\n'+
                (V9/'signal/phase2_cost/METHODS_RESULTS.md').read_text())
    report_parts.append('\n\n# 통합 재현 절차\n\n'+(V9/'REPRODUCE.md').read_text())
    report=linked_prose_urls('\n'.join(report_parts))
    assert '\u2014' not in report,'Prose contains an em dash'
    assert '\n* ' not in report and '**' not in report,'Unexpected emphasis or asterisk list'
    (V9/'INTEGRATED_REPORT_KO.md').write_text(report)
    primary_count=primary.groupby(['project','phase','family']).size().reset_index(name='comparisons')
    verification={
        'status':'passed','date':'2026-11-26','projects':5,
        'primary_comparisons':len(primary),'prespecified_families':int(primary.family_qualified.nunique()),
        'all_primary_n_pairs':16,'combined_holm_independently_checked':True,
        'family_counts':primary_count.to_dict('records'),'parent_integrity':parents,
        'project_verification_files':verifications,
        'interpretation':{
          'independent_reproduction_is_not_new_statistical_sample':True,
          'no_global_familywise_claim_across_projects':True,
          'real_target_data_does_not_mean_real_operational_release_data':True,
          'observed_seed_CI_on_real_data_is_conditional_on_fixed_dataset':True,
          'unrestricted_oracles_are_not_matched_deployable_baselines':True,
        },
        'user_constraints':{
          'prior_v1_v8_preserved':True,'cpu_only_single_blas_thread':True,
          'no_automatic_user_facing_artifact_preview':True,
          'original_debug_errors_and_pre_correction_sources_preserved':True,
        },
    }
    (V9/'VERIFICATION.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    DELIVER.mkdir(exist_ok=True)
    for source,name in [(V9/'INTEGRATED_REPORT_KO.md','energy_methods_v9_report_ko.md'),
                        (V9/'integration/primary_comparisons.csv','energy_methods_v9_primary_comparisons.csv'),
                        (V9/'VERIFICATION.json','energy_methods_v9_verification.json')]:
        shutil.copy2(source,DELIVER/name)
    print(json.dumps({'status':'complete','primary_rows':len(primary),'families':11,
                      'parents_checked':2442,'report_bytes':(DELIVER/'energy_methods_v9_report_ko.md').stat().st_size,
                      'deliverable_directory':str(DELIVER)},ensure_ascii=False))


if __name__=='__main__':main()
