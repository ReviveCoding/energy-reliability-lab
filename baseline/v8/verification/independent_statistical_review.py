"""Independent primary-statistics audit from the final per-seed tables.

This code does not import experiment runners or their statistical helpers.
It writes only this verification directory and does not rerun experiments.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import hashlib, importlib.util, json, math
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUTS = {}


def read(suite, name):
    p = ROOT/suite/'results'/name
    INPUTS[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return pd.read_csv(p, keep_default_na=False, float_precision='round_trip')


def subset(df, filters):
    out = df
    for key, val in filters.items(): out = out[out[key] == val]
    return out


def values(df, method, metric, method_col='method'):
    part = df[df[method_col] == method]
    assert not part.seed.duplicated().any(), ('nonunique seed', method)
    assert part.seed.nunique() == len(part) == 16, ('seed count', method, len(part))
    return part.set_index('seed')[metric].sort_index()


def seed_macro(df, method, metric, cells):
    part = df[df.method == method]
    cond = ['mechanism','cell'] if 'mechanism' in part else ['track','target_condition','scenario']
    assert not part.duplicated(['seed']+cond).any()
    assert set(part.groupby('seed').size()) == {cells}
    assert part.seed.nunique() == 16
    # Independent explicit loop, rather than using an exported macro table.
    return pd.Series({seed: math.fsum(g[metric].tolist())/cells for seed,g in part.groupby('seed')}).sort_index()


def stats(a, b):
    assert a.index.equals(b.index)
    diff = a.to_numpy(float)-b.to_numpy(float)
    n = len(diff); mean = float(diff.mean()); sd = float(diff.std(ddof=1))
    se = sd/math.sqrt(n)
    p = float(2*tdist.sf(abs(mean)/se, n-1)) if se else (1. if mean == 0 else 0.)
    half = float(tdist.ppf(.975,n-1)*se)
    wins = int((diff < -1e-12).sum()); losses = int((diff > 1e-12).sum()); m = wins+losses
    # Exact two-sided fair-sign probability, independently enumerated.
    sign = min(1., 2*sum(math.comb(m,j) for j in range(min(wins,losses)+1))/2**m) if m else 1.
    bm = float(b.mean())
    return dict(n=n,candidate_mean=float(a.mean()),reference_mean=bm,difference=mean,
        relative_change_percent=100*mean/bm,low=mean-half,high=mean+half,
        p=p,sign=sign,wins=wins,losses=losses,ties=n-m)


def adjust(rows, source, dest):
    for family in sorted({r['family'] for r in rows}):
        g = [r for r in rows if r['family'] == family]
        order = sorted(range(len(g)), key=lambda i:g[i][source])
        # Maximum over all earlier ordered p-values defines Holm's step-down adjustment.
        for rank, idx in enumerate(order):
            g[idx][dest] = min(1., max((len(g)-j)*g[order[j]][source] for j in range(rank+1)))


def same(a, b, label, tol=2e-10):
    aa, bb = float(a),float(b)
    if not math.isfinite(aa) or not math.isfinite(bb) or not math.isclose(aa,bb,abs_tol=tol,rel_tol=2e-9):
        raise AssertionError((label,aa,bb,aa-bb))
    return abs(aa-bb)


def main():
    records=[]; specs=[]; core_counts={}
    device=read('deviceguard','per_seed.csv'); oracle=read('deviceguard','oracle_per_seed.csv')
    d_all=pd.concat([device,oracle],ignore_index=True)
    dp=read('deviceguard','primary_comparisons.csv')
    for _,r in dp.iterrows():
        f={k:r[k] for k in ['condition','response_type','budget_per_case','price']}
        g=subset(d_all,f)
        rows=dict(suite='deviceguard',family='device_'+r.primary_family,condition=json.dumps(f,sort_keys=True),
            candidate=r.candidate,reference=r.baseline,metric=r.metric,
            **stats(values(g,r.candidate,r.metric,'policy'),values(g,r.baseline,r.metric,'policy')))
        records.append(rows)
        specs.append((rows,r,dict(n='n_seeds',candidate_mean='candidate_mean',reference_mean='baseline_mean',
            difference='mean_difference',relative_change_percent='relative_difference_percent',low='ci95_low',high='ci95_high',
            p='p_two_sided',sign='sign_p_two_sided',wins='wins',losses='losses',ties='ties',holm='holm_p',sign_holm='sign_holm_p')))
    mp=read('market_signal','primary_comparisons.csv')
    banks={f:read('market_signal',name) for f,name in [('market_gamma','market_rows.csv'),
        ('sentinel_selection','sentinel_rows.csv'),('acquisition_cost','acquisition_rows.csv')]}
    for _,r in mp.iterrows():
        f,rf=json.loads(r.condition),json.loads(r.reference_condition)
        a,b=subset(banks[r.family],f),subset(banks[r.family],rf)
        rows=dict(suite='market_signal',family=r.family,condition=json.dumps(f,sort_keys=True),
            candidate=r.method,reference=r.reference,metric=r.metric,
            **stats(values(a,r.method,r.metric),values(b,r.reference,r.metric)))
        records.append(rows)
        specs.append((rows,r,dict(n='n_pairs',candidate_mean='candidate_mean',reference_mean='reference_mean',difference='difference',
            relative_change_percent='relative_change_percent',low='descriptive_low',high='descriptive_high',
            p='p_unadjusted',sign='exact_sign_p',wins='wins',ties='ties',holm='p_holm',sign_holm='exact_sign_p_holm')))
    physical=read('physical','per_seed.csv'); pp=read('physical','primary_comparisons.csv')
    for _,r in pp.iterrows():
        rows=dict(suite='physical',family='physical_macro_4',condition=r.contrast_id,
            candidate=r.candidate,reference=r.reference,metric=r.metric,
            **stats(seed_macro(physical,r.candidate,r.metric,12),seed_macro(physical,r.reference,r.metric,12)))
        records.append(rows)
        specs.append((rows,r,dict(n='n_seeds',candidate_mean='candidate_mean',reference_mean='reference_mean',difference='mean_difference',
            relative_change_percent='relative_change_percent',low='ci_low',high='ci_high',p='p_t_two_sided',sign='p_sign_two_sided',
            wins='wins',losses='losses',ties='ties',holm='p_holm_4',sign_holm='p_sign_holm_4')))
    twin=read('twinresolve','per_seed.csv'); tp=read('twinresolve','primary_comparisons.csv')
    assert json.loads((ROOT/'twinresolve/results/summary.json').read_text())['status']=='complete'
    for _,r in tp.iterrows():
        if r.scope=='controlled_8cell_macro':
            part=twin[twin.track!='uci_energy_with_simulated_releases'];cells=8
        elif r.scope=='uci_2cell_macro':
            part=twin[twin.track=='uci_energy_with_simulated_releases'];cells=2
        else:
            target=r.scope.removesuffix('_4cell_macro')
            part=twin[(twin.track!='uci_energy_with_simulated_releases')&(twin.target_condition==target)];cells=4
        rows=dict(suite='twinresolve',family='twin_'+r.primary_family,condition=r.scope,candidate=r.candidate,reference=r.control,
            metric=r.metric,**stats(seed_macro(part,r.candidate,r.metric,cells),seed_macro(part,r.control,r.metric,cells)))
        records.append(rows)
        specs.append((rows,r,dict(n='n',candidate_mean='candidate_mean',reference_mean='control_mean',difference='mean_difference',
            relative_change_percent='relative_change_percent',low='t95_lower',high='t95_upper',p='p_t',sign='p_sign',
            wins='lower_loss_seeds',losses='higher_loss_seeds',ties='ties',holm='p_t_holm_family',sign_holm='p_sign_holm_family')))
    adjust(records,'p','holm');adjust(records,'sign','sign_holm')
    errors={}; checked=0
    for calculated,saved,mapping in specs:
        for metric,column in mapping.items():
            err=same(calculated[metric],saved[column],(calculated['suite'],calculated['candidate'],calculated['condition'],metric))
            errors[metric]=max(errors.get(metric,0.),err);checked+=1
        calculated['t_conclusion']='unresolved' if calculated['holm']>=.05 else 'improved' if calculated['difference']<0 else 'worsened'
        calculated['sign_conclusion']='unresolved' if calculated['sign_holm']>=.05 else 'improved' if calculated['wins']>calculated['losses'] else 'worsened'
    expected={'device_deployable_8':8,'device_oracle_4':4,'market_gamma':6,'sentinel_selection':10,'acquisition_cost':5,
        'physical_macro_4':4,'twin_deployable_macro_3':3,'twin_oracle_information_macro_4':4}
    actual=pd.Series([x['family'] for x in records]).value_counts().to_dict()
    assert actual==expected and len(records)==44
    # Audit delivery mapping after the independent recomputation, never importing runner statistics.
    INPUTS['build_delivery.py']=hashlib.sha256((ROOT/'build_delivery.py').read_bytes()).hexdigest()
    spec=importlib.util.spec_from_file_location('delivery_mapping_review',ROOT/'build_delivery.py')
    delivery=importlib.util.module_from_spec(spec);spec.loader.exec_module(delivery)
    merged=delivery.primary_frame()
    for r in records:
        selected=merged[(merged.family==r['family'])&(merged.candidate==r['candidate'])&(merged.reference==r['reference'])]
        if r['suite']=='deviceguard':
            selected=selected[selected.condition.map(lambda x:json.loads(x)['condition']==json.loads(r['condition'])['condition'])]
        elif r['suite']=='market_signal':
            selected=selected[selected.condition.map(lambda x:json.loads(x)==json.loads(r['condition']))]
        elif r['suite']=='physical':
            selected=selected[selected.condition.map(lambda x:json.loads(x)['contrast']==r['condition'])]
        else:selected=selected[selected.condition.map(lambda x:json.loads(x)['scope']==r['condition'])]
        assert len(selected)==1,(r,len(selected))
        m=selected.iloc[0]
        for lhs,rhs in [('difference','difference'),('p_holm','holm'),('sign_p_holm','sign_holm')]:same(m[lhs],r[rhs],('delivery',r['family'],lhs))
        assert m.conclusion==r['t_conclusion'] and m.sign_sensitivity_conclusion==r['sign_conclusion']
    for suite,name,role,expected_n in delivery.CORE:
        df=read(suite,name);assert len(df)==expected_n
        core_counts[suite+'/'+name]=len(df)
    assert sum(core_counts.values())==29680
    # Preserve categorical null and inspect exact experiment grains.
    grains={('deviceguard','per_seed.csv'):['seed','condition','response_type','budget_per_case','price','policy'],
        ('deviceguard','oracle_per_seed.csv'):['seed','condition','response_type','budget_per_case','price','policy'],
        ('deviceguard','ablation_per_seed.csv'):['seed','condition','response_type','budget_per_case','price','updater'],
        ('market_signal','market_rows.csv'):['seed','dataset','objective','method'],
        ('market_signal','offline_rows.csv'):['seed','dgp','method'],
        ('market_signal','sentinel_rows.csv'):['seed','operator','scenario','current_label_budget','method'],
        ('market_signal','acquisition_rows.csv'):['seed','operator','scenario','method'],
        ('physical','per_seed.csv'):['seed','mechanism','cell','method'],
        ('twinresolve','per_seed.csv'):['seed','track','target_condition','scenario','method']}
    for (suite,name),grain in grains.items():
        df=read(suite,name);assert not df.duplicated(grain).any(),(suite,name)
        assert df.seed.nunique()==16
    assert 'null' in set(device.response_type)
    # Verify the metadata correction at its exact original row and all unchanged numerical fields.
    correction_path=ROOT/'market_signal/accounting_corrections.csv'
    for path in [correction_path,ROOT/'market_signal/accounting/corrected_acquisition_rows.csv']:
        INPUTS[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    correction=pd.read_csv(correction_path,keep_default_na=False,dtype=str)
    original=pd.read_csv(ROOT/'market_signal/results/acquisition_rows.csv',keep_default_na=False,dtype=str)
    corrected=pd.read_csv(ROOT/'market_signal/accounting/corrected_acquisition_rows.csv',keep_default_na=False,dtype=str)
    assert len(correction)==320 and len(original)==len(corrected)==2080
    assert original.index.equals(corrected.index)
    keys=['seed','operator','scenario','method']
    seen=set()
    for _,r in correction.iterrows():
        idx=int(r.source_row_1based)-1;assert idx not in seen;seen.add(idx)
        for key in keys:assert original.loc[idx,key]==r[key]
        assert original.loc[idx,'method'] in ['fixed_supervised_n512','fixed_supervised_n2048']
        assert original.loc[idx,'historical_labels_required']==r.original_value=='8192'
        assert corrected.loc[idx,'historical_labels_required']==r.corrected_historical_labels_required=='0'
        assert corrected.loc[idx,'historical_labels_required_original']=='8192'
    changed=[col for col in original.columns if not original[col].equals(corrected[col])]
    assert changed==['historical_labels_required'],changed
    assert (original.historical_labels_required!=corrected.historical_labels_required).sum()==320
    assert original.drop(columns=['historical_labels_required']).equals(corrected[original.columns].drop(columns=['historical_labels_required']))
    # The original experiment artifacts must still reproduce byte for byte.
    for suite in ['deviceguard','market_signal','physical','twinresolve']:
        for name in ['per_seed.csv','primary_comparisons.csv'] if suite!='market_signal' else ['acquisition_rows.csv','primary_comparisons.csv']:
            p,q=ROOT/suite/'results'/name,ROOT/suite/'reproduction'/name
            if q.exists():assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(q.read_bytes()).digest()
    units={family:sorted(g.unit.unique()) for family,g in merged.groupby('family')}
    counts={family:dict(t=g.conclusion.value_counts().to_dict(),sign=g.sign_sensitivity_conclusion.value_counts().to_dict())
            for family,g in merged.groupby('family')}
    result=dict(status='passed',review='independent raw per-seed recomputation; no experiment runner/statistic helper imported',
        primary_rows=44,family_sizes=actual,paired_seed_count=16,checked_numeric_fields=checked,
        max_absolute_error_by_field=errors,core_counts=core_counts,total_core_rows=29680,
        no_duplicate_experiment_grains=True,macro_cells=dict(physical=12,twin_controlled=8,twin_uci=2,twin_oracle=4),
        family_units=units,conclusions=counts,
        metadata_overlay=dict(corrected_rows=320,total_acquisition_rows=2080,changed_original_columns=changed,
                              unchanged_predictions_objectives_current_label_cost=True,original_historical_value=8192,corrected_standalone_value=0),
        source_hashes=INPUTS,primary_records=records,
        limitations=['This audit adds no new predictive-performance samples.',
            'Familywise corrections are separate, not a global FWER guarantee.',
            'Sign tests and paired t tests target different null hypotheses.',
            'Twin conditional-vs-prior-only controller results do not establish negative intrinsic information value.',
            'All UCI evidence remains conditional on the reused single-household target sequence.'])
    (HERE/'independent_statistical_review.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    lines=['# v8 독립 통계 재검토','',
        '최종 원시 성능 표에서44개 주대조를 다시 계산했다. 실험 runner나 그 통계 함수를 불러오지 않고, seed별 차이·평균·pointwise t95·paired t·정확 부호확률·Holm 보정을 독립 구현했다.',
        '',f'총{checked}개 수치 필드를 비교했으며 보고된 값과 허용 수치 오차 안에서 일치했다. 모든 주대조의 독립 표본 수는16이다.',
        '', 'Physical은12조건, Twin은 주대조 종류별8·2·4조건을 각 seed 안에서 먼저 평균했다. 원자료29,680행은 독립 표본 수가 아니며,9개 성능 표의 grain 중복은 없었다.',
        '', '8개 family의 크기는8·4·6·10·5·4·3·4로 확인했다. 보정은 각 family 내부에서 수행됐고 전역 FWER를 주장하지 않는다. Paired t와 exact sign은 평균 차이와 방향 확률이라는 다른 가설을 다룬다.',
        '', 'Signal acquisition2080행 중 고정 supervised320행의 과거 정답 의존성8192를0으로 정정한 overlay를 원본 row index와 seed/operator/scenario/method로 대조했다. 원래 열 중 historical_labels_required만 바뀌었고 예측·현재 정답 비용·목적함수는 그대로였다. 원본 실험 CSV는 보존됐다.',
        '', '전달 파일 생성기의 primary mapping, 단위, 성능 행 수와 판정도 독립 재계산 결과와 대조했다. 이 검토는 추가 성능 실험을 수행한 것이 아니다.',
        '', 'Twin에서 conditional oracle이 prior-only oracle보다 높은 점수를 보이더라도 정보 자체의 가치가 음수라는 결론은 성립하지 않는다. 동일한 특권 prior와 특정 고정 controller 아래에서 추가 관측을 사용한 구현의 효과를 측정한 것이다.',
        '', '세부 해시, 수치 오차, 모든 재계산 주대조와 판정은 independent_statistical_review.json에 기록했다.']
    (HERE/'independent_statistical_review.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:result[k] for k in ['status','primary_rows','checked_numeric_fields','max_absolute_error_by_field','total_core_rows','conclusions']},ensure_ascii=False))


if __name__=='__main__':main()
