"""Independent read-only checks; writes only separate review artifacts."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,json,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
import numpy as np,pandas as pd
import methods,run as market_run
from scipy.stats import ttest_1samp,binomtest,t


def main():
    before=market_run.hashes();expected=json.loads((HERE/'protocol_lock.json').read_text())
    assert before==expected
    cfg=json.loads((HERE/'protocol.json').read_text());mc=cfg['market']
    selected=json.loads((HERE/'selected_parameters.json').read_text())
    variant=selected['selected_variant'];rows=pd.read_csv(HERE/'results/per_seed.csv')
    state_rows=pd.read_csv(HERE/'results/state_per_seed.csv');primary=pd.read_csv(HERE/'results/primary_comparisons.csv')
    checks={};errors=[];metadata_primary=set();checkpoints=sorted((HERE/'results/checkpoints').glob('*'))
    assert len(checkpoints)==32 and len(rows)==192
    maximum_mae_error=0.;maximum_state_error=0.
    for folder in checkpoints:
        local=pd.read_csv(folder/'per_seed.csv');states=pd.read_csv(folder/'state_per_seed.csv')
        meta=json.loads((folder/'metadata.json').read_text());metadata_primary.add(meta['data'].get('primary_metric'))
        pack=np.load(folder/'predictions.npz');w=pack['weights'];y=pack['y'];st=pack['state']
        np.testing.assert_array_equal(w,np.array(mc['path_probabilities']));assert abs(w.sum()-1)<1e-12
        for rec in local.to_dict('records'):
            pred=pack[rec['variant']+'__'+rec['method']]
            risk=float(w@abs(pred-y[None,:]).mean(axis=1))
            maximum_mae_error=max(maximum_mae_error,abs(risk-rec['primary_loss']))
            ss=states[states.method==rec['method']]
            assert abs(ss.total_loss_contribution.sum()-risk)<1e-12
            for state in range(3):
                mask=st==state;mass=float((w[:,None]*mask).sum())
                value=float((w[:,None]*mask*abs(pred-y[None,:])).sum()/mass)
                stated=float(ss[ss.state==state].conditional_loss.iloc[0])
                maximum_state_error=max(maximum_state_error,abs(value-stated))
        for m in meta['metadata'].values():
            ranges=m['stage_origin_ranges'];r=[ranges[k] for k in ['residual','router','final_gate']]
            assert r[0][1]+mc['horizon_purge']<r[1][0] and r[1][1]+mc['horizon_purge']<r[2][0]
            assert r[2][1]+mc['horizon_purge']<int(pack['origins'][0])
            assert m['test_labels_for_tuning']==0 and m['original_full_gate_baseline_preserved']
            assert m['residual_fit_predictions_from_frozen_earlier_model'] and not m['rolling_refit_oof']
        data=meta['data']
        assert data['maximum_training_target_row']<data['minimum_development_origin_row']
        assert data['maximum_development_target_row']<data['minimum_test_origin_row']
    assert maximum_mae_error<1e-12 and maximum_state_error<1e-12
    checks['all32_checkpoint_native_MAE_and_state_contributions_recomputed']=True
    checks['four_shared_label_paths_weighted_not_counted_as_independent']=True
    checks['all32_recorded_chronology_and_target_purge_boundaries']=True
    # Refit one full bank to verify provenance, including perturbing test labels.
    seed=cfg['final_seeds'][0];fold=cfg['folds'][0]
    data=methods.v10.household_data(methods.ROOT/'v10/market/external_data/household_10min.csv',fold,mc)
    bank=methods.v9.fit_bank(data,mc,seed,cfg['offset'])
    methods0,b,y,state,meta,gates,models=methods.study(data,mc,seed,cfg['offset'],cfg['variants'][variant],bank)
    rr,yy,pool,j,_=methods.v9.direction_bank(data,bank,mc,'Wh_mae')
    old,_,_=methods.v10.make_decisions(rr,pool[j]['direction'],state,yy,bank['select'],bank['gate'],mc)
    np.testing.assert_array_equal(methods0['legacy_full'],old['legacy_gate'][0])
    checks['full_legacy_exact_frozen_v10_function_identity_first_bank']=True
    saved=np.load(HERE/'results/checkpoints'/f'{fold["name"]}_seed{seed}'/'predictions.npz')
    for name,pred in methods0.items():np.testing.assert_array_equal(pred[:,bank['test']],saved[variant+'__'+name])
    checks['first_bank_all_six_forecasts_independently_refit_exactly']=True
    changed={**data,'native':data['native'].copy(),'Y':data['Y'].copy()}
    changed['native'][bank['test']]+=10000.;changed['Y'][bank['test']]+=777.
    other,*_=methods.study(changed,mc,seed,cfg['offset'],cfg['variants'][variant],bank)
    for name in methods0:np.testing.assert_array_equal(methods0[name],other[name])
    checks['test_label_perturbation_leaves_all_forecasts_identical']=True
    # Independently calculate all n16 statistics and Holm adjustments.
    pivot=rows.groupby(['seed','method']).primary_loss.mean().unstack()
    expected_ps=[];expected_sign=[]
    for rec in primary.to_dict('records'):
        x=pivot[rec['candidate']].to_numpy();y0=pivot[rec['reference']].to_numpy();d=x-y0
        assert len(d)==16
        np.testing.assert_allclose([x.mean(),y0.mean(),d.mean()],[rec['candidate_mean'],rec['reference_mean'],rec['difference']],rtol=1e-12,atol=1e-14)
        pt=float(ttest_1samp(d,0).pvalue);wins=int((d < -1e-12).sum());losses=int((d>1e-12).sum())
        ps=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.
        np.testing.assert_allclose([pt,ps],[rec['p_t'],rec['p_sign']],rtol=1e-10,atol=1e-14)
        mm=x-.995*y0;upper=mm.mean()+t.ppf(1-.05/(2*4),15)*mm.std(ddof=1)/4
        np.testing.assert_allclose(upper,rec['practical_simultaneous95_high'],rtol=1e-11,atol=1e-14)
        expected_ps.append(pt);expected_sign.append(ps)
    for name,vals in [('p_t_holm',expected_ps),('p_sign_holm',expected_sign)]:
        ids=np.argsort(vals);adj=np.empty(4);v=np.asarray(vals)
        adj[ids]=np.minimum(1,np.maximum.accumulate(v[ids]*(4-np.arange(4))))
        np.testing.assert_allclose(adj,primary[name].to_numpy(),rtol=1e-10,atol=1e-14)
    checks['all_four_primary_contrasts_practical_bounds_and_Holm_independently_recomputed']=True
    # Direct algebraic random stress for the weighted router target, including zero direction.
    rg=np.random.default_rng(91271);base=rg.uniform(0,4,2000);delta=rg.normal(size=2000);delta[:10]=0
    yy=rg.uniform(0,4,2000);a=rg.uniform(0,1,2000);target=np.zeros(2000);nz=abs(delta)>1e-10
    target[nz]=np.clip((yy[nz]-base[nz])/delta[nz],0,1)
    const=abs(yy-base)-abs(delta)*abs(target)
    np.testing.assert_allclose(abs(yy-(base+a*delta)),abs(delta)*abs(a-target)+const,atol=2e-14)
    checks['router_native_MAE_identity_including_signed_and_zero_directions']=True
    checks['locked_source_unchanged_after_independent_review']=market_run.hashes()==before
    assert checks['locked_source_unchanged_after_independent_review']
    scope={
        'metadata_erratum':'Checkpoint data.primary_metric retains inherited standardized_target_MSE; actual saved/computed metric is next-hour mean-power native MAE in kW. Original metadata preserved.',
        'router_attribution':'Residual input vs residual state does not show t-significant improvement and is slightly worse; state vs global is also slightly worse. The1.87% package gain versus full legacy is not isolated evidence for input routing.',
        'final_labels':'Test native and standardized labels perturbed at fixed observable features; all six forecast arrays unchanged for independently rebuilt first bank.',
        'upstream':'Full legacy uses original full gate; early legacy is frozen before residual fit. Null residual gate returns early, not full legacy.',
        'honesty':'Chronological holdout residuals, not rolling-refit cross-fitting. No universal risk guarantee from block-SE heuristic gate.',
        'external_validity':'One household, same2009/2010 targets already examined in v10;16 computational seeds conditional on fixed target series, four paths share labels.',
        'selection':'Tetouan-only variant selection, but selected median3 development max-zone mean ratio1.1572 shows heterogeneous development outcomes; no all-zone robustness claim.',
        'lock_scope':'Market source lock covers local source/protocol/selected parameters/stats; old dependencies and raw input immutability require the root restored-baseline hash audit.',
        'review_scope':'All32 saved checkpoint losses and recorded boundaries; one full upstream refit and label-perturbation test, not32 independent retrainings.',
        'final_changes':'No source, checkpoint or final performance/statistical output modified.'}
    report=dict(status='passed_with_documentation_erratum',checks=checks,n_checks=len(checks),
        checkpoints_checked=len(checkpoints),primary_rows_checked=len(primary),
        max_saved_MAE_recalculation_error=maximum_mae_error,max_state_recalculation_error=maximum_state_error,
        inherited_primary_metric_values=sorted(metadata_primary),findings=scope,source_hashes=before)
    (HERE/'INDEPENDENT_REVIEW.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    lines=['# MarketForge v11 독립 검토','',
       '최종 소스·선택값·실험 결과를 수정하지 않고 검토했다. 재계산과 정보 순서에서 결과를 무효화하는 문제는 발견하지 않았고, 상속된 지표 메타데이터의 정정 설명이 필요하다.','',
       '## 확인한 근거','',
       f'32개 checkpoint의 192개 저장 예측에서 native MAE와 상태별 기여를 재계산했다. 최대 MAE 차이는 {maximum_mae_error:.3g}, 상태별 차이는 {maximum_state_error:.3g}다. 네 availability 경로는 .85/.05/.05/.05로 가중되며 같은 정답을 공유한다.',
       '',
       '첫 최종 시드·첫 fold에서 upstream bank를 독립적으로 다시 학습하고, 여섯 최종 예측 배열이 저장값과 정확히 일치함을 확인했다. 같은 bank에서 원본 v10 legacy_gate 호출과 v11 legacy_full도 정확히 같다. test native 라벨과 standardized 라벨만 크게 바꾸고 관측 가능한 입력은 고정했을 때 여섯 예측이 모두 불변이었다.',
       '',
       '학습·개발·test target 경계와 residual/router/final gate 간 5-origin purge를 확인했다. early legacy는 residual target 이전 select 구간에서 고정하며, 나중에 전체 gate로 다시 맞춘 full legacy를 잔차 기준으로 소급 사용하지 않는다. 이는 시간 순서 holdout이고 rolling-refit OOF는 아니다.',
       '',
       'n16으로 두 fold를 먼저 평균한 네 primary 비교, t/sign p, Holm 보정, .5% 실용 동시구간 상한을 독립 계산했다. 모두 저장값과 일치했다. signed/zero direction을 포함한 router의 |delta|-가중 median MAE 항등식도 확인했다.',
       '',
       '## 지표 메타데이터 정정','',scope['metadata_erratum'],
       '',
       '## 해석상 경계','',
       '전체 residual_input 대 보존된 full legacy는 MAE 약1.8729% 개선됐다. 그러나 input router는 state router보다 평균0.01533% 나빴고 t Holm p=.1642였다. state는 global보다0.001213% 나빴다. 따라서 이득을 입력별 router의 독립 기여로 제시하면 안 된다. 사전 선택된 input 결과를 보존하며 final을 본 뒤 global로 교체하지 않는다.',
       '',
       '선택된 median3는 Tetouan 개발 평균비율 기준으로 고른 것이며, 가장 나쁜 개발 zone의 평균비율1.1572를 숨기면 안 된다. 모든 도메인에서 개선된다는 결론은 지원하지 않는다. 외부 정답은 v10에서 이미 사용한 동일 가구2009/2010이며, 새 시드는 새로운 외부 가구가 아니다.',
       '',
       'zero gate는 early legacy로 돌아간다. full legacy와 완전히 같은 fallback이 아니다. block-SE gate는 경험적 정규화이며 미래 손해를 막는 유한표본 보장은 아니다. 가중 상태별 guardrail은 저장된 test에서 확인한 조건평균이며 개인 시드나 새 가구에 대한 보장은 아니다.',
       '',
       '## 검토 범위','',
       '전체32 checkpoint 손실과 기록된 시간 경계를 확인했으나 독립 재학습은 첫 bank 하나다. 상위 루트의 복원 baseline hash 검사는 동결 의존 소스와 원자료 보존을 별도로 확인해야 한다. 본 검토는 실험 코드와 결과를 바꾸지 않았고, 새 최종 후보나 임계값을 선택하지 않았다.','']
    (HERE/'INDEPENDENT_REVIEW.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in report.items() if k not in ['source_hashes','findings']},ensure_ascii=False))


if __name__=='__main__':main()
