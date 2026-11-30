"""Independent acquisition/settlement review; final code and output stay fixed."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,json,copy,importlib.util
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
import numpy as np,pandas as pd
import methods as m
spec=importlib.util.spec_from_file_location('device_v11_independent_review_runner',HERE/'run.py')
runner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=runner;spec.loader.exec_module(runner)


def information_probes(cfg):
    """Controlled private-payload poison test, with public batch metadata fixed."""
    H,K=128,24;shape=(3,H,1,K);n=int(np.prod(shape))
    ix=np.indices(shape);state=ix[0].ravel();case=ix[3].ravel()
    cutoff=case.astype(float)
    meta=dict(shape=shape,state=state,group=4*state+case//6,base_score=np.full((2,n),.5),
        age=np.full(n,9.),channel_x=np.zeros((n,6)),sensitivity=np.ones(n),
        query_gain=np.ones((2,n)),query_mean=np.zeros((2,n)),eligible=np.ones((2,n),bool),priority=np.arange(n))
    qd=dict(readings=[np.full(shape,.1),np.full(shape,.2)],cutoff=cutoff,
        target=cutoff+6,arrival=np.stack([cutoff+.25,cutoff+.75]),deadline=cutoff+1)
    y=np.full((H,1,K),.4);base=np.zeros(shape);rows=[]
    for state0 in [1,2]:
        for h in range(8):
            for g in range(4*state0,4*state0+4):
                r=dict(state=state0,group=g,household_id='initial_'+str(h),fitted_actual_gain=.1,base_score=.5)
                r.update({f'x{j}':v for j,v in enumerate([1.,.5,0.,0.,0.,.5])});rows.append(r)
    receipt=dict(total_upfront_cost=192.,deployment_launch_clock=1.)
    original=m.monitor_policy(meta,qd,base,y,rows,receipt,cfg,.5,.02,False)
    choice,account,queries,updates,trace=original
    requested={r['position'] for r in queries};labels={(r['household_index'],r['window'],r['case']) for r in queries}
    poisoned=copy.deepcopy(qd);py=y.copy();reading=poisoned['readings'][0].ravel()
    for p in range(n):
        if p not in requested:reading[p]=np.nan
    for index in np.ndindex(py.shape):
        if index not in labels:py[index]=np.nan
    other=m.monitor_policy(meta,poisoned,base,py,rows,receipt,cfg,.5,.02,False)
    np.testing.assert_array_equal(choice,other[0]);assert account==other[1]
    assert [r['model_sha256'] for r in updates]==[r['model_sha256'] for r in other[3]]
    # Change only private readings/targets for case12 and later. Their labels
    # cannot mature before cutoff21 under target+2 and strict settlement.
    future=copy.deepcopy(qd);fy=y.copy();fy[:,:,12:]+=10000.
    future['readings'][0][:,:,:,12:]+=10000.
    third=m.monitor_policy(meta,future,base,fy,rows,receipt,cfg,.5,.02,False)
    np.testing.assert_array_equal(choice[cutoff<=20],third[0][cutoff<=20])
    assert all(r['label_arrival_clock']<r['used_at_clock'] for r in queries if 'used_at_clock' in r)
    return dict(unrequested_private_payload_poison_invariant=True,
        future_private_payload_cannot_change_pre_maturity_decisions=True,
        unchanged_public_batch_metadata=True,requested_positions=len(requested),
        unique_purchased_labels=len(labels),total_cases=n,probe_is_not_extra_performance_seed=True)


def main():
    cfg=json.loads((HERE/'protocol.json').read_text());before=runner.sources()
    assert before==json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    out=HERE/'results';r=pd.read_csv(out/'per_seed.csv');aq=pd.read_csv(out/'audit_queries.csv')
    receipt=pd.read_csv(out/'receipts.csv');mq=pd.read_csv(out/'monitor_queries.csv');updates=pd.read_csv(out/'monitor_updates.csv')
    traces=pd.read_csv(out/'stream_trace.csv');checks={}
    assert len(r)==7680 and r.seed.nunique()==16
    total=r.upfront_total_cost+r.actual_deployment_cost+r.monitor_extra_query_cost+r.monitor_label_cost
    np.testing.assert_allclose(total,r.total_actual_cost,rtol=0,atol=1e-10)
    np.testing.assert_allclose(r.mse_mean+r.price*total/r.decision_cases,r.total_objective_mse_plus_price,rtol=0,atol=1e-12)
    assert (total<=np.floor(r.budget_per_case*r.decision_cases)+1e-9).all()
    checks['all7680_rows_total_cost_J_and_caps_recomputed']=True
    ak=['seed','condition','response_type','audit_kind','price']
    rec=receipt.set_index(ak)
    receipt_errors=[]
    for key,g in aq.groupby(ak):
        rr=rec.loc[key];labels=g[['household_id','window','case']].drop_duplicates()
        expected=g.query_cost.sum()+len(labels)*cfg['study']['target_label_cost']
        receipt_errors.append(abs(expected-rr.total_upfront_cost))
        assert len(g)==rr.queries and len(labels)==rr.unique_labels
        assert rr.deployment_launch_clock>g.label_arrival_clock.max()
        assert (g.measurement_clock<g.arrival_time).all() and (g.arrival_time<=g.deadline).all()
        assert (g.deadline<g.target_time).all() and (g.target_time<g.label_arrival_clock).all()
        if key[3]=='adaptive':
            previous=-np.inf;households=set()
            for stage,part in g.groupby('audit_stage'):
                assert part.measurement_clock.min()>previous
                now=set(part.household_id);assert not now&households
                households|=now;previous=part.label_arrival_clock.max()
    assert max(receipt_errors)==0
    checks['all_audit_receipts_unique_label_costs_and_prospective_batches']=True
    # Associate the shared counterfactual acquisition bank with each policy's fee.
    for row in r.itertuples():
        if row.policy in ['none','sensitivity_optional']:
            assert row.upfront_total_cost==0
        elif not row.screen_pass:
            assert row.total_actual_cost==0 and row.actual_deployment_cost==0
        else:
            kind='adaptive' if 'adaptive' in row.policy else 'fixed'
            price=row.price if kind=='adaptive' else -1.
            rr=rec.loc[(row.seed,row.condition,row.response_type,kind,price)]
            assert row.upfront_total_cost==rr.total_upfront_cost
            assert row.deployment_launch_clock==rr.deployment_launch_clock
    checks['policy_upfront_fees_match_paid_bank_or_zero_rejection']=True
    pk=['seed','condition','response_type','budget_per_case','price','policy']
    indexed=r.set_index(pk);max_monitor_error=0.
    assert not mq.duplicated(pk+['position']).any()
    for key,g in mq.groupby(pk):
        rr=indexed.loc[key]
        labels=g[['household_id','window','case']].drop_duplicates()
        expected_label=len(labels)*cfg['study']['target_label_cost']
        errors=[abs(g.query_extra_cost.sum()-rr.monitor_extra_query_cost),
                abs(expected_label-rr.monitor_label_cost),abs(g.label_cost.sum()-expected_label)]
        max_monitor_error=max(max_monitor_error,*errors)
        assert len(g)==rr.monitor_requested and len(labels)==rr.monitor_labels
        assert len(g)-g.query_extra_cost.sum()==rr.monitor_query_overlap
        used=g[g.used_at_clock.notna()]
        assert len(used)==rr.monitor_rows_used and len(g)-len(used)==rr.monitor_pending
        assert (used.label_arrival_clock<used.used_at_clock).all()
        assert (g.measurement_clock<g.arrival_time).all() and (g.arrival_time<=g.deadline).all()
        assert (g.deadline<g.target_time).all()
        assert g[g.used_at_clock.isna()].residual.isna().all()
    assert max_monitor_error==0
    checks['primary_slice_monitor_query_overlap_label_dedup_and_pending_costs']=True
    assert (updates.latest_label<updates.clock).all()
    for key,g in traces.groupby(pk):
        rr=indexed.loc[key];last=g.iloc[-1]
        assert last.cumulative_deployment_cost==rr.actual_deployment_cost
        assert last.cumulative_monitor_extra==rr.monitor_extra_query_cost+rr.monitor_label_cost
    checks['settled_update_times_and_final_stream_ledger_match']=True
    np.testing.assert_allclose(aq.fitted_actual_gain,2*aq.residual*aq.fitted_delta-aq.fitted_delta**2,atol=1e-12)
    used=mq[mq.used_at_clock.notna()]
    np.testing.assert_allclose(used.fitted_actual_gain,2*used.residual*used.fitted_delta-used.fitted_delta**2,atol=1e-12)
    checks['paid_audit_and_monitor_actual_gain_identity']=True
    evidence={}
    for version in [8,9,10,11]:
        old=json.loads((m.LAB/f'v{version}/deviceguard/protocol.json').read_text())
        text=old['study']['counterfactual_scope'];assert 'All batch metadata is stipulated known' in text
        evidence[str(version)]=text
    checks['all_batch_metadata_available_contract_predates_v11']=True
    probes=information_probes(cfg);checks.update({k:v for k,v in probes.items() if isinstance(v,bool) and k.endswith('invariant')})
    checks['future_private_payload_pre_maturity_invariant']=probes['future_private_payload_cannot_change_pre_maturity_decisions']
    assert before==runner.sources();checks['locked_scientific_sources_unchanged']=True
    summary=json.loads((out/'SUMMARY.json').read_text())
    findings={
        'initial_metadata_concern_resolved':'Review initially flagged all-future-metadata ranking as noncausal under strict streaming. v8/v9/v10 and the already locked v11 counterfactual_scope explicitly stipulate all batch metadata known; no posthoc contract expansion was made.',
        'real_limit':'Known batch metadata includes later-case old readings/features; these results are not an end-to-end online meter service with metadata arriving only at its cutoff.',
        'private_payload':'Query readings only requested positions; target y only requested pending labels after maturity. Controlled poison and future-value perturbation tests passed.',
        'accounting_scope':'Monitor raw logs cover budget.5,price.02 for all response types; all7680 rows have arithmetic ledger checks, but non-primary monitor purchase IDs are not saved individually.',
        'simulation_vs_service':'study_seed precomputes shared counterfactual audit banks and fits before per-policy screens; rejected policies are not charged or dependent on these values, but this is not a deployed callback-materialization service demonstration.',
        'trigger_reservation':'remaining_monitor=3*(maximum_total_queries-actual_queries_so_far) conservatively keeps skipped past trigger queries reserved. It is budget-safe but does not fully recycle trigger savings; selected periodic policy is unaffected.',
        'guarantees':'Ridge, EVSI allocation and household sandwich SE are heuristics. New target audit/monitor labels are not an end-to-end DP mechanism. Waiting opportunity cost excluded.',
        'result_status':'Selected periodic monitored candidate fails locked promotion; no success/default claim. Retained baseline comparisons and all failures remain visible.'}
    report=dict(status='passed_with_scope_limits',checks=checks,n_checks=len(checks),raw_rows=len(r),
        audit_rows=len(aq),monitor_logged_rows=len(mq),max_receipt_error=max(receipt_errors),max_monitor_cost_error=max_monitor_error,
        information_probes=probes,batch_contract_evidence=evidence,findings=findings,final_summary=summary)
    (HERE/'INDEPENDENT_REVIEW.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    text='''# DeviceGuard v11 독립 정보·비용 검토

최종 소스와 실험 결과를 수정하지 않았다. 명시된 counterfactual batch 계약 아래에서 구매·성숙·비용 경계를 확인했으며, 엄격한 온라인 meter 서비스로 확대할 수 없다.

## 기존 정보 계약과 초기 우려의 해소

monitor_policy는 현재 tick에서 모든 남은 case의 metadata score를 예산 배분에 사용한다. 처음에는 각 cutoff에 metadata가 새로 도착하는 strict-online 계약과 충돌할 가능성을 지적했다. 이후 v8/v9/v10과 이미 잠긴 v11의 study.counterfactual_scope가 모두 전체 batch metadata의 선공개를 명시함을 직접 확인했다. 따라서 새로 허용 범위를 바꾼 것이 아니며, 그 기존 조건에서 현재 계산을 평가한다. 미래 case의 old reading 등 metadata까지 이미 알려진 조건이고, 실시간 meter forecasting 성능의 증거로 제시하면 안 된다.

## 실제 query reading과 target의 정보 경계

MaturedMonitor.request는 요청 position의 reading만 사용하고, target residual은 pending 구매 라벨이 target+2를 지나 현재 clock보다 먼저 성숙한 경우에 settle에서만 만든다. 미구매 reading과 미구매 label을 NaN으로 바꾼 통제 시험에서 모든 구매 결정·model update hash·비용이 불변이었다. 미래 case의 reading과 target만 크게 바꿔도 해당 label 성숙 전의 구매 결정은 불변이었다. 테스트는 추가 성능 시드가 아니다.

## 비용과 시점의 독립 재계산

7,680행의 upfront·deployment·monitor 추가 query·monitor label 비용 합, J, 전체 cap을 재계산했다. 모든 audit receipt의 query 수와 household/window/case 단위 중복 제거 label 수를 원시 구매 행에서 다시 세었다. 적응형 다음 batch는 이전 batch의 모든 label 성숙 후 새 household에 구매한다.

주요 budget.5/price.02에 저장된 모든 monitor query에서 같은 deployment query 공유는 한 번만 지불하며, monitor 전용 query만 추가 비용이 된다. 라벨은 같은 household/window/case에서 한 번만 지불한다. 아직 성숙하지 않은 label도 비용에는 포함되며 residual과 model update에는 들어가지 않는다. monitor update의 latest_label<clock과 마지막 stream 누적 비용이 정책 결과와 일치했다.

다른 budget/price의 monitor 개별 구매 ID는 저장되지 않아 그 영역은 집계 산술과 실행 코드 검사 범위다. 모든 조건의 개별 monitor 구매 ledger를 독립 재구성했다고 과장하지 않는다.

## 제한과 결과 판단

study_seed는 benchmark의 공통 counterfactual audit bank를 미리 계산한다. screen에서 거부된 정책은 그 관측을 사용한 의사결정이나 비용을 가지지 않지만, 실제 callback 서비스가 거부 시 관측 자체를 생성하지 않는 운영 구현을 입증한 것은 아니다.

trigger monitor는 과거 tick에서 줄인 query 수까지 남은 worst-case reserve에 계속 포함한다. cap에는 보수적이지만 절감 비용을 deployment에 모두 되돌리지 않는다. 이는 최종 선택된 periodic monitor에는 적용되지 않는 trigger arm의 성능 해석상 한계다. 최종 자료를 보고 해당 로직을 다시 맞추지 않았다.

선택 후보는 잠긴 승격 기준을 통과하지 못했다. source-score prior와 ridge, 예상 정보가치 배분, sandwich SE는 경험적 설계이며 shift-robust 가치 보장이나 전체 DP 보장을 주지 않는다. 초기 audit 때문에 생기는 launch 지연은 기록하지만 J에 기회비용을 포함하지 않는다. 이 검토가 그 한계를 해소한 것으로 표시하지 않는다.
'''
    (HERE/'INDEPENDENT_REVIEW.md').write_text(text)
    print(json.dumps({k:v for k,v in report.items() if k not in ['batch_contract_evidence','findings','final_summary']},ensure_ascii=False))


if __name__=='__main__':main()
