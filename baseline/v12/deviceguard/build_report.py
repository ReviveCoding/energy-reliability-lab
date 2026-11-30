from __future__ import annotations
import json,shutil,platform,sys,os
import numpy as np,pandas as pd,scipy
from methods import HERE,LAB
from analysis import read_csv,dump,primary_frame,sha
from run import sources

def table(df):
    columns=list(df.columns);lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for row in df.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{x:.8g}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |')
    return '\n'.join(lines)

def main():
    c=json.loads((HERE/'protocol.json').read_text());a=c['v12'];selected=a['selected_candidate']
    out=HERE/'results';s=json.loads((out/'SUMMARY.json').read_text());r=read_csv(out/'per_seed.csv');p=read_csv(out/'primary_comparisons.csv')
    ag=read_csv(out/'aggregate.csv');primary=primary_frame(r,c);metric=a['primary_metric']
    err=json.loads((HERE/'errata_v11/PROVENANCE.json').read_text())
    dv=json.loads((HERE/'DEVELOPMENT_SELECTION.json').read_text());sel=json.loads((HERE/'CANDIDATE_SELECTION.json').read_text())
    verify=json.loads((out/'VERIFICATION.json').read_text());replay=json.loads((HERE/'REPLAY_VERIFICATION.json').read_text())
    reference=json.loads((HERE/'REFERENCE_EQUIVALENCE.json').read_text());assert reference['passed']
    assert sources()==json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    stages=[]
    for stage in ('development','selection','results'):
        frame=primary_frame(read_csv(HERE/stage/'per_seed.csv'),c)
        means=frame.groupby('policy')[metric].mean()
        stages.append(dict(stage=stage,n_seeds=int(frame.seed.nunique()),candidate=selected,J=float(means[selected]),
            percent_vs_v10=float(100*(means[selected]/means.audit_gate_mean-1)),
            percent_vs_v11=float(100*(means[selected]/means.conditional_adaptive_monitor-1))))
    slices=primary.groupby(['condition','policy'])[metric].mean().unstack()
    slice_table=pd.DataFrame([dict(condition=x,candidate=slices.loc[x,selected],v10=slices.loc[x,'audit_gate_mean'],
        v11=slices.loc[x,'conditional_adaptive_monitor'],none=slices.loc[x,'none'],
        percent_vs_v10=100*(slices.loc[x,selected]/slices.loc[x,'audit_gate_mean']-1),
        percent_vs_none=100*(slices.loc[x,selected]/slices.loc[x,'none']-1)) for x in c['v10']['scenarios']])
    costcols=['mse_mean','price_component','upfront_total_cost','actual_deployment_cost','monitor_extra_query_cost','monitor_label_cost','monitor_pending','deployment_launch_clock']
    costs=primary.groupby('policy')[costcols].mean().reset_index()
    macro=primary.groupby(['seed','policy'])[metric].mean().unstack()
    budget_rows=[]
    for (response,budget,price),g in r.groupby(['response_type','budget_per_case','price']):
        x=g.groupby('policy')[metric].mean()
        budget_rows.append(dict(response=response,budget=budget,price=price,candidate=x[selected],v10=x.audit_gate_mean,
            percent_vs_v10=100*(x[selected]/x.audit_gate_mean-1)))
    sensitivity=pd.DataFrame(budget_rows);sensitivity.to_csv(HERE/'heterogeneity.csv',index=False,float_format='%.17g')
    slice_table.to_csv(HERE/'primary_condition_summary.csv',index=False,float_format='%.17g')
    costs.to_csv(HERE/'cost_wait_decomposition.csv',index=False,float_format='%.17g')
    null=r[r.response_type=='null'].groupby('policy')[[metric,'mse_mean','total_actual_cost','purchases','monitor_requested']].mean().reset_index()
    null.to_csv(HERE/'null_response_summary.csv',index=False,float_format='%.17g')
    full=ag.pivot(index=['condition','response_type','budget_per_case','price'],columns='policy',values='J')
    diff=100*(full[selected]/full.audit_gate_mean-1)
    worst=diff.sort_values(ascending=False).head(5).reset_index(name='percent_vs_v10')
    err_decomposition={col:float(costs.set_index('policy').loc[selected,col]-costs.set_index('policy').loc['audit_gate_mean',col]) for col in costcols}
    flags=dict(final_summary=s,errata=dict(original_aggregate=320,corrected_aggregate=480,original_cv=480,corrected_cv=720,
        primary_unchanged=err['primary_unchanged'],corrected_old_best=err['corrected_retrospective_best']),
        development_selection=dv,selection=sel,stage_comparison=stages,
        final_candidate_minus_v10_decomposition=err_decomposition,primary_slices=slice_table.to_dict('records'),
        worst_descriptive_slices=worst.to_dict('records'),all_results_complete=verify['checks']['full_grid_including_literal_null'],
        validation_pass=verify['all_passed'] and replay['all_identical'],new_real_data=False,
        original_updater_preserved=True,all_metadata_preknown_batch=True,waiting_opportunity_cost_in_J=False,
        unbounded_MSE_risk_certificate=False,end_to_end_DP=False,post_final_retuning=False)
    dump(HERE/'KEY_FINDINGS.json',flags)
    dump(HERE/'VERIFICATION.json',dict(result_verification=verify,replay=replay,reference_equivalence=reference,
        tests_log='TESTS_FINAL.log',source_lock_unchanged=True,errata_inputs_unchanged=err['original_files_unchanged'],
        final_results_frozen=True))
    dump(HERE/'ENVIRONMENT.json',dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,
        scipy=scipy.__version__,CPU_only=True,pyc_disabled=True,threads={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')}))
    for name in ('per_seed.csv','primary_comparisons.csv'):shutil.copyfile(out/name,HERE/name)
    decision='승격 기준을 통과했다.' if s['promotion_pass'] else '승격 기준을 통과하지 못했다. 기본 대조는 audit_gate_mean으로 유지한다.'
    report=f'''# DeviceGuard-Sense v12 결과

## 1. 판단과 범위

선택 후보는 {selected}이다. {decision} 최종 macro J는 {s['selected_macro_J']:.10f}, 강한 v10 gate는 {s['v10_macro_J']:.10f}, v11 선택 정책은 {s['v11_macro_J']:.10f}, sensitivity는 {s['sensitivity_macro_J']:.10f}다. 아래 비교는 같은 새 합성 RNG seed를 짝지은 결과이며 새로운 실제 전력 자료가 아니다.

전체 batch의 metadata가 사전에 알려지고 배포 시작을 미룰 수 있는 기존 계약을 유지했다. 감시는 이 batch에서 구매한 label이 target+2 이후 성숙하면 이후 결정을 재평가하는 방식이다. 실제 strict-online meter 서비스, 임의 분포 이동 안전성, 전체 DP의 검증으로 해석하지 않는다.

## 2. v11 최초 기록과 null 정정

v11 최초 aggregate는320셀, 최초 gain CV는480행이었다. 문서의 CV 설명은3response를 모두 사용했다고 했지만 실제로는 homogeneous/heterogeneous만 있었다. pandas 기본 파싱이 문자열 null을 결측값으로 변환했고 groupby가 이를 제외했다.

정정 aggregate는480셀, 과거 개발 CV는720행이다. 누락된 null 집계160셀과 CV240행을 복원했다. 원시 최종7680행 중 null2560행은 원래 존재했다. 기존 CV480행은 같은 계산값으로 유지됐고 heterogeneous/.5/.02 primary640행도 바뀌지 않았다. 정정 과거 CV 최선은 {err['corrected_retrospective_best']['prior']}, ridge={err['corrected_retrospective_best']['ridge']}였다. 이를 이용해 v11을 소급 재선택하지 않았다.

| 항목 | 최초 문구 또는 산출물 | 교정 문구 또는 산출물 | 근거 |
| --- | --- | --- | --- |
| CV 범위 | all5conditions3responses | 최초에는 실제2response, 교정 후3response | original_DEVELOPMENT_SELECTION.json, original_gain_cv.csv, corrected_gain_cv.csv |
| CV 셀 수 | 480행 | 720행, null240행 복원 | errata_v11/PROVENANCE.json |
| 최종 aggregate | 320셀 | 480셀, null160셀 복원 | original_aggregate.csv, corrected_aggregate.csv |
| primary | heterogeneous/.5/.02 640행 | 동일640행, 계산값 불변 | primary_unchanged 검증 |

ERRATA_KO.md, errata_v11/original_ 파일, corrected_ 파일 및 PROVENANCE.json이 최초 기록과 정정값을 함께 보존한다. pandas의 공식 IO 문서는 기본 NA 문자열에 null이 포함되며 keep_default_na=False와 na_values=['']로 빈 필드만 결측 처리하는 방법을 설명한다: https://pandas.pydata.org/docs/user_guide/io.html . 이번 수정은 이 명시적 파싱과 기대 Cartesian 조합 검증을 함께 사용했다.

## 3. 수정 범위와 기여 분리

기존 updater와 원래 sensitivity 기반 순위는 유지했다. v10 source screen, 고정32가구 audit, state별 pooled gain의 양수 gate를 먼저 적용한다. state가 이 gate에서 거부되면 조건부 모형이나 감시가 다시 허용할 수 없다. 원래 base_score가 가격 이하인 case도 제외한다. 조건부 gain 모형은 남은 case를 추가로 거부할 수 있을 뿐이며, 통과한 case는 원래 순위로 구매한다.

anchor_static은 이 조건부 거부만 적용한다. anchor_monitor는 승인 state당 cutoff마다 최대4개 query를 구매하고 성숙한 label로 같은 조건부 모형을 갱신한다. anchor_monitor_horizon은 그 label이 해당 state의 마지막 구매 가능 의사결정 전에 성숙하지 못하면 구매하지 않는다. 현재 이후 실제 계획된 감시 수를 예약하고, 배포와 공유하는 query 및 중복 target label은 한 번만 비용에 넣는다. 이 비용은 실제 통화가 아닌 시뮬레이터 단위다.

v11의 전체 대체 후보 conditional_adaptive_monitor는 ridge10/source_score 및 적응형 audit 원형을 그대로 대조로 실행했다. v12 개발 설정을 그 대조에 덮어쓰지 않았다. adaptive audit의 EVSI 근사, 지연 없는 초기 배포를 가정한 가치 과대평가 문제는 v11 대조의 한계이며 v12가 EVSI 최적성을 입증한 것이 아니다.

## 4. 개발·선택·최종의 분리

개발4seed에서5조건,3response,2prior,3ridge,2fold의720개 CV 셀을 전부 계산했다. 가구를 fold 사이에 분리했으며 선택한 설정은 prior={dv['selected_prior']}, ridge={dv['selected_ridge']}다. 별도 선택4seed에서3후보를 비교했고, 조건별 손해 기준을 충족한 후보가 존재했는지는 {sel['any_eligible']}다. 최종16seed 이전에 소스·설정·선택을 PROTOCOL_LOCK.json으로 잠갔다.

{table(pd.DataFrame(stages))}

development의 정책 실행은 사전 기본 prior/ridge로 수행한 초기 탐색 결과이며, 그 뒤 같은 단계의 audit 자료만으로 CV를 계산했다. selection은 선택된 learner와 다른 seed, results는 잠긴 후보와16개 최종 seed다. 세 단계의 수치 차이는 동일 표본에서 순차적으로 개선된 양으로 해석할 수 없다. 최종 결과를 보고 재튜닝하지 않았다.

## 5. 주요 짝지은 비교

J=MSE+price×(initial audit+deployment query+monitor extra query+monitor labels)/decision cases다. 단위는 공개 outcome 표준화 제곱 단위이며, 대기 기회비용은 포함하지 않는다. 음의 diff/relative_percent는 후보의 개선이다. 독립 단위는 seed이며5조건을 seed 안에서 먼저 평균했다. CI는 점별95% paired t 구간이고 Holm은 사전 지정3개 family 안에서 각각 적용했다.

{table(p[['candidate','reference','scope','n_pairs','relative_percent','diff','ci_low','ci_high','p_holm','wins','ties','losses']])}

## 6. 조건별 성능과 비용·대기

{table(slice_table)}

{table(costs)}

평균 개선은 seed마다 개선되었다는 뜻이 아니다. 위 primary 표의 wins/ties/losses는 macro 또는 지정 condition에서 짝지은 seed 방향이다. 안정 조건은 ar1/seasonal이며, regime_shift/post_sentinel_shift/after_current_audit_shift는 각각 따로 평가했다. 승격에는 sensitivity와 v10 gate 모두에 macro0.5% 이상 개선과 Holm p<.05, 안정 각 조건 양 기준 대비 손해1% 이하, 세 shift 각 조건 no-query 대비 손해0.5% 이하를 요구했다.

최종 gate 판정: {json.dumps(s['gates'],ensure_ascii=False)}

마지막에 성숙하지 못할 감시 label을 제거하면 그 정보가 배포 의사결정을 바꿀 가능성이 없는 비용을 줄인다. 다만 절약된 예산으로 추가 배포 구매가 가능해져 총 J가 반드시 개선되는 정리는 아니다. 그 차이는 anchor_monitor_horizon 대 anchor_monitor의 사전 지정 비교로 판단한다. 이미 승인된 state의 잘못된 구매를 완벽히 막거나, 감시 label 도착 이전의 손해를 회수하는 방법도 아니다.

## 7. 전체 response·가격·예산과 null

{table(sensitivity)}

{table(null)}

전체 grid는16×5×3×2×2×7={len(r)}행이며 aggregate는{len(ag)}셀이다. null 응답도 포함했다. 위 null 표는 가격·예산·조건의 기술 평균으로, heterogeneous primary와 다른 estimand다. null의 예측 오차나 query 비용이0이어야 하는 것은 아니지만, target-weather 반응이 없어 불필요 구매 위험을 확인하는 대조다.

다음은 선택 후보 대 v10 gate의 가장 나쁜5개 집계 slice다. 사후 기술 진단이며 별도 확인 표본이나 추가 튜닝 근거로 쓰지 않았다.

{table(worst)}

## 8. 검증과 남은 한계

전체 조합 완전성, 모든 response의 audit receipt, 모든 가격·예산의 monitor query 공유와 label 중복 비용, 총 cap, J, label 성숙, 실제 paired gain 항등식, anchor 거부 불변식, primary CI/Holm/seed 방향을 원시 결과에서 다시 계산했다. 첫 개발 seed를 수정하지 않은 v11 원래 생성기로 별도 실행해 네 대조 정책240행의14개 성능·비용 지표가 최대1e-12 미만의 오차로 일치함도 확인했다. 사용하지 않은 private query와 label을 NaN으로 바꿔도 결정·모형 hash·비용이 같았으며 미래 private 값 변경도 label 성숙 전 결정에 영향을 주지 않았다. 이 검사는 metadata 선공개 계약을 운영 스트리밍 계약으로 바꾸지 않는다.

첫 최종 seed {replay['seed']}의 전체 생성기를 재실행해8개 원시 CSV가 byte-identical함을 확인했다. 이는 새 독립 성능 표본이 아니다. 소스 lock도 유지됐다. 초기 개발 검증은 모든 계산 assertion과 VERIFICATION.json 저장을 통과한 뒤 terminal JSON 출력의 NumPy bool 직렬화에서 중단됐다. 최초 로그와 소스를 initial_failures에 보존하고 출력 변환만 고쳤다. EXECUTION_FAILURES.json에 경위를 기록했고 정책이나 수치를 수정하지 않았다.

조건부 gain 회귀와 state gate는 경험적 추정이다. squared loss는 unbounded이며 유한표본 위험 보장이나 simultaneous confidence certificate를 주장하지 않는다. audit 및 monitor target label은 별도 DP 메커니즘 없이 사용하므로 전체 파이프라인의 household DP도 주장하지 않는다. 공통 counterfactual audit bank는 시뮬레이터에서 사전 생성하며, source screen이 거부한 정책은 그 관측에 따른 구매 결정을 하거나 비용을 부담하지 않는다. 실제 서비스의 요청 callback과 관측 생성 비용을 측정한 구현은 아니다. launch clock은 기록하지만 기다리며 잃는 서비스 가치는 J에 없다. 고정된 실제 운영 비용이나 실제 센서 배치 효율을 검증한 결과가 아니다.

## 9. 증거 파일

protocol.json과 PREREGISTERED_PLAN.json: 사전 계획. DEVELOPMENT_SELECTION.json/CANDIDATE_SELECTION.json: 단계별 선택. PROTOCOL_LOCK.json: 최종 이전 잠금. results/per_seed.csv와 primary_comparisons.csv: 원시 결과와 확증 비교. results/audit_queries.csv/receipts.csv/monitor_queries.csv/monitor_updates.csv/stream_trace.csv: 모든 slice의 구매·성숙·비용 이력. VERIFICATION.json과 REPLAY_VERIFICATION.json: 검증. REPRODUCE.md: 실행 명령. 연구적 신규성이나 외부 일반화를 별도의 증거 없이 주장하지 않는다.
'''
    (HERE/'REPORT_KO.md').write_text(report)
    print(json.dumps(dict(candidate=selected,promotion=s['promotion_pass'],raw_rows=len(r),aggregate_cells=len(ag),report='REPORT_KO.md'),indent=2))
if __name__=='__main__':main()
