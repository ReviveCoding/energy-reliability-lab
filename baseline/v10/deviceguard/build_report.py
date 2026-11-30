"""Read-only analysis of completed, verified final CSVs; writes report artifacts."""
import json
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main():
    cfg=json.loads((HERE/'protocol.json').read_text());verify=json.loads((HERE/'VERIFICATION.json').read_text())
    f=pd.read_csv(HERE/'results/per_seed.csv',keep_default_na=False);p=pd.read_csv(HERE/'results/primary_comparisons.csv')
    macro=pd.read_csv(HERE/'results/macro_comparison.csv').iloc[0]
    sl=f[f.response_type.eq('heterogeneous')&f.budget_per_case.eq(.5)&f.price.eq(.02)]
    means=sl.groupby(['condition','policy']).mean(numeric_only=True)
    names=['ar1','seasonal','regime_shift','post_sentinel_shift','after_current_audit_shift']
    mainrows=[]
    for c in names:
        a=means.loc[c,'audit_gate_mean'];b=means.loc[c,'sensitivity_optional'];n=means.loc[c,'none']
        pr=p[p.condition.eq(c)&p.contrast.eq('candidate_vs_sensitivity')].iloc[0]
        mainrows.append([c,f'{b.total_objective_mse_plus_price:.8f}',f'{a.total_objective_mse_plus_price:.8f}',f'{100*(a.total_objective_mse_plus_price/b.total_objective_mse_plus_price-1):+.6f}%',f'{100*(a.total_objective_mse_plus_price/n.total_objective_mse_plus_price-1):+.6f}%',f'{pr.p_holm:.6g}'])
    post=sl[sl.condition.eq('post_sentinel_shift')];a=post[post.policy.eq('audit_gate_mean')].set_index('seed');b=post[post.policy.eq('none')].set_index('seed')
    mse_harm=float((a.mse_mean-b.mse_mean).mean());audit_cost=float((a.price*a.upfront_total_cost/a.decision_cases).mean());query_cost=float((a.price*a.actual_deployment_cost/a.decision_cases).mean())
    post_relative=100*float((a.total_objective_mse_plus_price-b.total_objective_mse_plus_price).mean())/float(b.total_objective_mse_plus_price.mean())
    stable=max(float(p[p.condition.eq(c)&p.contrast.eq('candidate_vs_sensitivity')].iloc[0].relative_percent) for c in ['ar1','seasonal'])
    selected=p[p.contrast.eq('se_penalty_effect')&p.condition.eq('ar1')].iloc[0]
    null=f[f.response_type.eq('null')&f.price.eq(.02)&f.policy.eq('audit_gate_mean')]
    bad=a[a.purchases>0];audit=pd.read_csv(HERE/'results/audit_evidence.csv',keep_default_na=False)
    badlog=audit[audit.condition.eq('post_sentinel_shift')&audit.response_type.eq('heterogeneous')&audit.seed.isin(bad.index)]
    macro_ok=macro.relative_percent<=-100*cfg['v10']['practical_improvement_fraction'] and macro.p_holm<.05
    stable_ok=stable<=100*cfg['v10']['stable_slice_max_degradation_fraction']
    shift_ok=post_relative<=100*cfg['v10']['current_shift_noquery_tolerance_fraction']
    result=dict(project='DeviceGuard ENERGY v10',fixed_candidate='audit_gate_mean',audit_households=32,
        primary_filter=dict(response_type='heterogeneous',budget_per_case=.5,price=.02),independent_seeds=16,raw_rows=len(f),
        original4_macro_relative_percent=float(macro.relative_percent),macro_ci95=[float(macro.ci95_pointwise_low),float(macro.ci95_pointwise_high)],macro_p=float(macro.p_holm),
        stable_max_relative_percent=stable,postshift_noquery_relative_percent=post_relative,
        postshift_harm_decomposition=dict(mse=mse_harm,audit_cost=audit_cost,deployment_query_cost=query_cost),
        postshift_nonabstaining_seeds=bad.index.tolist(),postshift_abstaining_seeds=int(a.purchases.eq(0).sum()),
        after_audit_shift_noquery_relative_percent=float(p[p.condition.eq('after_current_audit_shift')&p.contrast.eq('candidate_vs_none')].iloc[0].relative_percent),
        prespecified_gates=dict(macro=bool(macro_ok),stable_slices=bool(stable_ok),current_shift_noquery=bool(shift_ok)),default_promotion=False,
        complete_pipeline_DP=False,risk_certificate=False,waiting_opportunity_cost_in_J=False,
        full_seed_reproduction=True,raw_csv_byte_reproduction_count=len(verify['csv_byte_reproduction']),
        operational_adapter_test_count=4,operational_adapter_is_deployed_service=False,final_tuning=False)
    (HERE/'KEY_FINDINGS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    body=f'''# DeviceGuard ENERGY v10 방법·결과·검증

## 1. 결론

현재 모집단의 별도 유료 감사를 통해 기존 sensitivity 갱신을 허용하거나 중단하는 절차를 구현했다. 새 q 모형이나 복잡한 구매 ranking은 추가하지 않았다. 최종16개 fresh seed에서 기존4조건 평균 총목적값은 sensitivity 기준선보다{macro.relative_percent:.8f}% 낮았다. 하지만 기본 정책 승격 기준은 통과하지 못했다.

감사 전에 변화가 발생한 조건의 no-query 대비 잔여 손해가{post_relative:.10f}%로 사전 허용한0.5%를 근소하게 초과한다. 반올림하여 통과 처리하지 않는다. 감사 뒤에 다시 변화하는 조건에서는 no-query보다{result['after_audit_shift_noquery_relative_percent']:.6f}% 나쁘다. 현재 정보를 구매하는 효과는 확인했지만 모든 변화에 안전한 기본 정책을 완성한 결과는 아니다. sensitivity, none, 기존 source-screen 기준선을 보존한다.

## 2. 구현과 정보 계약

최종 후보는`audit_gate_mean`이다. public source metadata로 선별한 뒤,32개 독립 current household에서 stale/missing 각각4개 calendar strata의 fast 측정치를 구매한다. 최대256개 query와256개 label, 최대768합성 비용단위이며 실제 label 중복은 한 번만 청구한다. 기존 pilot은32가구에서 여러 source/state를 fitting·audit에 나누어 약2915~2930단위를 지출한다.

최종 판정은 각 상태의 총 paired MSEgain/총기존score가 양수인지 확인한다. 분모가 양수인 경우 이는 관측 gain 총합의 부호와 같다. 허용된 상태에서도 원래 fitted sensitivity 갱신과 원래 score를 그대로 쓴다. source0만 구매하고 normal 상태는 갱신하지 않는다. 감사는 새로운 예측기 fitting에 사용하지 않는다.

source screen은 후속 정책보다 넓은 행동집합을 사용한다. fast source만 남기되 normal도 허용하므로 후속 정책의 정확한 net gain이 아니라 낙관적 source-model surrogate이다. mean gate는 score의 크기를 비용순이득에 맞춰 다시 보정하지 않는다. 가격은 선별값·기존 구매규칙·최종J에 반영되지만 screen 또는 positive-gain 판정 자체가 cost-net 개선을 보장하지 않는다.

원실험은 비교 정책의 counterfactual 결과를 만들기 위해 모든 감사 cohort를 생성한다. 미구매 분기는 그 관측을 사용하지 않고 비용0으로 계산한다. 따라서 실험 실행 자체에서 물리적 수집을 차단했다고 표현하지 않는다. 별도`operational_adapter.py`는 동일한 screen 통과 후에만 paid collection-and-settlement callback을 호출하도록 순서를 강제한다. callback0회·1회, 미성숙label거절, 잠긴 후보와 선택동일성의4개 기능시험을 통과했다. 실제 서비스에 연결하거나 배포한 것은 아니다.

Fast query는 cutoff+0.25에 도착하고 deadline은cutoff+1이다. target은cutoff+6, 새 audit label은target+2에 성숙한다. 모든 audit label의 성숙 이후 launch clock을 잡고, test batch의 cutoff·arrival·deadline·target에 이 offset을 더한다. 모든 선택 위치에서 audit label 성숙<선택cutoff<query arrival≤deadline<target을 검사했다. 대기 시각은 기록하지만 대기의 기회비용은J에 포함하지 않았다. 배치를 미룰 수 있는 업무 계약이다.

## 3. 개발과 최종 분리

개발 seed40103,40240,40377,40514에서 초기H8 mean-of-ratios+SE gate는 안정 조건의 유익한 구매를 과도하게 차단했다. 이후 한 번의 H32 pooled-ratio 개발 비교에서 mean gate는 안정 slice 최대1%손해 기준 안에 있었고 SE gate는 초과했다. 이에 mean gate를 최종 후보로 고정했다. H8/H32에서는 표본 수와 추정기가 함께 달라졌으므로 그 차이를 표본 수 하나의 효과로 귀속하지 않는다.

최종 seed는41103+137i, i=0,…,15이며 개발과 겹치지 않는다. 최종 source/protocol hash를 먼저 고정했고, 각 seed의 모델·감사 evidence hash는 test cohort 생성 전에 고정했다. 최종 결과를 본 뒤 후보·가격·임계값·표본 수를 바꾸지 않았다. 초기 개발 결과와 변경 근거는`DEVELOPMENT_REVIEW.md`,두 development 디렉터리,`development_initial_protocol.json`에 보존했다.

## 4. 주결과

주설정은 heterogeneous, budget0.5, price0.02이다. 각 값은16개 seed 평균이며 J는 공공자료 표준화 MSE+price×(실제감사비용+실제배포query비용)/36,864사례이다. 실제 금액이 아니다.

{table(['조건','sensitivity J','후보 J','sensitivity 대비','none 대비','Holm p: sensitivity'],mainrows)}

기존4조건 macro는 후보{macro.candidate_mean:.10f}, sensitivity{macro.reference_mean:.10f}, 차이{macro.difference:.10f}이다. 점별95%CI는[{macro.ci95_pointwise_low:.10f},{macro.ci95_pointwise_high:.10f}], p={macro.p_holm:.8g}이며16/16seed에서 개선했다. 이 macro는 사전에 정한 기존4조건의 동일 가중 평균이고 추가 after-audit stress를 포함하지 않는다.

사전 최소실질개선0.5%와 macro 검정은 통과했다. 안정 조건 평균손해 최대값{stable:.8f}%도1%한도 안에 있다. 그러나 AR1과 seasonal의 candidate-vs-sensitivity는 모두16/16seed에서 나쁘다. 한도 안에 든 점추정과 무해성 또는 동등성의 입증은 다르다. 특히 post-sentinel-shift의 none 대비{post_relative:.10f}%는0.5%한도를 넘으므로 최종 승격은 실패다.

## 5. 경계 미달의 원인

Post-sentinel-shift에서15/16seed는 구매0으로 복귀하며 MSE가 none과 정확히 같다. 나머지는 seed{bad.index.tolist()}이다. 이 seed는 missing 상태의 감사 gain ratio가약0.446142로 양수여서8,704개 fast query를 구매한다. 그 ratio의 clusterSE는약0.657708이고1.28SE를 뺀 값은약−0.395724이다. 최종 mean gate는 불확실성을 위험 인증으로 바꾸지 않으므로 이 부호 오류가 남았다.

16seed 평균 no-query 대비 잔여J는 다음처럼 분해된다.

{table(['성분','평균J 차이'],[['예측MSE 증가',f'{mse_harm:.12f}'],['잘못 허용한 배포query 비용',f'{query_cost:.12f}'],['유료감사 비용',f'{audit_cost:.12f}'],['합계',f'{mse_harm+query_cost+audit_cost:.12f}']])}

위 seed를 제거하거나 사후 threshold를 바꾸지 않는다. 더 강한 SE gate는 이 구매를 막았지만 같은 감사·비용에서 AR1 총목적값을 mean gate보다{selected.relative_percent:.6f}% 악화시켰고 Holm p={selected.p_holm:.8g}이다. 오류 하나를 막는 것과 좋은 구매를 유지하는 것 사이의 비용이 실제 ablation에 나타난다.

After-current-audit-shift에서는16/16seed가 두 상태의 갱신을 계속 허용한다. 이는 이 고정 정책이 감사 뒤의 새 라벨을 받아 변화를 재검출하지 않음을 보여준다. 모든 가능한 검출기가 그 변화를 정보론적으로 식별할 수 없다는 뜻은 아니다. 서로 다른 법칙의 모든 batch metadata 분포가 동일함을 증명하지 않았다.

가격0.02의 null-response candidate 행은{len(null)}개이며 감사구매는{int(null.audit_purchased.sum())}개, 배포구매 총합은{int(null.purchases.sum())}이다. 이 행수는 독립 표본 수가 아니라16seed×5조건×2예산의 점검 범위이다.

## 6. Factorial 해석과 통계

같은 H32 감사·동일비용·동일 fitted updater 아래 paid-no-gate→mean-gate는 상태 적격성 효과, mean-gate→SE-gate는 SE penalty 효과를 분리한다. Test 결과는 선택 뒤의 평가에만 사용한다. 비용이 다른 기존 source-screen과의 차이는 전체 시스템 비교이며 감사 효과만의 순수 인과대조가 아니다.

전체원자료는5조건×3response×2예산×2가격×6정책×16seed={len(f):,}행이다. 독립 반복단위는16개 RNG seed다. Deployment10개, mechanism10개 대조를 별도 Holm family로 처리하고 macro1개를 별도로 보고한다. 점별CI는 동시CI가 아니며 모든 탐색적 대조의 전역FWER를 주장하지 않는다. 가구·상태·정책 행을 독립 n으로 세지 않는다.

새 current-audit label에는 DP 기법을 적용하지 않았다. 기존 고정 training cohort의 nominal DP accounting과 전체 파이프라인의 보호 범위를 혼동하면 안 된다. 실제 운영 meter 자료로 end-to-end forecast가 검증된 결과도 아니다.

## 7. 검증과 실행 예외

모든16seed를 별도 실행으로 재현했고{len(verify['csv_byte_reproduction'])}개 top-level CSV가 바이트 단위로 같았다.20개 primary 차이·paired t를 독립 재계산하고, 실제 query+중복제거label 비용,hard cap,절대시각·deadline,11개 원자료/집계CSV의 일관성을 확인했다. 핵심10개 불변식과 별도 운영순서4개 기능시험을 통과했다. 이 재실행은 새 통계 표본을 추가하지 않는다.

초기 final 프로세스가12seed 뒤exit137로 중단되었다. 정확한 원인은 확정하지 않았고 자원 압박 가능성을 기록했다. 완성 checkpoint를 보존하고 나머지4seed만 메모리 제한 실행으로 계산한 뒤 사전 seed 순서로 원본 CSV 바이트를 합쳤다. 초기 재개 helper의 legacy run 이름충돌은 명시경로 import로 해결했으며 과학적 모델·설정·통계 소스는 바뀌지 않았다. 완료 checkpoint는 각 member의 SHA256을 확인한 zip에 보존했다. 과학적 기준 미달과 실행 예외를 구별한다.

## 8. 유지·중단 및 근거

H32 mean gate와 operational adapter는 재현 가능한 연구 옵션으로 남긴다. 현재 최종결과로 sensitivity/none 기본값을 대체하지 않는다. 추가임계값 탐색,더 큰 learner,후행shift에 대한 보장 주장은 중단한다. 다음 연구는 새 개발자료에서 감사 표본 효율,비용순이득 추정,감사 이후 지속 관측의 실제 비용을 다뤄야 한다.

핵심 근거는`results/per_seed.csv`, `primary_comparisons.csv`, `macro_comparison.csv`, `audit_evidence.csv`, `audit_queries.csv`, `receipts.csv`, `VERIFICATION.json`, `EXECUTION_FAILURES.json`이다. 재현 방법과 필수 frozen dependency는`REPRODUCE.md`, `DEPENDENCIES.json`에 있다.

선행연구의 순차 위험 모니터링과 검증 후 선택은 방법론 배경이다. 본 실험은 해당 논문의 e-process 또는 finite-sample risk-control 정리를 구현했다고 주장하지 않는다.

- Timans et al., On Continuous Monitoring of Risk Violations under Unknown Shift, UAI2025. https://proceedings.mlr.press/v286/timans25a.html
- Zecchin et al., Adaptive Learn-then-Test: Statistically Valid and Efficient Hyperparameter Selection, ICML2025. https://proceedings.mlr.press/v267/zecchin25a.html
'''
    (HERE/'METHODS_RESULTS.md').write_text(body)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
