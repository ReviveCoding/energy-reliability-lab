from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent


def markdown(frame, floatfmt='.8f'):
    def cell(value):
        if isinstance(value, float):
            return format(value, floatfmt)
        return str(value).replace('|', '\\|').replace('\n', ' ')
    header='| '+' | '.join(map(str, frame.columns))+' |'
    rule='| '+' | '.join(['---']*len(frame.columns))+' |'
    return '\n'.join([header,rule]+['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def main():
    f=pd.read_csv(HERE/'results/per_seed.csv',keep_default_na=False)
    p=pd.read_csv(HERE/'results/primary_comparisons.csv',keep_default_na=False)
    factorial=pd.read_csv(HERE/'results/factorial_per_seed.csv',keep_default_na=False)
    main=f[(f.response_type=='heterogeneous')&(f.budget_per_case==.5)&(f.price==.02)]
    core=main.groupby(['condition','policy'])[['mse_mean','total_objective_mse_plus_price','total_actual_cost','slow_purchases']].mean().reset_index()
    effects=factorial[(factorial.response_type=='heterogeneous')&(factorial.budget_per_case==.5)&(factorial.price==.02)&(factorial.metric=='total_objective_mse_plus_price')]
    effects=effects.groupby('condition')[['updater_old_rank','updater_new_rank','rank_fitted','rank_coherent','interaction','fast_only']].mean().reset_index()
    decomposed=[]
    for condition,part in main.groupby('condition'):
        for candidate,reference,label in [
            ('paid_old_coherent','paid_old_fitted','q update, old rank'),
            ('paid_new_coherent','paid_old_coherent','new rank, q update'),
            ('paid_new_coherent_fast','paid_new_coherent','fast only, q update')]:
            a=part[part.policy==candidate].sort_values('seed');b=part[part.policy==reference].sort_values('seed')
            delta={k:float(a[k].mean()-b[k].mean()) for k in ['mse_mean','price_component','actual_deployment_cost','fast_purchases','slow_purchases']}
            decomposed.append(dict(condition=condition,contrast=label,**delta))
    decomposed=pd.DataFrame(decomposed)
    verification=json.loads((HERE/'VERIFICATION.json').read_text())
    runtime=json.loads((HERE/'results/TIMING.json').read_text())['total_seconds']
    reruntime=json.loads((HERE/'reproduction/TIMING.json').read_text())['total_seconds']
    means=main.groupby(['condition','policy']).total_objective_mse_plus_price.mean()
    summary={}
    for condition in ['ar1','seasonal','regime_shift','post_sentinel_shift']:
        a=float(means.loc[condition,'paid_new_coherent_fast']);b=float(means.loc[condition,'sensitivity_optional']);none=float(means.loc[condition,'none'])
        summary[condition]=dict(fast_objective=a,sensitivity_objective=b,none_objective=none,
            fast_vs_sensitivity_percent=100*(a/b-1),fast_vs_none_percent=100*(a/none-1))
    conclusions=dict(status='completed',new_deployable_policy_adopted=False,expansion_gate_passed=False,
        expansion_decision='Stop complex learner expansion in this generator and price range; preserve sensitivity and no-query references.',
        main=summary,core_rows=len(f),fresh_seed_count=f.seed.nunique(),csv_reproduced=verification['csv_reproduced'],
        tests_passed=verification['tests_passed'],runtime_seconds=runtime,reproduction_seconds=reruntime)
    (HERE/'KEY_FINDINGS.json').write_text(json.dumps(conclusions,ensure_ascii=False,indent=2)+'\n')
    text=f'''# DeviceGuard v9: 구매 순위·갱신·정보원 분리 실험

작성일: 2026-11-26

## 1. 결론

동일 pilot 아래 순위와 갱신을 분리하는 실험 및 fast-only 제한을 실제 구현했다. 16개 새로운 seed, 6,144개 핵심 성능 행을 생성했고 별도 프로세스로 모든 수치 CSV를 재현했다.

Fast-only 정책은 기존 sensitivity보다 AR1에서 {summary['ar1']['fast_vs_sensitivity_percent']:.3f}%, 계절성에서 {summary['seasonal']['fast_vs_sensitivity_percent']:.3f}% 높은 비용 포함 목적값을 보였다. 두 안정 조건 모두 16개 seed에서 악화했다. 후행 shift에서는 sensitivity보다 {abs(summary['post_sentinel_shift']['fast_vs_sensitivity_percent']):.3f}% 낮았으나, 무구매보다 {summary['post_sentinel_shift']['fast_vs_none_percent']:.3f}% 높았다. 주대조 보정 결과와 비용 분해를 함께 보면 새 정책으로 기본값을 교체할 근거가 없다.

사전에 정한 확대 기준은 통과하지 못했다. 현재 생성기·단가에서 더 복잡한 조건부 learner를 추가하는 단계는 중단하며, 기존 sensitivity와 no-query를 운영 기준선으로 보존한다. 이는 모든 정보 획득 문제의 불가능성을 뜻하지 않는다.

## 2. 유지한 자산과 변경 범위

v1~v8의 생성기, public model, DP 명목 훈련 레시피, baseline, pilot 표집, q 수축 학습, 비용, 마감 시점, 선택 알고리즘을 읽기 전용으로 재사용했다. v8의 난수 namespace와 tag 구성도 유지하며 seed만 새로 정했다. 이 실험은 원래 구현의 의미를 바꾸는 업데이트가 아닌 독립적인 v9 연구 분기다.

기존 source metadata 기반 pilot screen도 v8에 보존돼 있다. v9의 matched-pilot 실험은 모든 paid 비교군에 실제 pilot을 부과한다. 따라서 regime 조건의 pilot 비용은 의도한 통제이며, screen의 기존 비용 절감 기능을 삭제하거나 부정하는 결과가 아니다.

| v9 방법 | 순위 | 갱신 | Pilot 비용 | 역할 |
|---|---|---|---|---|
| none | 구매 없음 | 없음 | 0 | 무료 운영 기준선 |
| sensitivity_optional | 기존 | 기존 | 0 | 강한 운영 기준선 |
| paid_old_fitted | 기존 | 기존 | 동일 실제 비용 | Factorial 기준 |
| paid_old_coherent | 기존 | q 수축 | 동일 실제 비용 | 동일 기존 mask에서 갱신 효과 |
| paid_new_fitted | Coherent | 기존 | 동일 실제 비용 | 새로운 선택의 효과 |
| paid_new_coherent | Coherent | q 수축 | 동일 실제 비용 | 기존 v8 coherent 동작 |
| paid_new_coherent_fast | Coherent, fast만 허용 | q 수축 | 동일 실제 비용 | Source 제한 효과 |
| structured_residual | v7 보정 점수 | v7 보정 갱신 | 동일 실제 비용 | 보존된 이전 기준선 |

같은 rank의 두 updater는 선택 mask와 비용이 완전히 같다. Fast-only 비교는 source 종류뿐 아니라 가능한 구매 수와 hard-cap 사용도 함께 바꾸므로 source 제한 정책 전체의 효과다.

## 3. 실험 계약

- Seed: 28103부터 137 간격의 16개 값. Debug seed 9993103은 최종 추론에 포함하지 않았다.
- 조건: AR1, seasonal, pilot 전 regime shift, pilot 이후 숨은 shift.
- 반응: homogeneous, heterogeneous, null의 3종.
- 예산: 사례당 0.2와 0.5. 단가: 0과 0.02. 단가가 0이어도 hard budget은 유지된다.
- 학습·pilot·평가 가구와 표집 레시피는 v8을 유지했다. 평가 의사결정 사례는 조건당 36,864개다.
- Pilot fit과 audit는 각각 16가구이며 query와 중복 제거한 label 비용을 모두 부과했다.
- 주목적값은 표준화 MSE + price × 총 실제 비용 / 의사결정 사례 수다. 실제 통화 단위의 사업 비용이 아니다.
- 정책 선택에는 타깃 Y, 미리 생성한 prospective query reading, 실제 평가 조건명, 참 채널을 전달하지 않았다.
- 모든 선택을 고정한 다음에만 사후 realized gain 진단을 계산했다.

Protocol과 실행 소스 및 선행 의존성 hash는 최종 16개 seed 실행 전에 고정했다. 최종 결과를 보고 모델·단가·예산·정책을 재조정하지 않았다.

## 4. 주조건의 결과

Heterogeneous 반응, 예산 0.5, 단가 0.02의 16-seed 평균이다.

{markdown(core,'.8f')}

Regime 조건에서는 모든 paid 방법이 배포 query를 0개 구매했다. 이때 예측은 무구매와 같으며 목적값 차이는 pilot 비용이다. 이를 예측 정확도의 악화라고 해석하지 않는다.

## 5. 순위와 갱신의 분해

차이는 새 방법 − 비교 방법이며 양수는 손실 증가다. 아래 효과는 같은 pilot 자료·비용·예산에 고정한 2×2 대조이다.

{markdown(effects,'.9f')}

AR1에서 기존 순위를 유지하고 q 갱신만 적용하면 목적값이 약 0.007581 증가했다. q 갱신을 유지하고 새 순위를 적용하면 추가로 약 0.006103 증가했다. 계절성에서도 두 변경의 평균 방향은 손해였다. 따라서 pilot을 저렴하게 만드는 것만으로 현재 강한 기준선 대비 손해를 해결할 수 없다.

Fast-only는 AR1과 계절성에서 query 비용을 줄였지만 MSE를 높여 목적값 평균이 더 커졌다. Slow 정보원을 없애는 것만으로 기존 coherent의 문제를 해소할 수 있다는 가설은 이 실험에서 지지되지 않았다.

{markdown(decomposed,'.8f')}

이 표의 각 열은 후보 − 기준선이다. 가격 포함 손실 변화는 mse_mean과 price_component의 합이다. 같은 rank의 q 갱신 비교에서는 구매 수와 비용 변화가 정확히 0이다. Rank 변경과 fast-only 비교에서는 정보원과 구매량이 함께 바뀌므로 MSE와 비용을 분리해 해석한다.

후행 shift에서는 q 갱신과 새 순위가 기존 fitted 정책의 손해를 각각 줄였다. 그러나 최종 목적값이 no-query보다 높아 그 제한된 복구 효과만으로 배포 이득을 주장할 수 없다.

상호작용이 있으므로 각 경로의 차이를 유일한 전역 기여도나 Shapley 분해로 해석하지 않는다. 같은 updater 아래 순위 변경 효과에는 선택 임계값, 정보원 및 구매량의 변화가 포함된다.

## 6. 주대조와 통계

독립 단위는 각 실험의 16개 RNG seed다. 각 seed 내 조건·정책·예산 행은 독립 반복으로 계산하지 않는다. 아래 두 family에 각각 Holm 보정을 적용했다.

- device_identification_8: 4조건 × (q를 고정한 순위 변경, coherent의 fast-only 변경).
- device_deployment_4: 4조건 × fast-only coherent 대 원래 sensitivity.

Paired two-sided t는 평균 차이, exact sign은 동률을 제외한 방향 확률을 평가한다. 두 검정은 서로 다른 가설이다. 표의 95% 구간은 pointwise이며 simultaneous CI가 아니다. 두 family 전체에 대한 전역 오류율은 주장하지 않는다.

{markdown(p[['condition','contrast','candidate_mean','reference_mean','difference','relative_percent','ci95_pointwise_low','ci95_pointwise_high','p_holm','sign_p_holm','wins','ties','losses']],'.8g')}

식별 family의 8개 대조는 보정 후 모두 미해결이다. 이는 순위나 fast-only 효과가 없다는 동등성 증명이 아니다. 운영 family에서는 AR1·seasonal·regime의 목적값 악화, 후행 shift에서 sensitivity 대비 개선이 검출됐다. 후행 shift의 no-query 비교도 별도로 확인해야 한다.

## 7. Pilot 회수 규모

`amortization.csv`는 현재 구매 행동과 분포가 그대로 지속된다는 가정 아래 pilot을 얼마나 많은 사례에 나누어 부과해야 하는지 계산한다. 후보의 배포 query 비용을 사례당 c_dep, 기준선 대비 MSE 이득을 g, pilot 비용을 C_p, 단가를 p라 하면 g − p × c_dep가 양수일 때만 유한한 회수 규모가 존재한다.

이 표는 큰 cohort에서 새로 재최적화한 성능 곡선이 아니다. 표본 크기가 달라지면 hard cap의 남은 용량과 구매 행동도 달라질 수 있으므로 실제 확장 검증을 대체하지 않는다.

주조건의 coherent 및 fast-only는 안정 조건에서 sensitivity 대비 pilot을 제외한 순이득도 16개 seed 모두 음수였다. 따라서 현재 동작을 고정한 진단에서는 pilot을 무한히 분산해도 sensitivity를 넘지 못한다. 무구매 대비는 안정 조건에서 대체로 회수가 가능하지만, 그것이 강한 기준선 대비 우위와 같지는 않다.

## 8. 사후 선택 진단의 범위

`selection_diagnostics.csv`는 선택한 query의 realized 순이득, 사후 음의 순이득 구매 수, 구매하지 않은 사례의 사후 양의 순이득 수를 보존한다. 여기에는 평가 타깃과 잠재적으로 생성된 reading을 사용한다. 이는 미래에 알 수 있는 기대 정보가치, 전역 최적 knapsack regret, 배포 가능한 oracle이 아니다.

모든 배포 mask와 pilot parameter를 먼저 고정하고 사후 진단이 이를 바꾸지 않았는지 hash로 확인했다. 실현 outcome noise 때문에 개별 query의 realized gain이 음수여도 그 query의 사전 기대 가치가 음수라는 뜻은 아니다.

## 9. 검증 결과

| 항목 | 확인 결과 |
|---|---|
| 핵심 성능 행 | 6,144 |
| Pilot query 기록 | 147,456 |
| 독립 최종 seed | 16 |
| 사전 주대조 | 12, 두 별도 family |
| 불변식 테스트 | 7개 통과 |
| 별도 프로세스 CSV 재현 | {verification['csv_reproduced']}개 모두 바이트 동일 |
| 기존 rank의 updater mask 일치 | 768쌍 |
| 새 rank의 updater mask 일치 | 768쌍 |
| 예산 초과·늦은 query | 0 |
| 주대조 독립 통계 재계산 | 12개 모두 일치 |
| 통계 최대 절대오차 | {max(verification['maximum_statistical_errors'].values()):.3g} |
| 본실험 실행시간 | {runtime:.2f}초 |
| 독립 재현 실행시간 | {reruntime:.2f}초 |

실행시간은 다른 연구 작업과 공유한 호스트에서 측정한 전체 suite 시간이며 개별 정책의 상대 속도를 뜻하지 않는다. 재현은 같은 seed의 계산을 반복한 것이므로 추가 통계 표본에 포함하지 않는다.

## 10. 선행연구와 기여 범위

Learning-To-Measure는 결측이 있는 과거자료, 적은 라벨, 불확실성 기반 feature acquisition을 다루는 ICML 2026 연구다. 따라서 관측별 가치 추정이나 결측 대응 자체를 새 원리로 제시하지 않는다.

- Kobayashi et al., Learning-To-Measure: In-Context Active Feature Acquisition, ICML 2026. https://proceedings.mlr.press/v306/kobayashi26a.html
- 프로젝트 내 비교 근거: v8/deviceguard/methods.py, v8/deviceguard/protocol.json, 본 디렉터리 protocol.json 및 results의 전체 원자료.

이번 기여는 같은 실제 pilot 비용과 구매 mask 아래 순위·갱신을 분리해 강한 기준선 대비 손해가 남는 위치를 확인하고, 정보원 제거와 pilot 분산만으로 해결되지 않는 조건을 명확히 한 실험적 결과다. 새 전역 최적 정보 구매 정책, 일반 shift 탐지 보장, target pilot DP 보장을 제시하지 않았다.

## 11. 후속 결정

현재 조건의 복잡한 learner 확장은 중단한다. 기존 sensitivity 및 no-query, v8의 사전 pilot screen과 비용 장부, 도착 시점 불변식은 보존한다. 다른 조건으로 확장하려면 관측 가능한 후행 변화 신호, 새로운 정보원의 실제 기대 가치, pilot 사용 기간을 별도 문제로 정의하고 새 자료에서 확인해야 한다.

원래 질문의 모든 주요 조건·예산·반응 결과는 `results/per_seed.csv`, 모든 사전 및 탐색 대조는 `results/paired.csv`에 들어 있다. 유리한 조건만 남기거나 평가 실패 행을 제거하지 않았다.
'''
    (HERE/'METHODS_RESULTS.md').write_text(text)
    (HERE/'REVIEW_LOG.md').write_text('''# DeviceGuard v9 검토 기록

1. 기존 v1~v8 파일은 읽기 전용으로 불러왔다. 새 구현과 모든 출력은 v9/deviceguard에만 생성했다.
2. Debug 9993103과 7개 불변식을 통과한 뒤 최종 seed 실행 전에 source/protocol을 잠갔다.
3. 최종 결과를 보고 소스·프로토콜·단가·예산·방법을 변경하지 않았다.
4. 별도 프로세스 재현 및 독립 paired 통계 확인을 완료했다.
5. 중간 상태 메시지의 초기 문장: “결과 CSV 13개가 독립 프로세스에서 바이트 동일”. 정정 문장: “결과 CSV 12개가 독립 프로세스에서 바이트 동일”. VERIFICATION.json의 파일 목록을 기준으로 집계 오류를 수정했다. 실험 수치와 결론은 바뀌지 않았다.
6. Fast-only가 stable 환경을 개선할 수 있다는 사전 가설은 지지되지 않았다. 이 실패를 보존하고 사전 확대 기준에 따라 learner 확장을 중단했다.
''')
    print('DeviceGuard report and findings completed')


if __name__=='__main__':main()
