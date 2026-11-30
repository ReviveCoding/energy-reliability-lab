"""Derived documentation only. Frozen experiment source/results remain untouched."""
from pathlib import Path
import json
import pandas as pd

H=Path(__file__).resolve().parent
read=lambda name:pd.read_csv(H/'results'/name,keep_default_na=False)
main,oracle,ablation=read('per_seed.csv'),read('oracle_per_seed.csv'),read('ablation_per_seed.csv')
primary,paired,abpairs=read('primary_comparisons.csv'),read('paired.csv'),read('ablation_paired.csv')
cost=read('pilot_costs.csv');screen=read('pilot_screen.csv')
verification=json.loads((H/'FINAL_VERIFICATION.json').read_text())
cfg=json.loads((H/'protocol.json').read_text())


def table(columns,rows):
    def cell(x):
        if isinstance(x,float):return f'{x:.6g}'
        return str(x)
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
        ['| '+' | '.join(cell(x) for x in row)+' |' for row in rows])


def stats_counts(group,col):
    return dict(improved=int(((group[col])&(group.mean_difference<0)).sum()),
                harmed=int(((group[col])&(group.mean_difference>0)).sum()),
                unresolved=int((~group[col]).sum()))


counts={name:{'paired_t_holm':stats_counts(g,'holm_reject_005'),
              'exact_sign_holm':stats_counts(g,'sign_holm_reject_005')} for name,g in primary.groupby('primary_family')}
grid=main[(main.budget_per_case==.5)&(main.price==.02)]
avg=grid.groupby(['condition','response_type','policy'],sort=True)[['mse_mean','total_objective_mse_plus_price',
    'purchases','total_actual_cost','pilot_purchased']].mean().reset_index()
screened=grid[grid.policy=='screened_coherent'].set_index(['seed','condition','response_type'])
always=grid[grid.policy=='coherent_contraction'].set_index(['seed','condition','response_type'])
screen_diff=screened.total_objective_mse_plus_price-always.total_objective_mse_plus_price
screen_savings=always.total_actual_cost-screened.total_actual_cost
oavg=oracle[(oracle.budget_per_case==.5)&(oracle.price==.02)].groupby(
    ['condition','response_type','policy'])[['mse_mean','total_objective_mse_plus_price','purchases','expected_net_gain']].mean().reset_index()
findings={
 'project':'DeviceGuard','version':'8.0','status':'implemented, frozen, independently reproduced; partial methodological improvement, no universal deployment win',
 'core_rows':6528,'deploy_rows':3840,'oracle_rows':1536,'ablation_rows':1152,'seeds':cfg['final_seeds'],
 'invariant_tests':34,'reproduced_csv_files':17,'primary_counts':counts,
 'primary_records':primary.to_dict('records'),
 'screen_primary_grid':{'seed_cell_settings':len(screened),'rejected_pilot':int((~screened.pilot_purchased).sum()),
    'objective_improved':int((screen_diff< -1e-12).sum()),'objective_tied':int((abs(screen_diff)<=1e-12).sum()),
    'objective_harmed':int((screen_diff>1e-12).sum()),'aggregate_simulation_cost_units_saved':float(screen_savings.sum()),
    'mean_objective_difference':float(screen_diff.mean()),'exploratory_not_primary':True},
 'pilot_cost':{'query_count':768,'query_cost':1536.,'mean_unique_labels':float(cost.unique_labels.mean()),
    'label_unit_cost':2.,'mean_total_cost':float(cost.total_upfront_cost.mean()),
    'min_total_cost':float(cost.total_upfront_cost.min()),'max_total_cost':float(cost.total_upfront_cost.max()),
    'preknown_worst_case_total_cost':3072.},
 'oracle_economic_result':'At price0.02 all optional oracle variants reject all purchases in regime_shift and post_sentinel_shift. Both match free no-query exactly; positive raw value at price0 does not establish positive net value.',
 'strong_baseline_result':'At primary budget/price, no-pilot sensitivity has lower total objective than coherent contraction in every AR1/seasonal non-null seed; new shrinkage reduces postpilot harm but remains worse than no-query.',
 'privacy':'Training recipe nominal epsilon5.22478195876979 delta1e-6 only. Target pilot and public-seeded diagnostics are not a complete DP release.',
 'artifact_read_rule':'Use keep_default_na=False so response_type null remains a string.',
 'source_corrections_or_failed_runs':0,
 'limitations':['Synthetic counterfactual sensing study, not real chronological meter deployment.',
    'Source-only screen cannot detect an unobserved post-pilot regime change.',
    'Coherent moments are ridge working-model estimates, not a finite-sample gain certificate.',
    'Primary8 compare no-query and v7 structured only; strongest no-pilot sensitivity comparison is exploratory and unfavorable in matched conditions.',
    'Oracle is privileged distribution knowledge with cost-free law access and greedy acquisition, not a globally optimal deployable policy.',
    'Separate Holm families and pointwise t95 intervals; exact sign test concerns sign probability, not equality of mean effects.']}
(H/'KEY_FINDINGS.json').write_text(json.dumps(findings,ensure_ascii=False,indent=2)+'\n')

primary_rows=[]
for r in primary.itertuples(index=False):
    primary_rows.append([r.condition,r.candidate,r.baseline,r.mean_difference,r.relative_difference_percent,
        f'[{r.ci95_low:.6f}, {r.ci95_high:.6f}]',f'{r.wins}/{r.ties}/{r.losses}',r.holm_p,r.sign_holm_p])
main_rows=[[r.condition,r.response_type,r.policy,r.mse_mean,r.total_objective_mse_plus_price,
            r.purchases,r.total_actual_cost] for r in avg.itertuples(index=False)]
ab_rows=[[r.condition,r.response_type,r.candidate,r.mean_difference,r.relative_difference_percent,
          f'{r.wins}/{r.ties}/{r.losses}'] for r in abpairs.itertuples(index=False)
         if r.response_type!='null' and r.condition!='regime_shift']
strong=paired[(paired.budget_per_case==.5)&(paired.price==.02)&(paired.metric=='total_objective_mse_plus_price')&
    (paired.candidate=='coherent_contraction')&(paired.baseline=='sensitivity_optional')]
strong_rows=[[r.condition,r.response_type,r.mean_difference,float(r.relative_difference_percent),
              f'{r.wins}/{r.ties}/{r.losses}'] for r in strong.itertuples(index=False)]
oracle_rows=[[r.condition,r.response_type,r.policy,r.total_objective_mse_plus_price,r.purchases,r.expected_net_gain]
             for r in oavg.itertuples(index=False)]

report=r'''# DeviceGuard v8: 개선 설계, 적용 결과와 독립 재확인

## 1. 판단

v8은 구매 가치와 실제 예측 갱신을 같은 식으로 연결했고, 파일럿을 구매하기 전 비용을 검토하는 단계를 추가했다. 두 개선은 구현과 재현 검증을 통과했다. 성능상으로는 일부 손해를 줄였지만 기존의 강한 무파일럿 정책을 대체할 근거는 얻지 못했다.

가장 중요한 결론은 후행 분포 변화에서 센서의 경제적 가치가 매우 작다는 것이다. 단가0.02에서는 실제 분포를 아는 두 선택적 oracle조차 regime_shift와 post_sentinel_shift에서 센서를 하나도 구매하지 않았다. 따라서 v7의 강제 구매 실험에서 보였던 원시 MSE 회복을 추가 구매의 순효용으로 해석하면 안 된다. 이 결론은 현재의 센서, 예측 시차, 가격 및 합성 분포에 한정된다.

새 coherent_contraction은 이질적 반응 조건에서 무료 무구매보다 AR1 목적값을5.614%, 계절성 목적값을15.426% 낮췄다. 그러나 파일럿 이후 변화에서는8.506% 높았다. 같은 후행 변화에서 v7 structured_residual보다3.507% 낮아 손해를 줄였으나 무구매 수준까지 회복하지 못했다. AR1과 계절성에서는 파일럿이 필요 없는 sensitivity_optional이 새 방법보다 모든16개 시드에서 더 좋았다.

주분석8개 비교는 개선3개, 악화2개, 미확정3개였다. 별도 oracle 주분석4개는 개선2개, 완전 동률2개였다. paired t와 정확 부호검정에 각각 Holm 보정을 적용했을 때 분류가 일치했다. 이것은 두 검정이 같은 가설을 검정한다는 뜻은 아니다.

근거는 results/primary_comparisons.csv, results/paired.csv, results/per_seed.csv, results/oracle_per_seed.csv다. 수치는 새16개 시드에서 얻었으며 v7 수치를 재사용하지 않았다.

## 2. 유지한 부분과 변경한 부분

| 요소 | 유지 또는 변경 | 이유 |
| --- | --- | --- |
| 기본 예측기, 공개 채널 학습, 가구 단위 DP 학습 | 유지 | 이미 확인된 정보 경계와 공정한 공통 예측기를 보존 |
| AR1, 계절성, 사전 변화, 파일럿 이후 변화의4종 DGP | 유지 | 개선이 통하는 조건과 실패 조건을 분리 |
| 균일 반응, 달력과 날씨의 상호작용, 실제 날씨 반응0인 null | 유지 | 신호 이득과 잘못된 구매를 함께 평가 |
| 무료 무구매, 무파일럿 민감도 정책, v7 구조적 잔차 정책 | 유지 | 새 방법의 절대 효과와 강한 기존 대안을 함께 확인 |
| 새 갱신 계수와 구매 점수 | 변경 | 같은 갱신 계수에 맞춘 두 모멘트로 효용을 계산 |
| 파일럿 이전 선택 | 추가 | 모델을 만들고 나서 불필요한 파일럿 비용을 무시하는 문제를 분리 |
| Oracle 구매 | 선택적 구매로 변경 | 강제 구매의 오차 회복과 유료 정보의 순가치를 구분 |
| 갱신 성분 진단 | 동일 구매 마스크의6개 갱신으로 확장 | 조건부 평균, 배율, 축소, 갱신 취소의 효과를 분리 |
| 통계 평가 |16개 새 시드와 작은 주가설군 |8개 시드의 제한을 줄이고 부호검정 민감도를 추가 |

v1부터 v7까지의 소스와 결과는 수정하지 않았다. v8은 이전 코드의 읽기 전용 의존성을 이용한다. 이번 v8 작업에는 실패한 실행이나 수정된 실험 소스 초안이 없었다. 따라서 별도의 실패 버전은 만들지 않았다. 기존 원본은 이전 버전 경로에 그대로 남아 있다.

## 3. 새로운 일관된 축소 갱신

기존 예측의 잔차를 r, 기존 센서 갱신량을 δ0, 갱신 배율을 q라 두면 제곱오차 개선량은 다음 항등식을 만족한다.

\[
r^2-(r-q\delta_0)^2=2q r\delta_0-q^2\delta_0^2.
\]

이에 따라 a(x)=E[rδ0|x], b(x)=E[δ0²|x]라 두면 기대 개선량은2q a(x)−q² b(x)다. 이 식은 제곱손실의 전개이며 새로운 일반 정리가 아니다. 구현상의 개선은 q를 학습하는 식과 구매 점수에 쓰는 q를 동일하게 유지한 점이다.

새 학습기는 기존의 나이와 달력에 따른 민감도 제곱 점수 B(x)를 유지한다. source/state의6개 집단별로 다음 제한된 모형을 사용한다.

\[
a(x)\approx a_gB(x),\qquad b(x)\approx b_gB(x).
\]

처음16가구의 파일럿에서 추정하는 계수는 다음과 같다. ρ=0.0001이고 m은 해당 집단의 관측 행 수다.

\[
\hat a_g=\frac{\sum_j B_j r_j\delta_{0j}}{\sum_j B_j^2+m\rho},\qquad
\hat b_g=\frac{\sum_j B_j\delta_{0j}^2}{\sum_j B_j^2+m\rho}.
\]

최종 배율은 q_g=clip(â_g/(b̂_g+0.1),0,1)이다. q는 갱신 방향을 뒤집거나 기존 갱신을 확대하지 않는다. 이 제약은 잘못된 갱신의 손해를 줄일 수 있으나 원래 갱신이 정확할 때에는 이득도 줄인다.

서로 겹치지 않는 나머지16가구에서 a와 b를 다시 추정한다. 이 독립 audit 추정량에 이미 고정한 q를 대입하여 구매 점수 G(x)=(2q â_audit−q² b̂_audit)B(x)를 계산한다. 실제 구매 후 예측에는 바로 그 qδ0를 더한다. audit 관측을 바꿔도 q가 변하지 않는지 시험했다.

이 구조는 모멘트의 추정 오차, B(x)에 대한 비례 모형의 오차, 파일럿과 배포 사이의 변화에 취약하다. 독립 audit이 있다는 사실만으로 점수가 신뢰하한이나 안전 인증이 되지는 않는다. 최종 결과에서도 후행 변화의 손해가 남았다.

## 4. 파일럿을 구매하기 전 비용 검토

파일럿은32가구에서 두 센서, 세 상태, 네 달력 구간별로 한 번씩 관측한다. 관측 수는768개, 질의 비용은1536단위다. 같은 가구/윈도/사례의 정답은 중복 청구하지 않으며 정답 한 개의 가격은2단위다. 실험에서 평균 고유 정답 수는691.859375개, 평균 파일럿 비용은2919.71875단위, 최소2888, 최대2954였다.

읽기와 정답을 보기 전에 알려진 최악 비용은3072다. 이는768개 정답이 모두 다르다고 계산한 값이다. source_screen은 기존 공개 보정 코호트의 메타데이터와 현재 학습된 민감도를 사용해 남은 예산에서 가능한 센서 구매의 모델상 이득을 계산한다. 그 값이 단가×(예상 구매 비용+3072)보다 큰 경우에만 파일럿을 구입한다. 공개 코호트의 센서 새 측정값, 정답, 잠재 날씨, 파일럿 관측, 테스트 코호트는 이 결정의 입력이 아니다.

이 값은 source 모형의 예측이다. 실제 타깃 이득의 상한이 아니며, 미래 변화 탐지기로 해석하면 안 된다. 최악 비용을 사용했다고 해서 이득 쪽도 보수적이라는 의미는 없다.

연구 실행은 공통 난수 비교를 위해 모든 정책의 반사실적 파일럿을 생성한다. 실제 screened_coherent 정책은 screen이 거절한 분기에서 그 파일럿 모형을 조회하지 않고 무구매로 끝난다. 회계도 그 분기에 파일럿0, 질의0을 부과한다. screen이 허용한 분기는 이후 질의를 하나도 사지 않더라도 실제 파일럿 비용 전액을 지불한다.

## 5. 선택적 oracle의 정보 계약

첫 oracle은 기본 예측기의 민감도 s를 그대로 사용한다. 실제 채널에 따른 평균으로 새 센서값을 중심화하고 실제 조건부 갱신 계수를 사용한다. 그 갱신의 기대 이득은 (2sβ−s²)Δv_true다. β는 실제 날씨 반응 계수다.

두 번째 oracle은 갱신 민감도도 실제 β로 바꾼다. 기대 이득은 β²Δv_true다. 두 방법 모두 알려진 분포와 관측된 메타데이터만으로 구매를 결정하며 실현된 미래 에너지값이나 미관측 잠재 날씨를 보지 않는다. 새 센서값도 구매가 선택된 위치에서만 예측 평가에 사용한다.

두 oracle은 정확한 타깃 분포를 무료로 아는 특권적 진단이다. 배포 가능한 정책이나 최적 정책의 일반적 상한으로 제시하지 않는다. 구매는 마감과 예산을 만족하는 선택적 탐욕 알고리즘이며, 전역 배낭문제 최적성은 증명하지 않았다. 각 후보는 기대 이득−단가×비용이 양수일 때만 구매 대상으로 남는다. 기대 순이득의 비음성은 이 모델상 계산에 대한 성질이며 각 실현된 시드의 손실이 반드시 개선된다는 뜻은 아니다.

## 6. 실험과 통계 사전 규칙

디버그 시드9918103을 사용해34개 불변식과 전체 소규모 실행을 통과한 뒤 소스, 프로토콜, 전이 의존성의 해시를 잠갔다. 이후16개 최종 시드18103,18159,18211,18267,18321,18373,18433,18489,18503,18559,18611,18667,18721,18773,18833,18889를 실행했다. 최종 수치를 보고 학습식이나 주가설을 바꾸지 않았다.

| 항목 | 설정 |
| --- | --- |
| 사전 공개 학습/채널/보정 가구 | 각128가구 |
| 비공개 학습 |384가구 |
| 타깃 파일럿 | fit16 + audit16가구 |
| 테스트 |128가구, 가구당4윈도×24사례, 세 반사실적 상태 |
| 정책 결정 사례 |36864개 |
| 예산 | 사례당0.2 또는0.5단위 |
| 단가 |0 또는0.02 |
| 예측 시차 | 현재 센서값에서6개 시점 뒤의 타깃; 실제 시간 단위 환산은 하지 않음 |
| 질의 마감 | 현재 cutoff+1 |
| 빠른 센서 | 비용1, 잡음 표준편차0.5, 도착+0.25 |
| 느린 센서 | 비용3, 잡음 표준편차0.15, 지역+0.75, 원격+2는 부적격 |

실험 목적값은 공개 결과 표준화 제곱단위의 MSE+단가×(배포 질의 비용+파일럿 질의 및 고유 정답 비용)/36864다. 가격은 현재 통화로 추정한 요금이 아니라 사전에 정한 실험 변환 계수다. 세 상태와 같은 가구 내부의 사례를 독립 표본으로 세지 않았다. 비교의 독립 단위는16개 시드다.

주분석은 이질적 반응, 예산0.5, 단가0.02에서 coherent_contraction 대 무구매와 v7 structured_residual의4종 DGP×2비교, 총8개다. oracle_true_centered 대 무구매의4개 비교는 별도 가설군이다. 두 가설군에 각각 paired t의 양측 p값을 Holm 보정했다. 정확 양측 부호검정은 차이가1e−12 이내인 동률을 제외하고 수행했으며, 같은 가설군 안에서 별도로 Holm 보정했다. t검정은 평균 차이, 부호검정은 차이 부호의 확률을 다루므로 동일한 검정이 아니다. 95% t 구간은 모두 점별 구간이다. 두 가족 전체를 묶은 전역 FWER 주장은 하지 않는다.

실용적 개선 기준은 평균 목적값0.5% 감소로 사전 지정했다. 유의성은 그 효과 크기를 보장하지 않는다. 예컨대 regime_shift의 파일럿 비용만으로 생긴0.279873% 악화도 시드별 방향이 같아서 통계적으로 매우 분명하다.

최종 행은 배포3840, oracle1536, 동일 마스크 갱신1152, 합6528개다. 파일럿 측정147456행과 통계 요약 행은 여기에 중복 합산하지 않는다. 이 자료는 합성 반사실적 센서 실험이며 실제 미터의 시간순 현장 검증이 아니다.

## 7. 주분석 전체

차이는 후보−비교군이다. 음수는 개선이다. 승/동/패는16개 시드의 방향이다. 상대값 단위는%다.

'''
report+=table(['조건','후보','비교군','목적값 차이','상대 차이','점별95% 구간','승/동/패','t Holm p','부호 Holm p'],primary_rows)
report+=r'''

같은 AR1 및 계절성 자료에서 무료 무구매를 이긴 사실은 센서 정보가 유용한 조건이 있다는 뜻이다. 그러나 새 방법 자체의 추가 비용과 축소가 정당한지 판단하려면 이미 강했던 무파일럿 정책과 비교해야 한다. 다음 비교는 사전 주가설군 밖의 탐색 결과로 분리한다.

'''
report+=table(['조건','반응','coherent−sensitivity 목적값','상대 차이%','승/동/패'],strong_rows)
report+=r'''

AR1과 계절성의 비null64개 시드/조건 조합에서 새 방법은 모두 무파일럿 민감도 정책보다 나빴다. 따라서 새 학습기를 기본 배포 정책으로 교체할 근거가 없다. 파일럿 이후 변화에서 새 방법이 민감도 정책보다 좋았던32개 조합도 무료 무구매와 비교하면 모두 나빴다.

## 8. 선택적 oracle의 경제적 결과

아래는 예산0.5, 단가0.02의16개 시드 평균이다. 기대 순이득은 해당 oracle의 분포식으로 계산한 값이고, 실제 목적값은 실현된 테스트 정답으로 평가한 값이다.

'''
report+=table(['조건','반응','oracle','실제 목적값','평균 구매수','모델상 기대 순이득'],oracle_rows)
report+=r'''

regime_shift와 post_sentinel_shift에서 단가0.02이면 두 oracle 모두 모든 시드와 두 예산에서 구매0을 선택한다. 이 실험에서는 새 측정의 양의 가격이 그 작은 정보를 상쇄한다. 단가0, 예산0.5, 이질적 반응의 post_sentinel_shift에서는 원래 민감도를 유지한 oracle이18432회 구매하며 모델상 기대 이득0.002643, 평균 MSE0.620114를 얻는다. 단가0.02에서는 구매0, 평균 MSE0.622574로 돌아온다. 원시 정보 가치와 유료 순가치의 구분이 실제 실행에서 확인된다.

AR1과 계절성에서 oracle 목적값은0.492046과0.348319다. 이미 강한 sensitivity_optional의0.491928과0.348180에 매우 가깝다. 이 두 실현 평균의 작은 순서 차이를 oracle의 이론적 모순으로 해석할 이유는 없다. oracle은 다른 갱신과 선택을 사용하는 제한된 분포 진단이며 표본 오차도 있다. 여기서는 더 복잡한 유료 보정 학습기가 확보할 수 있는 실용적 여지가 작다는 점이 중요하다.

## 9. 파일럿 선별의 효과

예산0.5, 단가0.02의192개 시드/조건에서 screen은96개의 파일럿을 거절했다. 네 DGP의 null64개와 regime_shift의 비null32개다. 이 분기에서는 항상 파일럿을 사는 정책도 실제 배포 질의를 사지 않았으므로, screen은 예측을 바꾸지 않고 파일럿 비용만 제거했다. 나머지96개에서는 항상 파일럿을 사는 정책과 동일했다.

그 결과192개 중96개에서 목적값이 개선되고96개는 같았으며 악화는0개였다. 실험 코호트들에 걸친 절약 비용의 단순 합은280372단위다. 이 수치를 실제 사업 비용으로 환산하거나 어떤 모집단 비중을 대표하는 값으로 해석하지 않는다. 모든192개 조건에 같은 비중을 둔 목적값 평균 차이는−0.000792248이다. 이 비교는 탐색 분석이며 주가설의 유의성으로 포장하지 않는다.

단가0에서는 모든192개 조건의 screen이 열린다. 가격이 없어도 예산에서 파일럿이 차지하는 자원은 남는다. screen이 단가0에서 모든 무의미한 파일럿을 배제한다는 주장은 성립하지 않는다.

파일럿 이후 변화에서는 screen이 모든 비null조건을 허용했다. 학습 시점의 source 메타데이터와 민감도만으로 미래의 AR2 전환을 알 수 없기 때문이다. screen의 개선은 현시점에 정보 가치가 작다는 것을 source 모형이 이미 시사하는 조건의 불필요한 비용을 없앤 데 있다.

## 10. 같은 구매에서 어떤 갱신이 문제였는가

예산0.5, 단가0.02에서 파일럿 비용을 먼저 차감하고 기존 fitted 점수로 구매 마스크를 한 번 만들었다. 모든 갱신은 그 SHA와 비용을 공유한다. 비교군 fitted는 원래의 센서 갱신이다. mean_only는 v7 평균 보정만, multiplier_only는 v7 배율만, corrected는 둘 다, zero는 센서를 사되 갱신을 취소하며, coherent는 새 q만 적용한다. 이 마스크는 구성 성분 진단용이며 각 방법의 배포 구매 정책을 대체하지 않는다.

null과 regime_shift는 이 진단 마스크 자체가 구매0이라 모든 갱신이 완전히 같았다. 실제 구매가 있었던 나머지6조건의 결과는 다음과 같다. 아래 차이는 원시 MSE이며 동일 비용이므로 목적값 차이도 같다.

'''
report+=table(['조건','반응','갱신','fitted 대비 MSE 차이','상대 차이%','승/동/패'],ab_rows)
report+=r'''

실제 구매가 있던96개 시드/조건을 합치면 mean_only는22승74패, multiplier_only는21승75패, corrected는20승76패였다. 새 coherent는33승8동55패다. 이 합계는 효과의 분포를 설명하는 집계이며 서로 다른 조건을 한 모집단으로 묶은 검정이 아니다.

새 축소가 후행 변화에서 일부 손해를 줄였다는 증거는 있다. 하지만 같은 축소가 원래 갱신이 유익한 AR1과 계절성에서는 대부분 손해였다. 따라서 단순히 배율 모형을 더 크게 만드는 접근은 우선순위가 낮다. 먼저 현재 정보 가격에서 구매 가치가 있는지, 그리고 공통 구매에서 보정 자체가 기존 갱신을 이기는지 확인해야 한다.

## 11. 전체 주요 설정의 평균

예산0.5와 단가0.02의 전체12조건, 다섯 배포 정책을 모두 제공한다. 구매수는16개 시드 평균이므로 소수일 수 있다.

'''
report+=table(['조건','반응','정책','원시 MSE','비용 포함 목적값','구매수','총비용'],main_rows)
report+=r'''

## 12. 구현 검증과 재현

34개 불변식은 기존20개와 새14개로 구성된다. 핵심 확인 사항은 미구매 센서값과 잠재값을 가려도 정책 입력과 출력이 변하지 않는지, audit 정답이 q 학습에 들어가지 않는지, q 갱신과 효용 식이 일치하는지, 구입하지 않은 파일럿의 비용이0인지, 비용 상한과 마감이 지켜지는지, 같은 마스크의 갱신 비교에서 원래 예측 배열이 수정되지 않는지다. 알려진 Gaussian 조건부 기대 이득의 식은 별도 Monte Carlo 검사에서도 확인했다.

실험 코드와12개 소스/전이 의존성의 해시는 잠금 이후 그대로다. 별도 Python 프로세스로 전체16개 시드를 다시 실행했으며17개 CSV가 모두 바이트 단위로 같았다. 첫 실행은79.662초, 재실행은77.829초다. 다른 작업이 공유 CPU에서 실행될 수 있었으므로 이 시간은 재현 기록이며 정책별 속도 우열 측정이 아니다.

모든 설정에서 비용 상한, 마감, 파일럿 분할, 모델 고정과 같은 마스크 검사가 통과했다. 핵심 검증 기록은 FINAL_VERIFICATION.json, PROTOCOL_LOCK.json, TEST_RESULTS.txt와 두 실행 폴더의 RUN_START.json에 있다.

CSV의 response_type에는 문자열 null이 있다. pandas의 기본 결측치 해석을 사용하면 이를 NaN으로 바꾸어 집계에서 빠뜨릴 수 있으므로 read_csv(...,keep_default_na=False)로 읽어야 한다. 실험 소스는 원래 Python 문자열로 집계했으므로 저장된 전체 결과와 aggregate에는 null조건이 보존되어 있다.

## 13. 개인정보와 주장 범위

기존 가구 단위 학습의 명목 epsilon은5.22478195876979, delta는1e−6이다. 이는 비밀 난수를 사용하는 지정 Poisson Gaussian 학습 조리법의 회계다. 타깃 파일럿의 읽기와 정답에는 별도의 개인정보보호 메커니즘을 적용하지 않았다. 공개 시드와 원시 합성 진단을 포함한 이 전체 산출물을 실제 가구 DP 릴리스로 해석할 수 없다.

이 연구의 기본 입력은 cutoff 시점에 제공된다고 가정한 과거 부하, 달력, proxy다. 이번 검증은 날씨 관측 채널의 시각과 마감만 명시적으로 모델링했다. 현장의 전체 예측 파이프라인, 데이터 유실 체계, 개인 가구 성능이나 배포 안전성을 검증한 결과는 아니다.

## 14. 후속 개선 우선순위

첫째, 후행 변화에서는 현재 가격에서 oracle도 구매하지 않는다는 결과를 기준으로 삼아야 한다. 같은 설정에서 갱신 모델의 복잡도를 늘려 추가 센서 효용을 찾는 시도보다, 더 짧은 예측 시차, 실제로 더 저렴한 센서, 더 큰 관련 정보를 갖는 측정 항목을 별도 연구 계약으로 비교하는 편이 타당하다. 가격을 관측 결과에 맞춰 낮추어 기존 결과를 성공으로 바꾸면 안 된다.

둘째, source screen을 다음 단계의 보수적인 초기 기준으로 유지할 수 있다. 다만 일반 안전성을 얻었다고 주장하지 않는다. 추가 파일럿을8가구와24가구로 나누는 순차 계약을 연구한다면 중간에 멈춘 경우의 이미 지불한 비용을 모두 포함하고, 적응적 검정이나 여러 관찰 시점의 보정을 별도로 설계해야 한다. 이번에는 그러한 순차 규칙을 구현하거나 인증하지 않았다.

셋째, 새로운 보정의 다음 주가설에는 무료 무구매와 무파일럿 sensitivity_optional을 동시에 포함해야 한다. 이번의 새 방법 대 v7 보정 비교가 좋아도 더 강한 기존 정책을 이긴 것은 아니다. AR1/계절성에서 이미 강한 민감도 정책을 보존하는 것이 맞다. 관측할 수 없는 실제 DGP 이름으로 정책을 선택하는 배포 규칙을 만들지는 않는다.

넷째, q의 집단별 비례 모형을 확장하려면 같은 구매 마스크에서 실제 갱신 자체가 개선되는지 먼저 확인해야 한다. 더 많은 모형과 선택 규칙을 최종 자료에 맞춰 추가하면 검증의 의미가 약해진다. 새 하이퍼파라미터를 채택하려면 새 프로토콜과 별도 최종 시드가 필요하다.

## 15. 선행연구와의 관계

- [Norcliffe 외, Stochastic Encodings for Active Feature Acquisition, ICML2025](https://proceedings.mlr.press/v267/norcliffe25a.html)는 관측된 정보에 따라 측정할 특징을 선택하는 문제를 다룬다. 이번 실험은 한 사례에서 두 센서 중 최대 하나를 고르는 제한된 원형이다. 해당 알고리즘을 구현해 직접 비교한 결과는 아니다.
- [Elmachtoub와 Grigas, Smart Predict, then Optimize](https://pubsonline.informs.org/doi/10.1287/mnsc.2020.3922)는 예측이 쓰이는 최종 결정 목적에 학습을 맞추는 선행 틀을 제공한다. 이번의 동일 q와 제곱손실 모멘트 연결은 해당 원칙과 관련되지만 SPO+를 구현하거나 그 일관성 정리를 가져온 것은 아니다.
- [Cawley와 Talbot, 모델 선택의 과적합과 평가 편향, JMLR2010](https://www.jmlr.org/beta/papers/v11/cawley10a.html)은 유한한 평가 기준에 적응하며 모델을 고를 때 생기는 편향을 설명한다. fit/audit 분리, 디버그와 최종 시드 분리, 잠금 이후 무튜닝은 그 위험을 줄이기 위한 설계다.
- [Mironov, Talwar, Zhang, Sampled Gaussian Mechanism의 Rényi DP,2019](https://arxiv.org/abs/1908.10530)는 기존 학습 회계의 근거다. 이것으로 새 파일럿 전체의 개인정보보호가 보장되지는 않는다.
- [SciPy binomtest 공식 문서](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)는 양측 정확 이항 p값 계산의 구현 근거다. 이번 부호검정에서 승리 확률0.5를 검정할 때 사용했다.

이번에 주장할 수 있는 기여는 비용을 포함한 구매 전 단계, 같은 갱신과 효용 식의 정합성, 선택적 oracle에 의한 경제적 진단, 동일 구매의 구성 성분 비교를 하나의 재현 가능한 실험으로 연결한 것이다. 새로운 보편 정리나 최고 성능을 확보했다는 주장은 하지 않는다.
'''
assert '\u2014' not in report and '*' not in report
(H/'METHODS_RESULTS.md').write_text(report,encoding='utf-8')

review='''# DeviceGuard v8 검토 기록

## 적용 전 근거

v7에서 강제 구매 oracle의 원시 MSE 회복과 실제 구매의 순효용이 혼동될 여지가 있었고, 같은 구매 마스크에서 학습한 보정이 원래 갱신보다 나쁜 경우가 많았다. 이 두 문제에 초점을 맞춰 선택적 oracle, 제한된 q 갱신, 파일럿 이전 source screen과 성분별 비교를 추가했다.

## 실행과 보존

- v1부터 v7까지 수정하지 않았다. 기존 원본은 각 버전 경로에 남아 있다.
- 이번 v8에서는 실패한 실행, 소스 수정 재실행, 결과를 본 뒤의 프로토콜 변경이 없었다. 별도 실패 버전은 없다.
- 디버그9918103과34개 불변식 통과 후 PROTOCOL_LOCK.json을 만들었다.
- 프로토콜과12개 소스/의존성 해시를 잠갔다.16개 새 최종 시드의 성능을 보기 전에 잠금이 완료됐다.
- 최종 실행과 별도 프로세스 재실행의17개 CSV가 바이트 단위로 일치했다.

## 주장 검토

- 새 coherent 정책의 주분석8개는 개선3, 악화2, 미확정3이다. oracle4개는 개선2, 완전 동률2다. t와 부호검정의 가족별 Holm 분류가 일치했다.
- 부호검정은 평균 효과가 아니라 승리 확률에 대한 민감도 분석으로 설명했다.
- 강한 무파일럿 정책이 AR1/계절성의 모든 비null시드에서 새 방법을 이기는 탐색 결과를 숨기지 않았다.
- source screen의 개선은 무의미한 파일럿 비용을 제거한 것으로 해석했으며, 미래 변화 탐지나 이득 상한으로 주장하지 않았다.
- 후행 변화에서 oracle도 단가0.02이면 구매하지 않는 결과를 명시했다. 가격0의 원시 이득을 유료 성과와 섞지 않았다.
- 동일 마스크 비교의0갱신도 구입 비용을 지불한다. 배포 무구매와 구분했다.
- 목표 파일럿 전체 DP, 통계적 안전 인증, 전역 최적 구매, 실제 현장 성능을 주장하지 않았다.
- null 문자열의 CSV 읽기 규칙을 명시했다. 기본 pandas 읽기가 이를 결측치로 처리할 수 있지만 원래 CSV와 실험 집계는 보존되어 있다.

## 자료 경로

수치 근거는 results/primary_comparisons.csv, per_seed.csv, oracle_per_seed.csv, ablation_per_seed.csv와 paired.csv다. 전체 파일 목록과 행 수는 result_inventory.json, 구현 재현 증거는 FINAL_VERIFICATION.json에 있다.
'''
assert '\u2014' not in review and '*' not in review
(H/'REVIEW_LOG.md').write_text(review,encoding='utf-8')
readme='''# DeviceGuard v8

개선 설계, 구현,16개 새 시드 실험과 별도 프로세스 재현을 완료했다. 전체 해석은 METHODS_RESULTS.md, 기계 판독 요약은 KEY_FINDINGS.json에 있다.

## 실행

이 폴더를 포함하는 energy_method_lab 전체 의존성 경로가 필요하다. 기존 v2부터 v7까지의 코드는 읽기 전용으로 가져온다. CPU, 단일 BLAS 스레드를 사용한다.

```bash
cd /workspace/scratch/175692e40ad2/review_v2/energy_method_lab/v8/deviceguard
PYTHONDONTWRITEBYTECODE=1 python -B test_methods.py -v
PYTHONDONTWRITEBYTECODE=1 python -B run.py --output /workspace/scratch/175692e40ad2/review_v2/energy_method_lab/v8/deviceguard/new_reproduction
```

출력은 존재하지 않는 이 폴더 아래의 절대 경로여야 한다. 잠긴 소스가 달라지면 실행을 거부한다. 기존 results와 reproduction은 덮어쓰지 않는다. 패키지 버전은 results/RUN_START.json에 기록되어 있다.

## 결과

- 배포3840행, 특권적 oracle1536행, 동일 구매 갱신1152행으로 성능 핵심6528행이다.
- 주분석은12행이며8개 배포 가설과4개 oracle 가설에 각각 보정했다.
- 34개 불변식과17개 CSV의 독립 프로세스 바이트 일치가 확인됐다.
- 판독 시 pandas.read_csv(path,keep_default_na=False)를 사용하여 response_type의 문자열 null을 보존한다.
- 기존 v1부터 v7은 그대로이며 이번 v8에 실패하거나 수정된 실행 초안은 없었다.

## 확인할 파일

protocol.json, PROTOCOL_LOCK.json, TEST_RESULTS.txt, FINAL_VERIFICATION.json, result_inventory.json, references.json, REVIEW_LOG.md를 함께 제공한다. 연구 목적의 모형 변경은 새 버전과 새 최종 시드에서 수행해야 한다.
'''
(H/'README.md').write_text(readme,encoding='utf-8')
print(json.dumps({'documents_written':['METHODS_RESULTS.md','REVIEW_LOG.md','README.md','KEY_FINDINGS.json'],
    'report_bytes':(H/'METHODS_RESULTS.md').stat().st_size,'primary_counts':counts},ensure_ascii=False))
