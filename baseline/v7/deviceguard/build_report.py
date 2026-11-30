"""Post-run documentation only. Never imported by the locked experiment."""
from __future__ import annotations
import csv,hashlib,json,statistics as st
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]


def load(name):
    with (HERE/'results'/name).open() as f:return list(csv.DictReader(f))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])


def mean(rows,key):return st.mean(float(r[key]) for r in rows)


def main():
    raw=load('per_seed.csv');fac=load('factorial_per_seed.csv');pairs=load('paired.csv')
    costs=load('pilot_costs.csv');fp=load('factorial_paired.csv')
    summary=json.loads((HERE/'results/summary.json').read_text())
    rsummary=json.loads((HERE/'reproduction/summary.json').read_text())
    checks=[]
    for name,expected in summary['csv_sha256'].items():
        a=sha(HERE/'results'/name);b=sha(HERE/'reproduction'/name)
        checks.append({'file':name,'first_sha256':a,'second_sha256':b,'match':a==b==expected==rsummary['csv_sha256'][name]})
    assert all(r['match'] for r in checks) and len(checks)==12
    reproduction={'status':'passed','separate_process':True,'csv_count':12,'all_csv_byte_identical':True,
        'checks':checks,'first_seconds':json.loads((HERE/'results/TIMING.json').read_text())['seconds'],
        'second_seconds':json.loads((HERE/'reproduction/TIMING.json').read_text())['seconds']}
    (HERE/'REPRODUCTION.json').write_text(json.dumps(reproduction,indent=2)+'\n')
    primary=[r for r in pairs if r['holm_family_member']=='True']
    gains=sum(r['holm_reject_005']=='True' and float(r['mean_difference'])<0 for r in primary)
    harms=sum(r['holm_reject_005']=='True' and float(r['mean_difference'])>0 for r in primary)
    rows=[r for r in raw if float(r['budget_per_case'])==.5 and float(r['price'])==.02]
    def group(condition,response,policy):return [r for r in rows if r['condition']==condition and r['response_type']==response and r['policy']==policy]
    primary_table=[];both=0
    for condition in ['ar1','seasonal','regime_shift','post_sentinel_shift']:
        for response in ['homogeneous','heterogeneous','null']:
            j={pol:mean(group(condition,response,pol),'total_objective_mse_plus_price') for pol in ['none','sensitivity_optional','structured_residual']}
            both+=j['structured_residual']<min(j['none'],j['sensitivity_optional'])
            p={r['contrast']:r for r in primary if r['condition']==condition and r['response_type']==response}
            ps=p['structured_residual_minus_sensitivity_optional'];pn=p['structured_residual_minus_none']
            primary_table.append([condition,response,*(f'{v:.6f}' for v in j.values()),
                f"{float(pn['relative_difference_percent']):+.3f}%",f"{float(pn['holm_p']):.6g}",
                f"{float(ps['relative_difference_percent']):+.3f}%",f"{float(ps['holm_p']):.6g}"])
    decomposition=[]
    for condition in ['ar1','seasonal','regime_shift','post_sentinel_shift']:
        j={p:mean(group(condition,'heterogeneous',p),'total_objective_mse_plus_price') for p in ['structured_residual','same_rank_residual','paid_pilot_sensitivity','sensitivity_optional']}
        values=[j['structured_residual']-j['same_rank_residual'],j['same_rank_residual']-j['paid_pilot_sensitivity'],
                j['paid_pilot_sensitivity']-j['sensitivity_optional'],j['structured_residual']-j['sensitivity_optional']]
        assert abs(sum(values[:3])-values[3])<1e-12
        decomposition.append([condition,*[f'{v:+.6f}' for v in values]])
    factor_table=[]
    for condition in ['ar1','seasonal','regime_shift','post_sentinel_shift']:
        for effect in ['updater_at_fitted_rank','ranking_at_fitted_update','ranking_at_true_update']:
            r=next(r for r in fp if r['condition']==condition and r['response_type']=='heterogeneous' and float(r['budget_per_case'])==.5 and r['contrast']==effect)
            factor_table.append([condition,effect,f"{float(r['mean_difference']):+.7f}",
                f"[{float(r['ci95_low']):+.7f}, {float(r['ci95_high']):+.7f}]",f"{float(r['relative_difference_percent']):+.4f}%"])
    for key in ['source','state']:
        assert key in load('calibration.csv')[0]
    # Verify structural claims again on actual raw output, without new simulation.
    factor_groups={}
    for r in fac:
        key=tuple(r[k] for k in ['seed','condition','response_type','budget_per_case','ranking'])
        factor_groups.setdefault(key,[]).append(r)
    assert all(len(v)==2 and len({r['choice_sha256'] for r in v})==1 for v in factor_groups.values())
    assert all(float(r['actual_deployment_cost'])==float(r['common_cap']) for r in fac)
    assert all(float(r['total_actual_cost'])<=float(r['common_cap']) for r in raw)
    for cnd in ['ar1','seasonal','regime_shift','post_sentinel_shift']:
        for r in group(cnd,'null','structured_residual'):assert int(r['purchases'])==0
    report=f'''# DeviceGuard v7 방법과 초기 결과

## 1. 결론과 변경 범위

새 target 보정 후보는 기존 sensitivity보다 우수한 배포 정책으로 검증되지 않았다. 사전에 고정한 총목적 24개 검정에서 Holm 유의 개선 {gains}개, 악화 {harms}개, 미해결 {24-gains-harms}개였다. 개선 3개는 모두 no-query 대비이며, sensitivity 대비 유의 개선은 0개이다. 주설정의 12개 조건 중 후보가 두 강한 기준선의 평균 총목적을 동시에 이긴 조건도 {both}개다. 미해결은 동등성 또는 안전성 입증이 아니다.

한편 v6에서 결합되어 있던 oracle 효과를 분리했다. Post-sentinel-shift·시간 이질성에서 query 집합을 정확히 고정하고 updater만 참 중심화 innovation으로 바꾸면 MSE가 약 11.07% 감소했다. 같은 fitted updater에서 ranking만 바꾼 차이는 매우 작고 pointwise 95% CI가 0을 포함한다. 이 조건의 큰 손실은 updater의 관측 채널 불일치에 주로 연결된다. 참 채널은 oracle 정보이며 새 배포 후보가 이를 학습했다는 뜻은 아니다.

v1–v6는 읽기 전용으로 유지했다. 새 seed와 namespace, 프로토콜, 실행 코드, 결과는 v7/deviceguard 안에만 만들었다. 기존 실험을 새 독립 반복으로 다시 세지 않았다. 사전 debug와 의미 있는 불변성 검증 후 코드·프로토콜·의존성 hash를 잠그고 최종 seed를 실행했다. 결과를 보고 파라미터나 성공 기준을 바꾸지 않았다.

## 2. 데이터, 시간과 표본 계약

기존 합성 전력 예측 generator를 유지한다. 네 조건은 AR1 matched, seasonal matched, regime-shift(source AR1, train/pilot/test AR2), post-sentinel-shift(source/train/pilot AR1, test AR2)다. 각 조건에는 동질적 날씨 반응, 시간에 따른 반응 이질성, target-weather-null 세 가지 response를 둔다. 시간 이질성은 모든 가구에 같은 달력×날씨 항을 더한다. 가구마다 다른 날씨 계수를 생성하는 실험이 아니다.

공개 fit·channel·calibration 각 128가구로 원래 표준화와 초기 모델을 만든다. 고정 private train 384가구에서 전체 선형 predictor를 적응한다. Target pilot 32가구와 최종 test 128가구는 별도 가구다. Pilot 첫 16가구는 channel/residual fit, 마지막 16가구는 value calibration이다. 코드의 `audit`은 이 마지막 보정 집합 이름이며 최종 성능 평가나 certificate용 독립 audit이라는 뜻이 아니다. 모든 32가구에서 추정한 계수가 고정된 뒤 test를 생성한다.

가구당 4 windows×24 cases이고 정상·stale·missing 3개 상태는 반사실적 상태이다. Test decision case 수는 36,864이며 이 행들이 독립 표본은 아니다. 추론의 독립 반복은 새 seed 8개이다. 정상 관측 age는 0, stale 훈련 age는 1/2/3, pilot/test stale age는 6/9/12다. Forecast lead는 6, deadline은 cutoff+1이다. Fast sensor는 비용1·noise SD0.5·arrival0.25, slow sensor는 비용3·noise SD0.15·local arrival0.75와 remote arrival2.0이다. Deadline 이후 slow reading은 선택할 수 없다.

날씨 query는 cutoff 시점의 현재 날씨를 관측한다. 미래 target 날씨나 에너지 label을 구매 시점 입력으로 주지 않는다. 과거 load와 달력 등 기본 covariate는 주어진 정보 계약으로 가정한다. 실제 계량기 시스템의 완전한 예측·지연 label 운용을 검증한 것은 아니다. Pilot이 끝난 뒤 새 cohort가 시작하는 설계이며 각 cohort의 합성 시간 index가 다시 시작한다.

## 3. Structured residual 후보

고정 predictor의 정규화 예측을 f, 관측을 Z, 기존 conditional mean을 μ_F, conditional gain을 k_F, weather-mean 민감도를 s라고 두자. 기존 update는 δ_F=s k_F(Z−μ_F), 기존 sensitivity 점수는 b=s²Δv_F다.

### 3.1 Target pilot과 비용

각 pilot 가구에서 source 2종×상태 3종×달력 사분면 4개의 각 층마다 deadline을 만족하는 case 하나를 균등 무작위로 선택한다. 선택은 관측값과 label을 읽기 전에 완료한다. 선택 확률은 pilot_queries.csv에 남긴다. 같은 가구/window/case의 target label은 source 또는 반사실적 상태가 달라도 한 번만 지불한다. Query 자체는 case/source별로 지불한다. 이 프로토콜은 query의 다른 case 간 재사용을 가정하지 않는다.

32가구 pilot에서 query는 정확히 768회, query 비용은 1,536이다. 평균 고유 target label 수는 {mean(costs,'unique_labels'):.6f}, label 단가는 2, 평균 label 비용은 {mean(costs,'label_cost'):.6f}, 총 pilot 비용은 {mean(costs,'total_upfront_cost'):.6f}이다. 작은 cap 7,372의 약 {100*mean(costs,'total_upfront_cost')/7372:.2f}%, 큰 cap 18,432의 약 {100*mean(costs,'total_upfront_cost')/18432:.2f}%다. 가구 모집·공통 모델 훈련·운영 인프라 비용은 포함하지 않은 합성 비용이다.

6개의 source×state value 보정 계수는 각 16개 독립 가구의 관측을 사용한다. 각 그룹에 query 64회가 있어도 독립 가구가 64개인 것은 아니다. Label과 시간·상태 내 상관이 존재한다. 이 fitting에 관측 단위의 독립성을 근거로 한 certificate를 붙이지 않는다.

### 3.2 Conditional mean과 update 배율

첫 16가구에서 Z−μ_F를 6차원 observable feature에 ridge 회귀한다. Feature는 상태별 intercept 3개, 정상 old-centered 값, stale old-centered 값, stale old-centered×centered-age다. Age는 (age−9)/3으로 고정한다. Penalty는 0.01이고 prior는 0이다. 보정된 query mean은 μ_C=μ_F+xᵀγ이다.

이어 residual r=Y−f를 h=s k_F(Z−μ_C)에 4개 metadata feature를 곱한 값에 회귀한다. 세 상태 indicator와 stale×centered-age의 4개 feature를 사용한다. Ridge penalty는 0.01, prior θ=(1,1,1,0)이다. Case별 multiplier m=clip(ψᵀθ,−2,2)를 쓰며 새 update는 δ_C=m s k_F(Z−μ_C)다. 이 cap은 수치적으로 큰 증폭을 제한하는 고정 설계이며 안전성 보장은 아니다.

이 구조는 기존 s와 k_F의 달력·age 변화를 남긴다. 부호가 잘못된 update를 음의 multiplier로 뒤집을 수도 있지만, 저차원 보정으로 모든 age 의존적 covariance 오류를 복원한다는 가정은 하지 않는다.

### 3.3 Signed value 보정

마지막 16가구에서는 이미 고정된 γ,θ로 δ_C를 계산하고 실제 paired loss gain g=2rδ_C−δ_C²를 얻는다. Source×state마다 g를 b=s²Δv_F에 zero-intercept ridge 회귀한다. 계수는 Σbg/(Σb²+n×0.0001)이며 [−4,4]로 clip한다. Test ranking score는 a_source,state×b이다. 양의 계수에서는 source/state 내부의 원래 age·calendar 순서를 유지하고, 음수면 optional purchase gate에서 해당 부분을 중단한다. 값을 24개 거친 cell 평균으로 완전히 대체한 v6 구조와 다르다.

Conditional mean 6개, update multiplier 4개, value scale 6개로 총 16개 계수를 학습한다. 이 설계의 차별점은 기존 좋은 구조를 보존하는 유료 잔차 보정과 원인분해다. Ridge, residual learning, signed value 자체가 새로운 일반 알고리즘이라는 주장은 하지 않는다.

Gain scale은 유한표본 LCB가 아니다. Gain의 부호 추정, test value 비례 관계, pilot과 test의 조건부 법칙 이전이 모두 틀릴 수 있다. 특히 post-sentinel-shift에서는 과거 pilot이 미래 AR2 변경을 보여주지 않는다. 정책 함수는 condition 이름, true process parameter, latent weather/history, test label이나 구매하지 않은 query reading을 입력으로 사용하지 않는다.

## 4. 비교 정책과 목적

배포 후보는 none, sensitivity_optional, structured_residual 세 가지다. No-query는 비용0이며 sensitivity는 pilot 비용 없이 전체 common cap을 사용한다. Structured 후보는 모든 pilot query/label 비용을 먼저 cap에서 차감한다.

paid_pilot_sensitivity는 같은 pilot 비용을 내고 원래 sensitivity 점수와 updater를 사용하는 비용 진단이다. same_rank_residual은 이 진단과 정확히 같은 선택 mask에서 보정 updater를 사용하는 진단이다. 두 진단의 불필요한 정보 비용을 최적 운영비라고 주장하지 않는다. 이 공통 pilot 계약을 두어 update 효과를 동일 구매집합에서 분리한다.

모든 optional 정책은 score−price×query_cost가 양수인 eligible 후보만 점수/비용 순으로 처리하며 case당 query 하나만 구매한다. 동률 순서는 사전에 생성한 독립 priority다. 이 greedy 선택은 전역 knapsack 최적성이나 regret 최적성을 보장하지 않는다.

총목적 J는 공개 outcome 표준편차로 정규화한 test MSE에 price×(pilot query+고유 target label+deployment query 비용)/36,864를 더한다. 예산은 0.2와 0.5/case, 가격은 0과 0.02다. 모든 policy-required 비용을 같은 total cap에 넣었다. Cost-free pilot, 반복 배포를 통한 임의 상각 또는 무료 target label은 가정하지 않았다.

## 5. 사전등록 주분석 결과

주분석은 cap0.5·price0.02이며 후보 대 none, 후보 대 sensitivity의 총목적을 12개 condition/response에서 비교한 24개 검정이다. 모든 p값은 paired seed Student-t 양측 검정이고 24개 전체에 Holm을 적용한다. 95% CI는 pointwise이며 Holm-adjusted CI가 아니다. 같은 null 설정에서 두 기준선이 동일한 행동을 할 수 있으므로 서로 다른 대조가 독립 발견은 아니다.

{table(['조건','response','J none','J sensitivity','J 후보','후보-none %','Holm p','후보-sensitivity %','Holm p'],primary_table)}

Holm 개선3/악화15/미해결6이다. AR1 시간 이질성에서 none 대비 −6.003%, seasonal 동질성/시간 이질성에서 −14.231%/−15.219% 개선하지만 sensitivity는 더 좋다. Post-shift 동질성의 후보 대 sensitivity Holm p=0.050751은 0.05보다 크다. 반올림해서 유의하다고 처리하지 않는다. Post-shift 후보는 no-query 대비 동질성 +8.277%, 시간 이질성 +12.973%로 악화한다.

Regime-shift에서는 주가격에서 sensitivity와 후보 모두 추가 query를 구매하지 않는다. 후보는 동일 MSE에 pilot 비용만 더한다. Null도 네 DGP 모두 후보 구매0이다. 이 사실은 weather-null에서 가치의 부호를 통계적으로 인증했다는 뜻이 아니다. 가격0 보조 실험의 null에서는 평균 약 9,082.56회 구매한다. Weather beta0은 misspecified baseline을 포함한 정책 가치0과 동일한 귀무가설이 아니다.

## 6. 학습 후보의 실패를 비용과 update로 분해

주설정·시간 이질성에서 J후보−Jsensitivity를 (후보−same-rank)+(same-rank−paid-pilot)+(paid-pilot−sensitivity)로 정확히 분해했다. 이는 이미 생성된 결과에 대한 사후 기술 항등식이다. 첫 항은 보정 updater를 고정했을 때 ranking/source/중단 행동 변경, 두 번째 항은 query mask와 비용을 고정한 학습 updater 변경, 마지막 항은 pilot 직접 비용과 배포예산 감소의 결합이다. 새 가설검정이나 독립 반복은 아니다.

{table(['조건','ranking·중단 변경','학습 updater 변경','pilot 비용·예산 감소','총차이'],decomposition)}

AR1과 seasonal에서 후보 악화는 pilot 비용만으로 설명되지 않는다. 같은 query 집합에서도 학습 updater가 각각 +0.004357, +0.003098 MSE를 더한다. Value 재순위·중단 변경도 각각 +0.006326, +0.008474 총목적 악화와 연결된다. Post-shift에서도 학습 updater는 같은 선택에서 +0.006269 악화한다. 반면 ranking/중단은 −0.007805로 일부 줄인다. 작은 target 표본에서 저차원화와 분할만으로 채널 이전 문제가 해결되지는 않았다.

가격0·regime-shift·시간 이질성의 MSE는 none0.568617, sensitivity0.568453, 후보0.567832이다. 이 보조 셀의 작은 이득을 주가격의 유료 개선으로 바꾸어 주장하지 않는다. Price0은 비용을 예산에서 차감하면서 목적에는 비용 가중치가 없는 별도 계약이다.

## 7. Query 고정 2×2 oracle factorial

Ranking은 fitted sensitivity와 oracle signed true-innovation value 두 종류다. Updater는 fitted와 oracle true-centered 두 종류다. 두 ranking 모두 같은 bank·eligibility·priority와 acquisition cap을 사용해 정확히 같은 총비용을 강제한다. 각 ranking이 만든 choice 배열은 두 updater가 그대로 공유하고 SHA를 기록한다. 따라서 updater 대조에서는 case·source·구매량·비용이 모두 같다. Updater를 고정한 대조는 ranking만 변경하지만 선택된 case와 source, 구매량은 달라질 수 있다.

Oracle true-centered update는 δ_T=s k_T(Z−E_T[Z|old])다. Predictor와 baseline f를 다시 학습하지 않는다. Gaussian stationary covariance와 선형 반응 가정에서 이 updater의 기대 gain은 (2sβ−s²)Δv_T다. 이 값을 ranking에 쓰지만, fitted updater의 기대 gain이라고 부르지는 않는다. Forced budget 때문에 음의 값도 구매할 수 있으며 null에서조차 구매가 강제된다. 이는 optional 운영 정책이 아니라 구성요소 진단이다. 알려진 stationary covariance와 true β를 사용하는 oracle은 target pilot에서 학습된 정보가 아니다.

다음 표는 cap0.5·시간 이질성의 paired 8-seed 결과이다. Factorial 120개 비교는 주 Holm family 밖의 기술 분석이며 CI는 모두 보정하지 않았다. 상대%는 각 대조 기준선의 평균 MSE 기준이다.

{table(['조건','대조','MSE 차이','pointwise 95% CI','상대 차이'],factor_table)}

Post-shift의 fitted-rank 고정 updater 효과는 −0.077679, CI[−0.087111,−0.068247], 약−11.065%다. Fitted updater 고정 ranking 효과는 −0.000122, CI[−0.000256,+0.000011]다. True updater에서 ranking 차이는 −0.000000536으로 더 작다. 이 DGP에서 v6의 큰 oracle 결합 개선은 updater를 고쳐서 재현된다. 다른 DGP 전체에 대한 일반적 원인 명제는 아니다.

Regime-shift에서는 interaction도 중요하다. Fitted rank에서 true updater만 바꾸면 +0.000687로 악화하지만 oracle rank에서는 true updater 변경이 −0.001619다. Fitted updater에 true-update용 ranking을 넣으면 +0.001572로 악화한다. 따라서 true-value ranking과 적용 updater의 정합성을 구분해야 한다. AR1·seasonal matched에서도 true updater가 작은 양의 차이를 만들었으므로 oracle이 항상 우수한 상한이라는 표현을 쓰지 않는다.

## 8. 추적 검증, 재현과 통계 한계

의미 있는 unittest 20개가 통과했다. 검사에는 미선택 pilot label/reading 교란 불변성, test 미래 값 및 잠재값 비사용, fit/audit 가구 분리, target label 중복 비용 제거, deadline·선택확률, audit 변경의 channel/multiplier 비간섭, 기존 updater 동치성, 고정 mask factorial 비용 일치, 미선택 test reading 비사용, trace의 정확한 loss identity가 포함된다.

Debug9914103 다음 protocol/source/dependency hash를 고정했다. 최종 seed는 14103,14159,14211,14267,14321,14373,14433,14489이다. 최종 실행 {reproduction['first_seconds']:.3f}초, 별도 process 재현 {reproduction['second_seconds']:.3f}초였다. 원시·paired·aggregate·trace 전체 CSV 12개가 byte 단위로 동일하다. 모든 total cap과 deadline을 만족했고 모든 ranking별 updater 쌍의 choice SHA가 같다.

원시 배포 행 {len(raw):,}, 원시 factorial 행 {len(fac):,}, 핵심 성능 행 {len(raw)+len(fac):,}이다. Pilot query 행은 {summary['pilot_query_rows']:,}, test query 감사 표본은 {summary['query_trace_rows']:,}이다. Trace는 값이나 손실과 무관한 결정적 선택 위치 표본이며 전체 query population 성능 표가 아니다. Pilot trace·summary·paired를 raw 성능에 더해 반복 수를 늘리지 않는다. 문자열 null은 response 범주이므로 CSV 읽기에서 NA로 변환하지 않는다.

8 seed paired t 검정은 작은 표본이며 정규성·독립성 근사에 의존한다. 상이한 price·budget·policy 행은 같은 데이터를 공유한다. 결과는 이 synthetic protocol에 대한 근거다. Real-household 모집단, 다른 비용 체계, 장기 시계열 drift, 여러 query의 상호작용, 임의 데이터 분포에 대한 보장은 없다.

## 9. DP와 certificate의 경계

훈련 fit은 add/remove household adjacency, Poisson q0.125, 160step, clip1, noise multiplier2, 공개 고정분모48을 사용한다. 명목 ε=5.22478195876979, δ=10⁻⁶이다. Source preprocessing은 공개 data에서 수행한다. 이 회계는 secret randomness로 해당 mechanism을 실행한다는 가정에 한정된다 [2]. Target pilot의 reading/label 사용에는 DP mechanism이 없고 raw diagnostics·공개 seed 산출물은 실제 보호된 release가 아니다. End-to-end household DP를 주장하지 않는다.

이 버전은 운영 LCB/certificate를 구현하지 않았다. Value calibration의 ridge penalty와 clipping은 certificate가 아니다. 최종 24개 검정의 Holm은 연구 비교 family를 위한 것으로 구매 안전성을 인증하지 않는다. Learn then Test는 유효한 risk 검정과 multiple testing을 연결하는 선행 방법이지만 [3], 여기의 unbounded paired gain fitting을 그 방식으로 인증한 것은 아니다.

## 10. 선행연구와 다음 판단

Active feature acquisition은 이미 관측에 따른 feature 선택과 정보 가치·비용을 다루는 연구 분야다. Stochastic Encodings for Active Feature Acquisition은 가능한 미관측 feature 실현을 latent model로 추론하는 방법을 제안한다 [1]. 이 논문은 실제 비교 baseline으로 구현하지 않았다. v7의 기여 범위는 기존 sensor acquisition 환경에서 oracle의 선택/updater 결합을 분리하고, paid target 잔차 보정이 강한 기준선을 넘지 못하는 조건을 비용까지 포함해 보인 초기 검증이다. 일반적 SOTA, 우선권, regret 최적성, 분포무관 certificate 주장은 없다.

유지할 것은 sensitivity/no-query 강한 기준선, deadline 및 정보 경계, 가구 분리, 모든 비용의 총예산 계산, 고정 query updater 비교다. 현재 structured residual 후보의 자동 채택과 무조건적인 유료 pilot 집행은 보류한다. 다음 변경은 관측 가능한 채널 오차와 response update를 더 잘 구분하는 제한된 보정, pilot 지출 전에 예상 정보가치를 확인하는 비용 gate, post-pilot 변화 감지다. 이는 아직 구현·검증되지 않은 후속 가설이며 이번 결과를 보고 새 파라미터를 골라 같은 test를 재사용하지 않았다.

## 11. 원시 파일과 출처

`results/per_seed.csv`의 grain은 seed/condition/response/budget/price/policy다. `factorial_per_seed.csv`는 seed/condition/response/budget/ranking/updater다. `paired.csv`와 `factorial_paired.csv`는 이 원자료에서 계산한다. `pilot_queries.csv`, `pilot_costs.csv`, `calibration.csv`, `parameters.csv`, `audits.csv`, `query_trace.csv`는 정보·비용·계수·선택 감사를 위한 파일이다. 정확한 단위와 통합 제외 규칙은 result_inventory.json에 명시한다.

1. Norcliffe et al. (2025), Stochastic Encodings for Active Feature Acquisition. https://proceedings.mlr.press/v267/norcliffe25a.html
2. Mironov, Talwar, Zhang (2019), Rényi Differential Privacy of the Sampled Gaussian Mechanism. https://arxiv.org/abs/1908.10530
3. Angelopoulos et al. (2021; revised2022), Learn then Test. https://arxiv.org/abs/2110.01052

위 출처는 2026-11-24에 공식 논문 페이지에서 확인했다. 통계·성능 수치는 외부 논문에서 가져온 값이 아니라 함께 제공하는 원시 CSV의 이 실험 결과다.
'''
    (HERE/'METHODS_RESULTS.md').write_text(report)
    core_metrics={k:'public-outcome standardized squared units' for k in ['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','household_p95_worst']}
    core_metrics.update({k:'count' for k in ['purchases','fast_purchases','slow_purchases','late_purchases']})
    core_metrics['actual_deployment_cost']='synthetic cost units'
    deploy_metrics={**core_metrics,**{k:'synthetic cost units' for k in ['upfront_query_cost','upfront_label_cost','upfront_total_cost','total_actual_cost']},
        'total_objective_mse_plus_price':'standardized MSE plus price times all policy costs per test case',
        'deployment_objective_mse_plus_price':'standardized MSE plus price times deployment costs per test case'}
    grains={'per_seed.csv':['seed','condition','response_type','budget_per_case','price','policy'],
        'factorial_per_seed.csv':['seed','condition','response_type','budget_per_case','ranking','updater'],
        'pilot_queries.csv':['seed','condition','response_type','household_id','source','group'],
        'pilot_costs.csv':['seed','condition','response_type'],
        'calibration.csv':['seed','condition','response_type','source','state'],
        'parameters.csv':['seed','condition','response_type','component','index'],
        'audits.csv':['seed','condition','response_type'],
        'query_trace.csv':['seed','condition','response_type','budget_per_case','price','policy','experiment','updater','position'],
        'aggregate.csv':['condition','response_type','budget_per_case','price','policy'],
        'factorial_aggregate.csv':['condition','response_type','budget_per_case','ranking','updater'],
        'paired.csv':['condition','response_type','budget_per_case','price','contrast','metric'],
        'factorial_paired.csv':['condition','response_type','budget_per_case','contrast','metric']}
    roles={'per_seed.csv':'raw_performance','factorial_per_seed.csv':'raw_oracle_diagnostic',
        'pilot_queries.csv':'selected_pilot_trace','pilot_costs.csv':'raw_cost_ledger','calibration.csv':'calibration_summary',
        'parameters.csv':'learned_parameters','audits.csv':'design_audit','query_trace.csv':'selected_test_trace',
        'aggregate.csv':'descriptive_aggregate','factorial_aggregate.csv':'descriptive_aggregate',
        'paired.csv':'descriptive_paired_inference','factorial_paired.csv':'descriptive_paired_inference'}
    inventory=[]
    for name,grain in grains.items():
        rows=load(name);seen=set()
        for row in rows:
            key=tuple(row[k] for k in grain);assert key not in seen,(name,key);seen.add(key)
        metrics=deploy_metrics if name=='per_seed.csv' else core_metrics if name=='factorial_per_seed.csv' else {}
        inventory.append({'path':str((HERE/'results'/name).relative_to(PROJECT)),
            'absolute_path':str(HERE/'results'/name),'role':roles[name],'rows':len(rows),'grain_columns':grain,
            'metrics':metrics,'include_in_combined_metrics':name in ['per_seed.csv','factorial_per_seed.csv'],
            'note':'Eight shared simulation seeds, never independent row samples. Raw diagnostic role remains distinct from deployable candidate.' if metrics else 'Audit/derived/trace output; excluded from combined scalar metrics to avoid double counting.'})
    payload={'project':'DeviceGuard v7','independent_seeds':8,'main_rows':len(raw),'oracle_rows':len(fac),
        'core_rows':len(raw)+len(fac),'literal_null_main_rows':sum(r['response_type']=='null' for r in raw),
        'csv_count':12,'tests_passed':20,
        'na_handling':'Use csv.DictReader or pandas keep_default_na=False. Literal null is a response category. NA Holm outside primary family is not zero.',
        'primary_family':{'file':'results/paired.csv','selector':'holm_family_member == True','tests':24,'metric':'total_objective_mse_plus_price','holm_improved':gains,'holm_worse':harms,'unresolved':24-gains-harms},
        'tables':inventory}
    (HERE/'result_inventory.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    (HERE/'REVIEW_LOG.md').write_text(f'''# DeviceGuard v7 검토 기록

## 범위와 보존

v7/deviceguard 안에만 실행·문서를 작성했다. v1–v6는 읽기 전용 의존성으로 사용하고 hash를 lock에 포함했다. Python은 `-B`, `PYTHONDONTWRITEBYTECODE=1`, BLAS1 thread를 사용했다. 외부 GPU, 자동 미리보기, 외부 upload를 하지 않았다. Root가 전체 부모 snapshot 및 배포를 담당한다.

## 실행 이력

1. 전체 설계와 예산/가격/primary24 대조를 protocol.json에 기록했다.
2. Test20개를 수행해 모두 통과했다. TEST_RESULTS.txt에 원문이 있다.
3. 최종과 분리된 debug9914103 전체12조건을 실행했다. Debug row를 신규 final8seed 결과로 세지 않았다.
4. lock_protocol.py로 source9개·protocol·debug/test log hash를 최종seed 이전 고정했다.
5. 최종8seed를 results에 실행했다. 실행시간 {reproduction['first_seconds']:.6f}초다.
6. 별도process를 reproduction에 실행했다. 실행시간 {reproduction['second_seconds']:.6f}초이며 전체CSV12개의 SHA256이 일치했다.
7. 원시 결과에서 총예산, 고정query mask/updater 쌍, primary24 검정, grain 중복, null literal 보존을 확인했다.

## 실패와 정정

본 구현의 invariant/debug/final/reproduction에서 실행 실패나 실험코드 수정은 없었다. 최종 결과 이후 파라미터·seed·기준·family를 바꾸지 않았다. 첫 한국어 보고서는 결과가 확정된 후 생성했으며 의미 있는 초기 보고서 정정본은 없다. 새로운 검토에서 의미 있는 오류를 발견하면 최초 원문을 보존한 뒤 정정한다.

## 해석 점검

주검정 개선3개는 모두 no-query 대비다. Sensitivity 대비 Holm 개선0, 두 강한 기준선 평균 동시 승리0이다. p=0.050751을 유의로 반올림하지 않는다. Null 및 regime-shift의 주가격에서는 후보가 query0이라 pilot 비용만 손해다. 32가구 pilot의 audit16은 value 계수를 학습하는 calibration 표본이며 certificate용 독립 최종 평가가 아니다.

Oracle factorial은 ranking별 선택mask를 두 updater가 정확히 공유한다. 강제 같은 비용의 구성요소 진단이므로 optional 배포 결과와 섞지 않는다. True-value 점수가 fitted updater에도 정확한 기대 gain이라고 주장하지 않는다. Post-shift 고정query updater 효과는 큰 개선이지만 다른조건 matched에서는 작은 악화도 있다. 이 사실을 숨기거나 oracle을 성능 상한으로 부르지 않는다.

Primary Holm24와 factorial120의 추론범위를 분리한다. Pointwise CI는 다중보정하지 않았고8seed의 작은 표본이다. Pilot/query/aggregate/paired/trace는 raw test 성능의 추가독립반복으로 세지 않는다. Raw CSV null 문자열을 NA로 읽지 않는다.

Target pilot에 DP 또는 유한표본/동시/shift certificate가 없다. Nominal training epsilon은 secret-randomness mechanism에만 해당한다. 예측기의 fine age/calendar 구조는 유지하지만 그 보존이 성능 개선을 보장하지 않는다. Novelty는 원인분리·제약된 잔차보정 실험의 범위이며 표준 ridge/AFA의 우선권이나 SOTA를 주장하지 않는다.

## 1차 문헌 확인

- https://proceedings.mlr.press/v267/norcliffe25a.html : 기존 AFA와의 차이. 구현baseline이나 우월성 근거가 아니다.
- https://arxiv.org/abs/1908.10530 : nominal Poisson Gaussian training accounting.
- https://arxiv.org/abs/2110.01052 : 유효한risk test 기반certificate와 현재 heuristic의 차이.

2026-11-24 공식논문 페이지를 확인했다. 구체적인 supported claim은 references.json에 기록했다.
''')
    print(json.dumps({'report_written':True,'core_rows':len(raw)+len(fac),'csv_reproduced':12,
        'primary_improved':gains,'primary_worse':harms,'primary_unresolved':24-gains-harms,'both_baselines_mean_wins':both}))


if __name__=='__main__':main()
