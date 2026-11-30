from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent


def markdown(frame,floatfmt='.8g'):
    def cell(v):
        if isinstance(v,float):return format(v,floatfmt)
        return str(v).replace('|','\\|').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def main():
    out=HERE/'results'
    rows=pd.read_csv(out/'rows.csv',keep_default_na=False)
    macro=pd.read_csv(out/'macro_per_seed.csv',keep_default_na=False)
    primary=pd.read_csv(out/'primary_comparisons.csv',keep_default_na=False)
    pairs=pd.read_csv(out/'paired.csv',keep_default_na=False)
    states=pd.read_csv(out/'state_rows.csv',keep_default_na=False)
    diag=pd.read_csv(out/'diagnostics.csv',keep_default_na=False)
    factors=pd.read_csv(out/'factorial_per_seed.csv',keep_default_na=False)
    decisions=json.loads((out/'decisions.json').read_text())
    verification=json.loads((HERE/'VERIFICATION.json').read_text())
    access=json.loads((HERE/'INFORMATION_ACCESS_AUDIT.json').read_text())
    assert access['status']=='passed'
    runtime=json.loads((out/'TIMING.json').read_text())['total_seconds']
    reruntime=json.loads((HERE/'reproduction/TIMING.json').read_text())['total_seconds']
    native=macro[macro.objective=='native_mae'].groupby(['dataset','method']).primary_loss.agg(['mean','std']).reset_index()
    mse=macro[macro.objective=='mse'].groupby(['dataset','method']).primary_loss.agg(['mean','std']).reset_index()
    zone=rows[(rows.dataset=='tetouan')&(rows.objective=='native_mae')].groupby(['zone','method']).primary_loss.mean().unstack('method').reset_index()
    selected_methods=['ridge','legacy_gate','grid_se1_prior1','continuous_prior1']
    st=states[(states.objective=='native_mae')&states.method.isin(selected_methods)].groupby(['dataset','method','state_name'])[
        ['conditional_loss','state_probability','total_loss_contribution','gamma']].mean().reset_index()
    diagnostic=diag[(diag.objective=='native_mae')&diag.method.isin(selected_methods)].groupby(['dataset','method'])[
        ['pool_oracle','selected_direction_oracle','selector_gap','gate_gap']].mean().reset_index()
    effects=factors[factors.objective=='native_mae'].groupby('dataset')[[
        'se_effect_without_prior','se_effect_with_prior','prior_effect_without_se','prior_effect_with_se','interaction']].mean().reset_index()
    choice=pd.DataFrame([{k:d[k] for k in ['dataset','zone','objective','candidate_name']} for d in decisions])
    choice=choice[choice.objective=='native_mae'].groupby(['dataset','zone','candidate_name']).size().rename('count_of_16_seeds').reset_index()
    meta=[]
    for d in decisions:
        if d['objective']=='native_mae' and not any(x['dataset']==d['dataset'] for x in meta):
            m=d['metadata'];example=rows[(rows.dataset==d['dataset'])&(rows.seed==d['seed'])&(rows.zone==d['zone'])].iloc[0]
            meta.append(dict(dataset=d['dataset'],measurement_rows=m['measurement_rows'],train_origins=m['split_sizes']['train'],
                development_origins=m['split_sizes']['development'],select_origins=int(example.select_origins),gate_origins=int(example.gate_origins),
                test_origins=m['split_sizes']['test'],first_test_origin=m['first_test_origin'],last_test_origin=m['last_test_origin'],
                physical_units=m['physical_units']))
    gate=primary[(primary.dataset=='tetouan')&(primary.contrast=='add_prior_with_se')].iloc[0]
    passed=bool(gate.relative_percent<=-.5 and gate.p_holm<.05)
    decision='External expansion gate passed; any selector-alignment follow-up requires a separately frozen development-only protocol.' if passed else 'External expansion gate failed; preserve original gate and stop conditional-prior/selector-alignment expansion in this run.'
    findings={}
    for dataset in ['uci_appliances','tetouan']:
        sub=pairs[(pairs.dataset==dataset)&(pairs.objective=='native_mae')]
        findings[dataset]={r.contrast:{k:(None if r[k]=='' else int(r[k]) if k in ['wins','ties','losses'] else float(r[k])) for k in ['candidate_mean','reference_mean','difference','relative_percent',
            'ci95_pointwise_low','ci95_pointwise_high','p_unadjusted','p_holm','sign_p','sign_p_holm','wins','ties','losses']}
            for _,r in sub.iterrows()}
    facts=dict(status='completed',new_deployable_policy_adopted=False,expansion_gate_passed=passed,expansion_decision=decision,
        native_results=findings,core_rows=len(rows),macro_rows=len(macro),state_rows=len(states),fresh_seed_count=16,
        actual_external_datasets=1,external_zones=3,independent_seed_count_is_not_48=True,
        uci_reuses_prior_holdout=True,source_power_units_unspecified=True,
        csv_reproduced=verification['csv_reproduced'],decisions_json_reproduced=verification['decisions_json_byte_identical'],
        tests_passed=verification['tests_passed'],runtime_seconds=runtime,reproduction_seconds=reruntime,
        information_access_contract_audited=True,additional_target_release_delay_steps=0,
        raw_meter_observed_through_t_minus_1=True,actual_release_archive_verified=False)
    (HERE/'KEY_FINDINGS.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2)+'\n')
    headline=('사전에 정한 외부 검증 확대 기준을 통과했다. 후속 selector alignment는 별도 동결된 개발 자료만으로 수행할 때에만 허용되며, 본실험의 최종 결과를 보고 정책을 고치지 않는다.' if passed else
        '사전에 정한 외부 검증 확대 기준을 통과하지 못했다. 기존 gate를 보존하고, 이번 실행에서 selector alignment나 조건부 prior를 추가하는 단계는 중단한다.')
    uc=findings['uci_appliances']['add_prior_with_se'];ex=findings['tetouan']['add_prior_with_se']
    report=f'''# MarketForge v9: 동일 grid에서 SE와 시간 prior의 분리 및 외부 검증

작성일: 2026-11-26

## 1. 결론과 실행 범위

고정된 7개 방향 후보와 동일 selector를 유지하고, SE 페널티 on/off × temporal prior on/off의 네 gate를 구현했다. 연속 최적화는 별도 비교로 분리했다. 실제 실험은 16개 fresh seed, 80개 bank fit, 1,152개 원시 성능 행, 640개 seed 내 macro 행, 3,456개 상태별 손실 행으로 완료했다. 새 Tetouan 자료의 세 zone을 시간순으로 검증했고 모든 zone은 seed 안에서 평균했다.

같은 SE와 grid를 유지한 prior 추가 효과는 기존 UCI native MAE에서 {uc['relative_percent']:+.5f}%, 새 Tetouan macro에서 {ex['relative_percent']:+.5f}%였다. 음수는 손실 감소다. Tetouan 주대조의 family 내 Holm 보정 p는 {ex['p_holm']:.6g}이며, 사전에 정한 실용 기준은 0.5% 개선이다.

가장 분명한 식별 결과는 SE 페널티의 효과 방향이 두 자료에서 뒤집혔다는 점이다. Prior가 없을 때 SE를 제거하면 UCI에서는 +1.938% 악화했고, Tetouan에서는 −0.525% 개선했다. 두 차이는 각각의 사전 family에서 Holm 보정 후 유의했다. 따라서 단일한 “SE는 유익하다” 또는 “SE는 해롭다”는 결론을 지지하지 않는다. 같은 grid의 prior 추가나 연속 최적화 변경에서 추가 이득은 확인되지 않았다.

{headline}

## 2. 보존한 설계와 식별할 가설

v8의 neural warmup, ridge 후보, 원자료 처리, 상태 정의, path 가중치, 7개 bank 및 `shrink_profile_oof` selector를 읽기 전용으로 재사용했다. 7개 후보는 null 1개, forecast-only checkpoint 4개, old/aligned 혼합 anchor 2개다. Native MAE에서는 목표 단위 변환 후 같은 7개 pool에서 방향을 하나 선택한다. 이 선택은 모든 gate arm에 고정한다.

기존 v8의 auxiliary continuation 모델은 이 base pool에 들어가지 않으므로 이번 비교에서는 훈련하지 않았다. 이는 서로 다른 bank를 비교한 것이 아니다. 작은 별도 debug 실험에서 v8의 base pool·ridge·직접 gate·temporal gate와 재구성한 값을 대조하는 테스트를 통과했다.

이전의 연속 temporal gate와 기존 gate 비교에는 SE 제거, prior 추가, 최적화 방식 변화가 섞여 있었다. v9는 같은 grid에서 두 regularizer를 분리하고, 연속 최적화 차이를 별도 대조로 남겼다.

| 방법 | SE | 시간 prior | 최적화 | 역할 |
|---|---|---|---|---|
| ridge | 없음 | 없음 | gamma=0 | 기본 예측 기준선 |
| legacy_gate | v8 유지 | v8 유지 | v8 유지 | 원래 gate |
| grid_se0_prior0 | 없음 | 없음 | 고정 grid | 비규제 grid |
| grid_se1_prior0 | 1.28×block SE | 없음 | 같은 grid | Native에서 legacy와 정확히 동일 |
| grid_se0_prior1 | 없음 | 강도 64 | 같은 grid | prior만 적용 |
| grid_se1_prior1 | 1.28×block SE | 강도 64 | 같은 grid | 확대 심사 후보 |
| continuous_prior0 | 없음 | 없음 | 구간 내 연속 최적화 | grid 해상도 분리 대조 |
| continuous_prior1 | 없음 | 강도 64 | 구간 내 연속 최적화 | v8 temporal 대조 |

## 3. Gate 목적값과 정보 접근 계약

Gate는 ridge B에 고정 방향 d를 gamma만큼 더한다. 각 state에서 gamma는 0부터 1까지 0.05 간격인 같은 21개 값 중 선택된다. 네 path의 확률은 0.85, 0.05, 0.05, 0.05로 고정했다.

State s의 grid 점수는 gate 구간에서 계산한 ridge 대비 가중 손실 차이 ΔL_s(gamma)에 SE를 켰을 때 1.28 × SE_s(gamma)를 더하고, prior를 켰을 때 α_s × (gamma − gamma_prior,s)^2를 더한 값이다. Native MAE에서 α_s는 64 × 가중 평균 |d| / W_s이며 W_s는 그 상태에 해당하는 가중 origin 질량이다. MSE 진단에서는 |d| 대신 d²를 쓴다. 동률이면 작은 gamma를 택한다.

Prior gamma는 gate보다 앞선 selector 구간에서 같은 선택 방향의 손실을 최소화해 추정한다. 이를 추정하는 데 최종 test target은 사용하지 않는다. Prior 강도 64를 바꾸거나 state별로 조정하지 않았다. `weighted_origin_mass`는 확률 가중합이며 자기상관을 제거한 effective sample size가 아니다.

SE는 origin별 가중 손실의 영향값을 48-origin 블록으로 나눈 뒤 블록 평균의 표준오차로 계산한다. 이것은 선택 페널티다. 선택 후 위험 신뢰상한이나 95% 무해성 인증을 보장하지 않는다. 네 gate의 prior, gamma, 평가 예측을 전부 고정한 뒤에만 test oracle 진단을 계산했다. 예측 hash의 불변성도 검사했다.

Native에서 `legacy_gate`와 `grid_se1_prior0`는 gamma 및 전체 예측이 정확히 일치했다. 반면 기존 MSE gate는 moment pooling 구조이므로 MSE의 grid factorial은 별도의 loss-based 진단이다. MSE legacy 대비 차이를 SE 하나의 순수 효과로 해석하지 않는다.

## 4. 자료, 타깃 단위와 시간 분할

기존 UCI Appliances Energy Prediction은 v1~v8에서도 사용했던 같은 가구·같은 시간 holdout이다. 새로운 훈련 seed를 추가했지만 독립 외부 검증이라고 부르지 않는다. 타깃은 이후 여섯 10분 appliance energy의 합이며 Wh 단위를 유지한다.

새 외부자료는 UCI Power Consumption of Tetouan City, DOI 10.24432/C5B034다. 공식 문서는 모로코 Tetouan의 세 distribution network를 설명하며 CC BY 4.0으로 배포한다. UCI 페이지에는 관측치 수 52,417이 표시되지만, 다운로드한 CSV에서 헤더를 제외하고 실제 읽은 관측은 52,416개다. 시간 간격은 10분이며 결측이 없음을 실제 파일에서 검사했다. 공식 변수 표의 target Units가 비어 있으므로 kW나 Wh를 추정하지 않았다.

Tetouan 타깃은 이후 여섯 source power 읽기의 평균이다. 에너지를 적분하거나 여섯 값을 합한 Wh 타깃이 아니다. 결과의 `native_mae`는 source power의 원래 단위로 보고한다. v8 호환 함수 내부의 `Wh_mae` 문자열은 목적함수 분기 이름일 뿐, Tetouan의 물리 단위를 의미하지 않는다.

Tetouan 입력은 해당 zone의 과거 power t−1, t−6, t−144 및 과거 6·24구간 평균, 달력, 다섯 과거 weather 변수다. 과거 power는 log1p로 변환한다. Fresh weather는 t−1, delayed weather는 t−7, unavailable은 학습 구간 평균에 대응하는 표준화 0을 사용한다. 미래 weather는 예측 입력으로 사용하지 않았다. 모델이 요구하는 보조 target 배열은 구성했으나 forecast-only warmup의 보조 손실 가중치는 0이다.

측정시각 기준 train 60%, development 20%, test 20%를 고정했고 target horizon이 경계를 넘지 않도록 5-origin purge를 적용했다. Development는 약 30%, 35%, 35%로 base 선택, direction 선택, gate 추정에 나누고 그 내부 경계도 purge했다. 표준화는 train만 사용한다.

{markdown(pd.DataFrame(meta))}

Tetouan의 train/development 경계 시각은 2017-08-07 09:30, development/test 경계는 2017-10-19 04:40이다. 모든 zone이 같은 시간을 공유한다. Source 시간대는 명시돼 있지 않아 UTC로 바꾸지 않았다. 과거 weather의 실제 발표 시각 archive를 확보한 것은 아니므로 실제 운영정보 도착 지연이 검증된 production 실험이라 주장하지 않는다.

### 4.1 원시 meter와 target 확정 지연의 구분

이 Market 실험은 원시 meter의 직전 읽기 t−1까지 예측 origin t 전에 사용할 수 있다고 가정한다. Target은 raw power[t:t+6]의 평균이며 여섯 미래 구간이 끝나면 성숙한다. 그 뒤에 추가되는 확정 지연은 0으로 두었다. TwinResolve의 별도 lag24 target release 계약은 이 실험에 적용하지 않았다. Fresh/delayed/unavailable은 다섯 weather 열에만 적용하며 로컬 meter 과거와 달력은 세 상태 모두에서 관측된다.

과거 평균 power[t−6:t]와 power[t−24:t]는 최대 t−1행만 포함해 현재 target의 t..t+5행과 겹치지 않는다. 이전 origin의 target 일부를 원시 meter 이력으로 재구성할 수 있지만, 이 문제에는 완료 후에도 target을 24단계 숨기는 제약이 없다. 따라서 사전에 고정된 정보 접근 가정에서는 모순이 없다. 원시 meter도 지연되거나 수정되는 운영 문제에는 현재 실험 결과를 그대로 적용할 수 없다.

최종 실행 뒤 시간 접근을 추가 감사했다. 세 zone 각각에서 첫 test origin부터 미래 power와 weather를 크게 바꾸어도 그 origin까지의 모든 입력이 비트 단위로 동일했고, 첫 test target은 실제로 바뀌었다. 상태별 입력에서 local meter와 달력 열이 동일한 것도 검사했다. 이는 코드의 시간 인과 관계 검사이며 실제 발표시각의 입증이 아니다. `INFORMATION_ACCESS_AUDIT.json`에 결과를 기록했으며 동결된 소스나 성능 결과를 바꾸지 않았다.

## 5. 사전 고정과 통계 단위

Final seed는 29103부터 137 간격의 16개 값이다. Debug 9994103은 보고된 추론에 포함하지 않았다. Debug와 불변식 통과 후 own source, 모든 원래 Python 의존성, protocol, UCI 및 Tetouan CSV와 provenance hash를 `PROTOCOL_LOCK.json`에 저장했다. Final 및 별도 재현 프로세스는 이 hash를 확인하고 시작했다. 결과를 보고 gamma grid, prior 강도, candidate pool, seed, 시간창, 타깃 정의를 바꾸지 않았다.

Tetouan의 세 zone은 같은 도시의 날씨와 시간을 공유하므로 seed 안에서 먼저 같은 가중치로 평균했다. Paired n은 16이며 48이 아니다. 16개 training seed는 같은 실제 시계열에 대한 알고리즘 난수 변동을 보여 준다. 16개의 독립 도시·건물·시간자료를 관측한 것이 아니므로 모집단 일반화에 대한 CI로 읽지 않는다. SignalBench와 seed 번호가 같아 두 연구의 결과를 합쳐 독립 n=32로 계산하지 않는다.

주대조는 다음 두 family만 정했다.

- `market_grid_factorial_8`: UCI 및 Tetouan의 native MAE에서 SE 제거 두 조건, prior 추가 두 조건. 총 8개.
- `market_continuous_4`: 두 자료에서 prior on/off 각각의 continuous 대 SE-off grid. 총 4개.

Family마다 paired 양측 t 검정과 exact sign 검정에 Holm 보정을 적용했다. T 검정은 seed 평균 차이, sign 검정은 동률을 제외한 방향 확률을 평가한다. 각각의 95% CI는 pointwise이며 동시 구간이 아니다. 두 family를 합친 전역 familywise error 통제는 주장하지 않는다. 나머지 MSE·state·zone·oracle 및 ridge 대조는 탐색적 진단으로 보존했다.

## 6. Native MAE 결과

각 자료 안에서 모든 16개 seed를 사용한 평균과 표준편차다. UCI와 Tetouan은 단위와 문제 범위가 달라 원점수끼리 평균하거나 우열을 비교하지 않는다.

{markdown(native)}

사전 주대조 전체는 아래와 같다. 차이는 후보 − 기준이며 음수가 유리하다.

{markdown(primary[['dataset','contrast','candidate_mean','reference_mean','difference','relative_percent','ci95_pointwise_low','ci95_pointwise_high','p_holm','sign_p_holm','wins','ties','losses']])}

SE를 제거한 native 차이는 UCI에서 16개 seed 중 14개 악화, Tetouan에서는 16개 모두 개선했다. Prior를 켠 조건에서도 SE 제거 효과 방향은 같았다. 이는 이 2×2 실험에서 가장 안정된 방향 차이다. 반면 Tetouan의 prior 추가는 같은 SE 조건에서 10개 seed가 개선했지만, 나머지 손해의 크기 때문에 평균은 0.090% 높아졌다. Seed 승수와 평균 개선은 서로 다른 수량이다.

연속 최적화로 바꾸었을 때의 평균 차이는 Tetouan에서 +0.00085%와 +0.00518%, UCI에서 +0.08237%와 +0.04712%였다. 모든 연속 대 grid 주대조가 보정 후 미해결이다. 연속 optimizer가 개발 목적값을 더 잘 맞출 수 있다는 사실은 새로운 test 이득으로 이어지지 않았다. 이번 설정의 주요 원인이 gamma 0.05 해상도의 거칠기라는 근거도 없다.

## 7. Factorial 효과와 외부 zone별 일관성

아래 효과는 SE나 prior를 추가했을 때의 평균 손실 변화다. 상호작용이 0이 아니면 두 변경의 기여를 하나의 순서 불변 값으로 더할 수 없다. 주검정은 앞서 정한 개별 대조만 사용했다.

{markdown(effects)}

Tetouan zone별 native MAE를 모두 남긴다. 이 표의 세 zone 행을 독립 표본으로 사용하지 않는다.

{markdown(zone)}

Tetouan에서 같은 SE를 유지한 prior 추가는 zone 1과 2의 평균 손실을 줄였지만 zone 3을 약 5.593 source power 단위 높였다. Zone 3에서는 ridge 681.578, 기존 gate 682.241, prior 후보 687.834였다. 전체 macro가 ridge보다 낮다는 사실만으로 모든 zone에서 안전하다고 말할 수 없다. Zone 3에서만 방법을 바꾸는 사후 규칙은 이번 최종 평가에 추가하지 않았다.

## 8. Fresh·delayed·unavailable 손실과 gamma

각 상태의 conditional loss는 해당 상태 질량으로 나눈 손실이고, total_loss_contribution은 전체 평균 손실에 대한 가중 기여다. 세 상태의 기여를 더하면 전체 손실이 된다. 아래 표는 ridge·기존 gate·확대 후보·연속 temporal의 16-seed 평균이며 Tetouan은 zone도 같은 가중치로 평균했다. 나머지 네 방법도 `state_rows.csv`에 전부 보존했다.

{markdown(st)}

Tetouan에서 prior를 같은 SE gate에 추가하면 fresh의 전체 손실 기여는 약 0.728 낮아졌으나 delayed는 약 1.182, unavailable은 약 0.139 높아졌다. 합계가 약 0.594의 평균 악화다. Delayed gamma의 평균은 약 0.381에서 0.546으로 커졌다. 이 기록은 prior가 작은 상태 질량에서 단순히 “안전한 수축”으로만 작용하지 않음을 보여 준다. Prior는 0으로 줄이는 규제가 아니라 이전 구간의 gamma로 끌어당기는 규제다.

SE 제거의 자료별 반전은 주로 fresh 기여에서 나타났다. UCI fresh 기여는 약 3.033 높아졌고, Tetouan fresh 기여는 약 3.334 낮아졌다. 따라서 희소한 unavailable 상태만으로 이 반전을 설명할 수 없다. 자료 간 함수, 시간 분포, 선택 방향의 차이가 함께 달라지므로 어느 하나를 원인으로 확정하지 않는다.

State probability는 설계한 path와 outage 시간 구조에서 얻은 가중 비율이다. 관측된 실제 서비스 장애 확률의 외부 추정값이 아니다. 평균 성능의 작은 차이가 특정 상태의 큰 손해를 숨기는지 이 표와 seed별 원자료로 함께 검토할 수 있다.

## 9. Selector와 gate의 평가용 오차 분해

Test target을 사용해 같은 7개 pool 안에서 최적으로 가능한 gamma를 사후 계산했다. Pool oracle은 그 pool 전체의 최선, selected-direction oracle은 개발 자료가 선택한 방향을 고정했을 때의 최선이다. `selector_gap`은 두 oracle의 차이이고 `gate_gap`은 실행한 gate와 selected-direction oracle의 차이다.

{markdown(diagnostic)}

Native MAE의 selector gap은 UCI 약 0.502, Tetouan 약 1.564였다. 기존 gate gap은 각각 약 1.074와 7.322이며, prior 후보에서는 약 1.589와 7.915였다. 이 유한 pool의 사후 진단에서는 prior 추가가 gate gap을 늘렸고, 외부 Tetouan의 gate 쪽 여유가 selector 쪽보다 컸다. 그래서 새로운 후보를 먼저 늘리면 해결된다는 해석보다 현재 gate의 자료 의존성을 확인하는 해석이 더 직접적이다. 이 oracle 여유가 미래에 그대로 회수 가능한 개선량이라는 주장은 하지 않는다.

각 방법의 test risk는 pool oracle + selector_gap + gate_gap으로 재구성된다. 이는 같은 유한 pool 안의 사후 진단이며 배포 가능한 oracle, causal regret, 전체 함수 공간의 최적 성능이 아니다. Oracle는 최종 방법 선택에 접근하지 않는다.

선택된 방향의 빈도도 모두 기록했다. 아래 count의 분모는 각 dataset/zone당 16개 training seed다.

{markdown(choice)}

## 10. MSE 보조 진단

Standardized target MSE는 아래와 같다. 실제 자료는 log1p 타깃의 train 표준화 좌표이고, synthetic은 원래 생성기의 표준화 target이다. Native MAE가 이번 실험의 주목적이며 MSE 결과로 주대조를 교체하지 않는다.

{markdown(mse)}

## 11. 계산 비용, 불변식과 별도 재현

| 항목 | 결과 |
|---|---|
| Fresh 최종 seed | 16 |
| Bank fit | 80 |
| 각 bank neural warmup | 51,200 update |
| 후보 방향 수 | 7 |
| 각 bank ridge solve | 4 |
| Gate별 추가 neural update | 0 |
| 원시 / macro / state 행 | 1,152 / 640 / 3,456 |
| 사전 주대조 | 12, 두 별도 family |
| 의미 있는 불변식 | 8개 통과 |
| 별도 프로세스 CSV | {verification['csv_reproduced']}개 모두 바이트 동일 |
| 별도 프로세스 decisions JSON | 바이트 동일 |
| Native legacy/grid identity | {verification['native_legacy_gate_identity_cases']}건 |
| 상태 손실 합산 최대 오차 | {verification['state_loss_reconciliation_error']:.3g} |
| 독립 통계 재계산 최대 오차 | {max(verification['maximum_statistical_errors'].values()):.3g} |
| 전체 본실험 시간 | {runtime:.2f}초 |
| 별도 재현 시간 | {reruntime:.2f}초 |

각 프로세스는 CPU thread 1로 실행했다. 두 suite와 다른 연구 작업이 같은 호스트를 공유했으므로 wall time을 개별 gate의 상대 속도나 production latency로 해석하지 않는다. 별도 재현은 같은 seed의 수치 재현이며 표본 수를 추가하지 않는다. Source/protocol/data hash를 final 종료 후 다시 확인했다.

8개 테스트는 원래 bank 레시피 재현, 연속 학습 목적값과 grid의 관계, native legacy identity, 단위 재스케일에 따른 gamma 불변성, prior-off의 prior 비의존성, test 타깃 오염에 대한 gate 불변성, Tetouan 시간·단위 계약, zero direction의 zero gamma tie를 확인한다.

## 12. 선행연구와 참신성 범위

Cawley와 Talbot은 유한 validation 표본에서 모델 선택 기준 자체가 과적합할 수 있고 그 효과가 알고리즘 간 차이와 비슷하게 커질 수 있음을 논의했다. 이 때문에 이번 비교는 새로운 훈련 seed만 추가한 기존 UCI 검증과 새로운 Tetouan 자료 검증을 구분하고, 모든 final gate를 사전에 고정했다. 동일 방향에서 grid를 유지한 regularizer 분리, 실제 타깃 단위 보존, 상태별 손실과 사후 오차 분해가 이번 작업의 구체적 기여다.

Shrinkage, ridge, 시간 prior, block SE, finite-grid ablation 자체를 새 원리라고 주장하지 않는다. 새 안전보장, 일반 drift 적응 보장, 통계적 무해성 인증이나 최적 후보 선택 정리를 제시하지 않았다.

- Cawley, G. C. & Talbot, N. L. C. (2010). On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. JMLR 11:2079–2107. https://www.jmlr.org/papers/v11/cawley10a.html
- Salam, A. & El Hibaoui, A. (2018). Power Consumption of Tetouan City. UCI Machine Learning Repository. DOI: 10.24432/C5B034. https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city
- Candanedo et al. Appliances Energy Prediction. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
- 프로젝트 선행 구현: `v8/market_signal/market.py`, `v8/market_signal/common.py`, 보존된 이전 results.

## 13. 적용 및 후속 결정

{headline}

기존 UCI 결과의 반복이나 사후 좋은 zone만 선택해 이 결정을 뒤집지 않는다. 복잡한 모델을 추가하는 대신 이번 구현과 식별 결과, 원래 baseline, 단위 계약, 전체 상태별 기록을 보존한다. 외부자료 한 도시와 한 시간 holdout의 결과가 모든 건물·도시·season에 적용된다고 일반화하지 않는다.

전체 원자료, 각 bank checkpoint, gamma와 prior, 선택한 방향, 비용, state 손실, oracle 진단, 사전 및 탐색 paired 대조, runtime을 `results`에 남겼다. 초기 가설이 맞지 않은 경우도 파일과 보고서에서 삭제하지 않았다.
'''
    (HERE/'METHODS_RESULTS.md').write_text(report)
    (HERE/'REVIEW_LOG.md').write_text('''# MarketForge v9 검토 기록

1. 기존 v1~v8을 수정하지 않고 v9/market만 작성했다. 외부 Tetouan 원본은 부모가 확보한 파일을 읽기 전용으로 사용했다.
2. Debug와 8개 불변식 후 final seed 전에 source/protocol/data hash를 고정했다.
3. Native MAE에서 같은 grid, 같은 선택 방향을 유지한 2×2를 분리했고 원래 gate와 grid_se1_prior0의 동일성을 검사했다.
4. MSE의 기존 moment gate와 새 grid는 구조가 다르므로 순수 SE ablation으로 표현하지 않았다.
5. 공식 웹페이지의 52,417 instances와 실제 CSV의 52,416 관측 차이를 기록했다. 실제 읽은 행 수와 검증치를 사용했다.
6. Tetouan source의 단위가 명시되지 않았으므로 Wh 또는 kW를 추정하지 않았다. 기존 코드의 목적함수 분기명과 물리적 단위 표기를 분리했다.
7. Zone은 seed 내 macro로 집계했다. 같은 실자료의 seed 반복, 같은 seed 번호를 쓰는 SignalBench, 별도 재현을 독립 자료 수에 합산하지 않았다.
8. Final 결과를 보고 gate, prior, grid, seed, 자료, 시간창을 수정하지 않았다. 사전 확대 기준의 통과 여부를 그대로 기록했다.
9. 별도 프로세스 재현과 독립 통계 재계산을 완료했다. 검증 후 작성한 설명 파일은 모델 계산이나 수치 결과를 변경하지 않는다.
10. 최종 실행 뒤 부모의 요청으로 raw meter 정보 접근을 추가 감사했다. Market에는 완료 뒤 target lag24가 없고, t−1 raw meter 관측을 허용하는 계약임을 확인했다. 미래 입력 오염을 세 zone에서 검사했으며 성능 결과는 수정하지 않았다. 실제 발표시각의 외부 증거가 없는 점도 명시했다.
''')
    print(json.dumps(dict(report_completed=True,expansion_gate_passed=passed,tetouan_prior_with_se_percent=float(gate.relative_percent),
        tetouan_holm_p=float(gate.p_holm)),ensure_ascii=False))


if __name__=='__main__':main()
