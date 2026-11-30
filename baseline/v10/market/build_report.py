"""Postfinal reporting only. Does not fit, select, or alter a scientific artifact."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def write_json(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    cfg = json.loads((HERE / 'protocol.json').read_text())
    verification = json.loads((HERE / 'VERIFICATION.json').read_text())
    assert verification['completed']
    f = pd.read_csv(OUT / 'rows.csv')
    p = pd.read_csv(OUT / 'primary_comparisons.csv')
    a = pd.read_csv(OUT / 'aggregate.csv').set_index('method')
    s = pd.read_csv(OUT / 'state_aggregate.csv')
    g = pd.read_csv(OUT / 'gate_rows.csv')
    curve = pd.read_csv(OUT / 'gate_curve.csv')
    d = pd.read_csv(OUT / 'diagnostics.csv')
    names = ['ridge', 'legacy_gate', 'gate_e0_mass', 'gate_e1_mass',
             'gate_e0_information', 'gate_e1_information']
    candidate = cfg['fixed_candidate']
    primary = p[p.contrast.eq('candidate_vs_legacy')].iloc[0]
    norm = p[p.contrast.eq('normalization_e1')].iloc[0]
    fold = f.groupby(['fold', 'method']).primary_loss.mean().unstack()
    fold_change = 100 * (fold[candidate] / fold.legacy_gate - 1)
    st = s.pivot(index=['fold', 'state_name'], columns='method', values='conditional_loss')
    state_change = 100 * (st[candidate] / st.legacy_gate - 1)
    adoption = {
        'minimum_relative_improvement_pass': bool(primary.relative_percent <= -100 * cfg['minimum_practical_fraction']),
        'deployment_Holm_p_pass': bool(primary.p_holm < .05),
        'every_fold_mean_harm_pass': bool(fold_change.max() <= 100 * cfg['max_fold_harm_fraction']),
        'every_fold_state_harm_pass': bool(state_change.max() <= 100 * cfg['max_state_harm_fraction']),
    }
    adoption['promote_fixed_candidate'] = all(adoption.values())
    gate = g[g.method.eq(candidate)]
    oldgate = g[g.method.eq('gate_e0_mass')]
    badcurve = curve[curve.method.eq(candidate) & curve.gamma.gt(0) & ~curve.eligible]
    dg = d[d.method.eq('legacy_gate')]
    legacy = float(a.loc['legacy_gate', 'mean'])
    oracle = {n: float(dg[n].mean()) for n in ['pool_oracle', 'selected_direction_oracle', 'selector_gap', 'gate_gap']}
    oracle.update(pool_oracle_improvement_percent=100 * (legacy - oracle['pool_oracle']) / legacy,
                  selected_direction_oracle_improvement_percent=100 * (legacy - oracle['selected_direction_oracle']) / legacy,
                  selected_direction_not_pool_best_banks=int(dg.selector_gap.gt(1e-12).sum()),
                  n_banks=len(dg), exploration_only=True,
                  class_restriction='fixed seven directions, one common direction per bank, state-specific constant gamma in [0,1]')
    fv = f[f.method.eq(candidate)].set_index(['fold', 'seed'])
    changed = {}
    for ref in ['legacy_gate', 'gate_e1_mass']:
        rv = f[f.method.eq(ref)].set_index(['fold', 'seed'])
        cols = ['gamma_fresh', 'gamma_delayed', 'gamma_unavailable']
        changed[ref] = {'banks_with_different_prediction_hash': int((fv.prediction_sha256 != rv.prediction_sha256).sum()),
                        'state_gamma_changes': ((fv[cols] - rv[cols]).abs() > 1e-12).sum().astype(int).to_dict()}
    normalization = []
    for (fold_name, state_name), z in oldgate.groupby(['fold', 'state_name']):
        normalization.append(dict(fold=fold_name, state=state_name, gate_origins=int(z.origin_support.iloc[0]),
            weighted_origin_mass=float(z.weighted_origin_mass.iloc[0]),
            weight_normalized_origin_count=float(z.weight_normalized_origin_count.iloc[0]),
            mass_to_information_prior_ratio=float(z.weight_normalized_origin_count.iloc[0] / z.weighted_origin_mass.iloc[0]),
            independent_temporal_ESS=False))
    findings = dict(fixed_candidate=candidate, candidate_vs_legacy=primary.to_dict(),
        information_vs_mass=norm.to_dict(), adoption=adoption,
        fold_relative_percent=fold_change.to_dict(),
        fold_state_relative_percent={f'{k[0]}/{k[1]}': float(v) for k, v in state_change.items()},
        eligibility=dict(candidate_selected_rows=len(gate), candidate_nonzero=int(gate.gamma.gt(0).sum()),
            maximum_selected_current_evidence=float(gate.current_evidence_score.max()),
            ineligible_nonzero_grid_points=len(badcurve),
            total_nonzero_grid_points=int((curve.method.eq(candidate) & curve.gamma.gt(0)).sum()),
            changed_final_choices_in_factorial=0, effect_on_external_mean=0.,
            primary_contrasts=['eligibility_mass', 'eligibility_information']),
        exploratory_oracle=oracle, exploratory_changed_gammas=changed,
        normalization_diagnostics=normalization,
        denominators=dict(rows=192, banks=32, seeds=16, folds=2, independent_households=1,
            test_origins_2009=52027, test_origins_2010=45652,
            gate_rows=384, gate_curve_rows=8064, state_rows=576),
        no_final_tuning=True, conclusion='retain legacy; no alternative-arm promotion after final')
    write_json('KEY_FINDINGS.json', findings)
    schema = dict(correction_type='metadata clarification only; original files and locked source preserved',
        affected_files=['DATA_PREFLIGHT.json', 'results/metadata.json', 'results/decisions.json',
                        'results/checkpoints/*/decisions.json', 'reproduction_subset/metadata.json',
                        'reproduction_subset/decisions.json', 'reproduction_subset/checkpoints/*/decisions.json'],
        inherited_field='metadata.primary_metric', inherited_value='standardized_target_MSE',
        meaning='Legacy data constructor default. It is not the primary reported v10 evaluation metric.',
        actual_primary_metric='expected absolute error over four prespecified availability paths in native kW',
        actual_rows_field='results/rows.csv: objective=native_mae, native_unit=kW, primary_loss',
        target='next six complete 10-minute mean active-power observations averaged, next-hour mean kW',
        neural_training_target='standardized log1p next-hour mean kW',
        legacy_internal_objective_name='Wh_mae is an inherited code identifier; it does not set physical units',
        code_evidence=['v10/market/methods.py:study -> v9.direction_bank(...,Wh_mae) and v9.evaluate(...,Wh_mae)',
                       'v9/market/methods.py:direction_bank uses data[native]',
                       'v9/market/methods.py:evaluate uses abs(pred-y) when objective!=mse'],
        scientific_source_modified=False, numerical_results_modified=False, additional_selection=False)
    write_json('RESULTS_SCHEMA.json', schema)

    method_table = table(['방법', '두 fold 평균 MAE, kW', 'legacy 대비 변화', '해석'], [
        [n, f'{a.loc[n,"mean"]:.9f}', f'{100*(a.loc[n,"mean"]/legacy-1):+.6f}%',
         {'ridge':'선형 기준선', 'legacy_gate':'원래 강한 기준선',
          'gate_e0_mass':'v9 prior 동치 arm', 'gate_e1_mass':'current eligibility만 추가',
          'gate_e0_information':'정규화만 변경', 'gate_e1_information':'사전 고정 후보'}[n]] for n in names])
    contrast_table = table(['사전 대조', '평균 차이, kW', '상대 변화', '점별 95% CI, kW', 'Holm p', '승/무/패'], [
        [r.contrast, f'{r.difference:+.9f}', f'{r.relative_percent:+.6f}%',
         f'[{r.ci95_pointwise_low:+.9f}, {r.ci95_pointwise_high:+.9f}]',
         f'{r.p_holm:.8g}', f'{r.wins}/{r.ties}/{r.losses}'] for r in p.itertuples()])
    slice_table = table(['fold', '후보 MAE', 'legacy MAE', '전체 변화', 'fresh 변화', 'delayed 변화', 'unavailable 변화'], [
        [year, f'{fold.loc[year,candidate]:.9f}', f'{fold.loc[year,"legacy_gate"]:.9f}',
         f'{fold_change[year]:+.6f}%', *[f'{state_change[(year,z)]:+.6f}%' for z in ['fresh','delayed','unavailable']]]
         for year in fold.index])
    prior_table = table(['gate fold/state', 'weighted mass', '정규화 origin 수', '기존 prior / 새 prior'], [
        [f'{r["fold"]}/{r["state"]}', f'{r["weighted_origin_mass"]:.2f}',
         f'{r["weight_normalized_origin_count"]:.2f}', f'{r["mass_to_information_prior_ratio"]:.3f}'] for r in normalization])
    report = f'''# ENERGY MarketForge v10: 구현, 외부 검증, 채택 판단

## 1. 결론

현재 증거에 따른 채택 적격성 판단과 과거 prior에 따른 강도 선택을 분리했고, 상태 빈도와 관측 origin의 가중 집중도를 분리하는 정규화를 구현했다. 사전에 고정한 후보는 `{candidate}`다. 새 UCI235 단일 가구의 2009년과 2010년 시간 블록에서 16개 seed, 32개 bank를 실제 CPU로 평가했다.

후보 평균 MAE는 {primary.candidate_mean:.12f} kW, 원래 강한 `legacy_gate`는 {primary.reference_mean:.12f} kW다. 후보의 상대 변화는 {primary.relative_percent:+.8f}%, deployment family Holm p={primary.p_holm:.9f}다. 사전 최소 0.5% 개선과 유의성 기준을 모두 충족하지 못했다. fold 평균 1% 및 fold×state 평균 2% 손해 제한은 충족했지만 그것만으로 개선 성공이 되지는 않는다. 최종 판단은 기존 legacy 유지다. 최종 점수가 조금 더 좋은 다른 ablation으로 갈아타지 않는다.

2×2 실험에서 eligibility의 외부 결과 효과는 정확히 0이었다. 정보량 정규화는 mass 정규화보다 {norm.relative_percent:+.8f}% 악화했다. factorial Holm p={norm.p_holm:.9f}로 seed 변동에 대해 일관된 차이였으나 절대 차이는 {norm.difference:.9f} kW에 불과하다. 통계적 일관성과 실질적 가치가 다름을 보여준다.

근거는 `results/rows.csv` 192행, `primary_comparisons.csv` 6행, `state_rows.csv` 576행이다. 아래 모든 primary 비교는 두 fold를 seed 안에서 동일 가중 평균한 16개 paired 값에 기초한다.

## 2. 무엇을 바꿨는가

기존 bank의 일곱 direction, direction selector, gamma 0부터 1까지 간격 0.05의 grid, 48-origin block, SE 계수 1.28, prior 강도 64를 보존했다. 새 신경망이나 새 direction을 추가하지 않았다. 하나의 bank와 선택 direction을 여섯 방법이 공유하므로 대조는 gate 변경에 집중된다. `gate_e0_mass`의 gamma는 각 bank에서 frozen v9 구현과 배열 완전 일치를 검사했다.

첫 변경은 적격성이다. 상태별 gamma=0을 항상 허용하고, gamma>0은 현재 gate 구간에서 계산한 `절대오차 차이 + 1.28 × block SE < -1e-12`일 때만 허용한다. 적격한 집합 안에서 기존 목적함수인 현재 증거 점수와 `alpha × (gamma-prior_gamma)^2`의 합을 최소화한다. prior_gamma는 더 이른 select 구간에서 추정한다. E0은 이 적격성 제약을 적용하지 않고, E1은 적용한다. gamma=0의 prior 상수를 모든 점수에서 빼기만 하면 argmin은 변하지 않는다. 실제 변경은 허용되는 gamma 집합을 바꾸는 것이다.

두 번째 변경은 prior 정규화다. 상태별 origin 가중치를 w_t라고 하면 기존 분모는 `sum(w_t)`, 새 분모는 `sum(w_t)^2 / sum(w_t^2)`다. alpha는 `64 × mean(abs(direction)) / 분모`다. 후자는 동일한 상태의 origin 가중치를 공통 양의 상수로 배율 변경했을 때 변하지 않는다. 모든 path probability의 임의 변경에 불변이라는 뜻은 아니다. 시간 상관을 제거한 독립 ESS도 아니다. 이름을 `weight_normalized_origin_count`로 기록했다.

이 설계는 regularization과 채택의 역할을 분리하는 공학적 개선이다. 선행연구 전체에 대한 최초성 주장은 하지 않는다. gate 라벨을 적격성 검사와 gamma 선택에 재사용하고 21개 후보를 비교한다. 현재 SE 점수를 확률적 위험 보증이나 유효한 confidence bound로 해석하지 않는다. 통계적으로 보정된 선택과 검정의 관계는 [Zecchin 등, Adaptive Learn-then-Test, ICML 2025](https://proceedings.mlr.press/v267/zecchin25a.html)를 참고했으나 그 논문의 절차나 보증을 구현한 것은 아니다.

## 3. 새 자료와 시간 계약

공식 출처는 [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), DOI [10.24432/C58K54](https://doi.org/10.24432/C58K54), CC BY 4.0이다. 원본 ZIP은 `external_data/household_power_original.zip`, SHA256 `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`다. 원자료 2,075,259분을 좌측 폐구간의 10분 평균 207,527행으로 집계했다. 원자료 범위는 2006-12-16 17:24부터 2010-11-26 21:02까지다. 자세한 provenance는 `external_data/SOURCE.json`과 `prepare_data.py`에 있다.

타깃은 다음 여섯 10분 구간의 평균 active power를 평균한 다음 한 시간 평균 kW다. 에너지 Wh가 아니다. 다음 여섯 bin 모두 각 10개의 실제 관측을 가진 경우만 평가한다. 원자료 전체에서 불완전 타깃 bin은 2,663개다. 입력의 과거 결측만 forward fill하고 미래값 보간이나 backward fill은 하지 않는다. 타깃의 완전 관측 여부에 따른 complete-case 평가이므로, 타깃이 관측되지 않은 모든 운영 상황까지 검증한 것은 아니다.

입력은 과거 active power lag1/lag6/lag144와 과거 6/24-bin 평균, 시각·주말·이전 meter 결측 지표, 보조 전기 센서 다섯 개다. 보조 센서는 reactive power, voltage, sub-metering 1/2/3이다. fresh는 t-1, delayed는 t-7, unavailable은 훈련 평균으로 대체한다. active power meter의 과거값은 t-1에 이용 가능하다고 가정한다. 이는 보조 전기 센서의 가용성 실험이며 기상자료 검증이 아니다. 실제 배포시각이나 revision archive가 없는 자료이므로 운영 지연은 모델링한 가정이다. 원자료의 현지 시각을 그대로 사용하며 UTC/DST 변환을 주장하지 않는다.

| fold | 훈련 | 개발 | 최종 test | 훈련/개발/test origin 수 |
| --- | --- | --- | --- | --- |
| year2009 | 2007년 | 2008년 | 2009년 | 51,897 / 52,596 / 52,027 |
| year2010 | 2007~2008년 | 2009년 | 2010-01-01~2010-11-26 | 104,498 / 52,027 / 45,652 |

같은 정해진 chronology에서 2009년 결과가 다음 2010년 개발 구간에 들어가는 것은 사전 rolling 계약이다. 2009년 최종 성능을 보고 알고리즘을 고르거나 변경하지 않았다. 각 fold의 개발 구간은 base 30%, select 35%, gate 35%로 나누고 경계에서 예측 horizon에 맞춘 5-origin purge를 사용한다. 최대 훈련 타깃 시각은 개발 시작보다, 최대 개발 타깃 시각은 test 시작보다 엄격히 이르다. gate origin 수는 18,409/18,210, select origin 수는 18,404/18,204다.

v9에서 이미 사용한 Tetouan은 개발·회귀 확인용으로만 남겼다. debug seed 99961002는 축소 bank였고, 선택 가능한 최종 후보와 파라미터는 성능 기반 선택 없이 고정했다. 선택적 Tetouan 12-bank 개발 작업은 완료된 5-bank를 보존하고 중단했다. 새 UCI235 최종 source/data/protocol hash 고정 시각은 `PROTOCOL_LOCK.json`의 2026-11-26T16:57:41.731876+00:00이다. 최종 seed는 42103+137i, i=0,...,15이며 개발 seed와 겹치지 않는다.

## 4. 사전 대조 결과

{method_table}

{contrast_table}

음수 차이가 개선이다. eligibility 두 대조와 정규화 두 대조는 factorial family 4개로 Holm 보정했다. 고정 후보의 legacy/v9-prior 대조 두 개는 별도 deployment family로 Holm 보정했다. CI는 점별 95% paired-t 구간이며 동시신뢰구간이 아니다. exact sign 검정과 보정값도 `primary_comparisons.csv`에 있다. 후보 대 legacy는 3승·13무·0패지만 non-tie가 3개뿐이므로 sign p=0.25다. 정규화 대조는 1승·2무·13패다.

후보가 ridge보다 6.208513% 낮은 MAE를 보인 비교는 탐색적 참고다. legacy가 이미 대부분의 ridge 대비 개선을 달성하므로 이를 새 eligibility/정규화의 성과로 계산해서는 안 된다. 기준선 선택을 바꾸지 않는다.

### 사전 손해 제한

{slice_table}

최악 fold 평균 변화는 {fold_change.max():+.6f}%, 최악 fold×state 평균 변화도 {state_change.max():+.6f}%다. 두 제한은 통과했지만 최소개선 및 통계적 근거 제한을 통과하지 못했으므로 전체 채택은 거절이다. 여기서 제한은 관측한 fold/state 평균에 대한 규칙이다. 개별 origin이나 개별 seed 손해의 확률적 보증이 아니다.

## 5. 원인 진단과 실제 남은 개선 폭

이 절은 사전 primary 대조 이후 계산한 탐색적 진단이다. 정책·threshold·seed·자료 선택에는 사용하지 않았다.

eligibility가 평균을 바꾸지 않은 이유는 선택점이 이미 조건을 만족했기 때문이다. `gate_rows.csv`에서 E1+information은 96개 bank×state 점 전부 gamma>0이며 현재 증거 점수 최댓값도 {gate.current_evidence_score.max():.12f}로 음수다. E0의 선택점 역시 모두 음수다. E1 후보 grid의 양의 gamma 1,920개 중 5개만 부적격이었다. 모두 year2009 seed42925의 delayed 상태 gamma 0.80~1.00에 해당하며 원래 argmin이 아니었다. E1 두 arm 전체에서는 192개 선택점 모두 증거 조건을 만족했다. 이 자료에서 fallback 차이를 입증한 것은 아니다. 합성 단위 검사에서는 해로운 prior가 E0의 양의 gamma를 유도하는 반례를 만들고 E1이 0을 선택함을 확인했다.

정규화는 희귀 상태에서 prior를 크게 약화했다.

{prior_table}

delayed 상태의 기존 prior는 새 prior의 20배다. unavailable은 약 13.3배다. fresh는 약 1.13배로 차이가 작다. 실제 후보와 E1+mass의 gamma가 달라진 경우는 fresh 0/32, delayed 15/32, unavailable 11/32이다. 예측 hash가 달라진 bank는 18/32다. 전체 MAE에서 정보량 정규화가 나빠졌다는 결과는 빈도와 정보량의 분리가 모든 데이터에서 더 좋은 regularization을 만든다는 주장을 지지하지 않는다. 이 실험에서는 더 강했던 기존 prior가 작은 일반화 이득을 주었다.

후보와 legacy의 예측 hash가 다른 bank는 3/32뿐이다. 상태별 gamma 변경도 각각 fresh 1회, delayed 1회, unavailable 1회다. year2009는 모든 평균이 같고 미세한 차이는 year2010에만 있다. 구조적 변경의 크기와 최종 행동 변화의 크기를 구분해야 한다.

평가전용 test oracle은 개선 폭의 제한을 보여준다. `diagnostics.csv`, `method==legacy_gate` 32행에서 선택 direction에 대한 상태별 연속 gamma oracle 평균은 {oracle['selected_direction_oracle']:.12f} kW, 일곱 direction 전체에서 test 정답으로 고른 oracle 평균은 {oracle['pool_oracle']:.12f} kW다. legacy 대비 각각 {oracle['selected_direction_oracle_improvement_percent']:.6f}%, {oracle['pool_oracle_improvement_percent']:.6f}% 여지다. selector가 최선 direction을 놓친 bank는 5/32이고 그 평균 gap은 {oracle['selector_gap']:.12f} kW다. oracle은 frozen MAE 함수의 [0,1] 범위 연속 최적값이며 test 정답을 쓰므로 배포 가능한 방법이 아니다.

이 고정 bank와 bank별 단일 direction, 상태별 상수 gamma 클래스에서는 test 정답으로 방향과 gamma를 고르더라도 평균 개선 가능 폭이 사전 0.5% 기준보다 작았다. gamma gate만 바꾸며 같은 실험을 반복하는 우선순위는 낮다. 더 큰 개선을 목표로 한다면 새 정보나 더 좋은 direction을 추가한 뒤 새 시간·가구 검증을 별도로 설계해야 한다. 이번 결과로 기준을 낮추거나 후보 bank를 추가한 최종 재평가는 하지 않았다.

## 6. 통계적 해석의 범위

독립 반복 단위는 고정된 시계열에 대한 16개의 계산 seed다. 두 연도를 먼저 seed 내부에서 평균했다. 32 bank를 독립 표본 32개로 계산하지 않았으며, 수만 origin을 독립 반복으로 계산하지도 않았다. 단일 가구이므로 16가구나 서로 독립인 16개 환경의 근거가 아니다. 계절성과 meter 특성, 겹치는 훈련/개발 자료, 시간 상관은 남는다. paired-t CI와 p는 이 고정 데이터에서 seed에 따른 변동을 요약한다. 모집단 가구, 새 기관, 미래 변동에 대한 불확실성은 포함하지 않는다.

누출 검사는 선택에 test 타깃 0개 사용, test 타깃 교란 시 gamma 불변, 공통 bank/direction, 훈련·개발·test chronology, gamma=0 가능성, E1의 nonzero current evidence 조건을 확인했다. 이 검사는 보증 정리의 대체물이 아니다. 특히 gate 점수의 1.28 SE가 실제 선택 후 위험 한계를 제공한다고 주장하지 않는다.

## 7. 계산과 검증

최종 bank 32개는 총 1,638,400개의 warmup 신경망 update를 수행했고 bank당 일곱 direction과 네 ridge penalty를 사용했다. 여섯 gate arm은 bank를 공유하며 추가 gate용 신경망 update는 0이다. gate label 수와 연산량은 `results/costs.csv` 32행에 기록했다. 라벨 구매 비용이나 서비스 지연의 경제적 비용을 모델링한 실험은 아니다. 자원 경합과 중단이 있었으므로 elapsed time을 알고리즘 속도 우위로 사용하지 않는다.

사전 지정 year2009/year2010 각각 첫 seed42103과 마지막 seed44158, 총 4 bank를 독립 재실행했다. 각 bank의 여섯 원자료 CSV와 decisions JSON이 최종 checkpoint와 SHA256 바이트 일치했다. 32-bank 전부를 재학습한 것은 아니다. 전체 최종 192행과 6개 primary 대조는 별도로 다시 집계하여 paired-t, exact sign, Holm 보정을 검증했다. state contribution의 합이 전체 MAE와 일치함을 확인하고 8개 단위 검사를 통과했다. `VERIFICATION.json`, `TESTS_FINAL.log`, `verify_subset.py`가 증거다.

실행 실패와 과학적 미달은 별도로 보존했다. 선택적 개발 중단, 6-bank 완료 후 순차 실행의 의도적 중단, ProcessPool의 BrokenProcessPool, 독립 shard1의 exit137, 자원 안정화를 위한 shard2의 의도적 중단이 있었다. 강제 종료 원인은 확정하지 않았고 메모리 압박은 가능성으로만 기록했다. 이후 완료 checkpoint를 보존하고 독립 exec shard를 최대 2개로 재개했다. final source/protocol을 바꾸지 않고 처음 정한 fold/seed 순서로 CSV 본문을 바이트 병합했다. 실행 예외 기록은 `EXECUTION_FAILURES.json`, 각 output의 `FAILURE.json`, `SHARD_PLAN.json`, `SHARD_PROGRESS_*.json`에 있다. 누락된 32 bank는 없으며 원래 보존 6 bank의 hash를 병합 때 다시 검사했다.

메타데이터 표현 오류 한 건도 숨기지 않았다. frozen data constructor에서 상속된 `metadata.primary_metric=standardized_target_MSE` 문자열이 남아 있다. 실제 v10 평가는 `rows.csv`의 `objective=native_mae`, `native_unit=kW`와 source의 `abs(pred-y)` 계산을 따른다. `Wh_mae`도 물리 단위가 아닌 과거 내부 식별자다. `RESULTS_SCHEMA.json`에 수치와 잠긴 원본을 바꾸지 않는 해석 정정을 남겼다. MSE 결과를 MAE로 재명명하거나 변환한 것은 아니다.

## 8. 다음 판단

legacy를 유지한다. 새 eligibility는 해로운 prior가 현재 evidence를 압도하는 구조를 차단하는 구현상 방어장치로 남길 수 있지만, 이번 외부 데이터에서 추가 이득이나 확률적 안전성을 입증하지는 못했다. 정규화는 분리해야 하는 개념을 더 명확히 만들었지만 성능 개선 근거는 없다. 현재 bank의 작은 oracle 여지를 고려하면 다음 연구는 gate의 파라미터 반복 조정보다 새로운 예측 정보, direction 품질, 다른 가구·운영시점 검증에 초점을 두는 것이 타당하다. 모든 변경과 검증은 오프라인 연구 범위이며 실제 서비스 배포를 의미하지 않는다.

## 산출물과 정확한 재현 근거

기준 디렉터리는 `{HERE}`다. 코드와 protocol은 이 디렉터리에, frozen 의존 파일은 `DEPENDENCIES.json`에, 결과는 `results/`에, 실제 4-bank 재현은 `reproduction_subset/`에 있다. 주요 raw는 `rows.csv`, `state_rows.csv`, `gate_rows.csv`, `gate_curve.csv`, `diagnostics.csv`, `costs.csv`, `decisions.json`이다. primary 비교와 seed 단위 값은 `primary_comparisons.csv`, `macro_per_seed.csv`, `factorial_per_seed.csv`다. `KEY_FINDINGS.json`은 위 해석에 사용한 필터·분모·판단을 기계 판독 가능한 형태로 제공한다. 절차는 `REPRODUCE.md`에 있다.
'''
    (HERE / 'METHODS_RESULTS.md').write_text(report)
    reproduce = '''# MarketForge v10 재현

## 완료한 범위

새 UCI235 자료, 2개 고정 시간 fold, 16개 최종 seed의 32-bank 본실험을 완료했다. 실제 독립 재현은 사전 지정 4-bank이며, 전체 결과 집계와 6개 primary 대조 통계도 검증했다. 32-bank 전체 두 번째 학습은 실행하지 않았다. 고정 소스를 고치지 않고 실행 helper만 분리했다.

Python 환경은 NumPy, pandas, SciPy를 사용한다. 각 프로세스는 OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1이다. GPU/remote/browser 학습을 사용하지 않았다. Python/패키지 버전은 `ENVIRONMENT.json`에 있다.

## 결과를 다시 확인

프로젝트의 `v10/market` 디렉터리에서 실행한다. 아래 명령은 저장된 원자료와 이미 재실행한 4-bank checkpoint를 확인하며 모델을 새로 학습하지 않는다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B verify_subset.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B build_report.py
```

`verify_subset.py`는 28개 bank별 원자료/의사결정 파일의 바이트 일치, 전 192행 완전성, 선택의 chronology, kW 단위, state 기여 합, E1의 nonzero 적격성, 6개 대조의 paired-t/exact-sign/Holm 계산, 8개 invariant 검사를 수행한다. 잠긴 `verify_results.py`는 전체 재현용 초안이며 이번 실제 검증 범위는 `verify_subset.py`와 `VERIFICATION.json`을 따른다.

## 독립 4-bank 재학습

제공된 폴더 구조 전체를 새 작업 사본에 복사한다. 원본은 보존한다. 새 사본에서 기존 `reproduction_subset`을 `reproduction_subset_delivered`라는 이름으로 이동하여 결과를 보존한 뒤 다음 순서로 실행한다. 이미 존재하는 결과에 덮어쓰는 것과 독립 재학습을 혼동하지 않는다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --shard 0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --shard 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --shard 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B shard_run.py --replay --merge
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B verify_subset.py
```

별도 exec에서 독립 shard를 실행할 수 있으나 메모리 여유를 먼저 확인하고 최대 2개 프로세스를 권장한다. 완료된 bank는 그대로 건너뛰므로 중단 재개는 동일 명령으로 가능하다. helper는 과학적 함수, 설정, 소스 hash를 변경하지 않는다.

## 전체 32-bank 선택적 재현

기존 결과를 보존하면서 새로운 출력 디렉터리를 지정할 수 있다. 실제 제공된 검증은 위의 4-bank 범위다. 이 명령은 시간이 더 필요한 선택적 전체 재학습이다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B run.py --mode final --output "$PWD/full_reproduction_new"
```

새 `full_reproduction_new`는 미존재 디렉터리여야 한다. 새 lock을 만들지 않는다. 환경이나 직렬화 구현이 달라질 때 바이트 일치 여부와 수치 일치 여부를 구분한다. 원래 검증 환경의 4-bank 비교는 바이트 일치였다.

## 의존 자료와 해시

`DEPENDENCIES.json`에 실제 runtime Python import와 잠금 검사용 전체 경로가 분리되어 있다. runtime은 frozen v1/v2/v3/v4/v5/v8/v9의 market 관련 코드와 신규 v10 코드다. 현재 `sources()`는 lab의 모든 pre-v10 `.py`도 해시 확인하므로, runtime에 직접 import되지 않는 frozen 파일도 원래 상대 경로로 보존해야 잠금 검사가 통과한다. 이 파일들을 제거하거나 새 내용으로 대체하면 재현 계약을 만족하지 않는다.

필수 입력은 `external_data/SOURCE.json`, 원본 UCI235 ZIP, 10분 집계 CSV, `protocol.json`, frozen `v9/external_data/tetouan_power_consumption.csv`다. UCI235 ZIP과 CSV는 이 디렉터리에 한 벌만 있고, 다른 프로젝트에서는 공유 경로를 읽는다. 대형 원본 추출 text를 별도 복제하지 않았다. 훈련된 모델 파일은 필요 없으며 bank는 잠긴 seed와 데이터에서 다시 만든다.

ZIP SHA256: `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff`.

10분 CSV SHA256: `eebcbd155678da8d5e34c72526a40cb1862718dcf571301a36a973394864f1dd`.

원자료 공식 다운로드: https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip . 원자료 집계는 `prepare_data.py`의 스트리밍 파싱과 규칙을 따른다. 이미 제공된 hashed 파일을 재생성할 때는 별도 사본에서 확인한다.

## 실패와 메타데이터 정정

`EXECUTION_FAILURES.json`은 개발 중단, ProcessPool 오류, 강제 종료, 실행 병렬도 조정을 보존한다. 강제 종료의 정확한 원인은 미확정이다. 과학적 결론은 최소개선·유의성 미달이며 실행 예외와 구분한다. checkpoint를 보존하고 나머지 bank를 완료했으며 final policy를 바꾸지 않았다.

`RESULTS_SCHEMA.json`은 inherited metadata의 primary_metric 문자열을 해명한다. 실제 primary_loss는 native kW MAE다. 원래 metadata, 잠긴 소스, 수치 결과는 보존했다.
'''
    (HERE / 'REPRODUCE.md').write_text(reproduce)
    import platform, scipy
    write_json('ENVIRONMENT.json', dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
        cpu_only=True, threads_per_process=1, final_banks=32, reproduction_banks=4))
    print(json.dumps({'report_written': True, 'fixed_candidate_promoted': adoption['promote_fixed_candidate'],
                      'retained': 'legacy_gate', 'verification_completed': True}, ensure_ascii=False))


if __name__ == '__main__':
    main()
