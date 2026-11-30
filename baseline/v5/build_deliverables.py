"""Consolidate frozen v5 pilots into download artifacts; never preview files."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import t
from result_tables import TABLES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(relative):
    return pd.read_csv(HERE/relative, keep_default_na=False)


def table(records, columns=None):
    if isinstance(records, pd.DataFrame):
        columns = list(records.columns)
        records = records.to_dict('records')
    if not columns:
        columns = list(records[0])
    def render(value):
        if isinstance(value, (float, np.floating)):
            return f'{value:.6f}'
        return str(value).replace('|', '/')
    return '\n'.join(['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']+
                     ['| '+' | '.join(render(row[c]) for c in columns)+' |' for row in records])


def paired(label, relative, condition, candidate, control, metric, method='method'):
    frame = read(relative)
    for key, value in condition.items():
        frame = frame[frame[key] == value]
    a = frame[frame[method] == candidate].set_index('seed')
    b = frame[frame[method] == control].set_index('seed')
    assert len(a) == len(b) == 8 and a.index.is_unique and b.index.is_unique, label
    av, bv = pd.to_numeric(a[metric]), pd.to_numeric(b[metric])
    delta = (av-bv).sort_index()
    assert delta.notna().all(), label
    half = float(t.ppf(.975, 7)*delta.std(ddof=1)/np.sqrt(8))
    return dict(label=label, source_file=relative, condition=condition, candidate=candidate, control=control,
                metric=metric, candidate_mean=float(av.mean()), control_mean=float(bv.mean()),
                mean_difference=float(delta.mean()), relative_change_percent=float(100*(av.mean()/bv.mean()-1)),
                t95_lower=float(delta.mean()-half), t95_upper=float(delta.mean()+half),
                lower_loss_seeds=int((delta < -1e-12).sum()), n=8)


def key_findings():
    output = []
    for condition in ['ar1', 'seasonal']:
        output.append(paired(f'Device {condition} 시간 반응 이질성, 관측 예산0.2',
            'deviceguard/results/acquisition_per_seed.csv',
            dict(condition=condition, response_type='heterogeneous', budget_per_case=.2, price=0.),
            'sensitivity_forced', 'variance_forced', 'mse_mean', 'policy'))
    for control in ['public_selected', 'full_total_384']:
        output.append(paired(f'Device response shift, private exponential 대 {control}',
            'deviceguard/results/selection_per_seed.csv', dict(condition='response_shift', state_weights='aligned_equal'),
            'private_exponential', control, 'mse_mean'))
    for mechanism, control in [('strong_order', 'gray4_constrained'), ('strong_order', 'old_area_all_fit'), ('no_order', 'gray4_constrained')]:
        output.append(paired(f'Physical {mechanism}, B144 gray7 대 {control}', 'physical/results/per_seed.csv',
            dict(suite='structure', mechanism=mechanism, total_budget=144, cell='matched'),
            'gray7_constrained', control, 'response_mae_kwh'))
    for dataset, objective in [('synthetic', 'mse'), ('uci_appliances', 'Wh_mae')]:
        output.append(paired(f'Market {dataset} {objective}, paired auxiliary 선택', 'market_signal/results/market_rows.csv',
            dict(dataset=dataset, objective=objective), 'paired_aux__shrink_profile_oof', 'paired_aux__full_step_oof', 'primary_loss'))
    output.append(paired('Signal dependent, whole-tree 대 기존 history', 'market_signal/results/offline_rows.csv',
        dict(dgp='dependent', prior_mode='common', contract_source='independent_reserve'),
        'whole_tree_final', 'history_stagewise_all', 'final_log_loss'))
    for scenario in ['prior_shift', 'same_events_law_shift']:
        output.append(paired(f'Signal 정보 패널 {scenario}', 'market_signal/results/information_rows.csv',
            dict(operator='strong_control', law_samples_per_class=2048, pending_observations=2048, scenario=scenario),
            'joint_set_stable', 'mature_baseline', 'expected_log_loss'))
    for track, control in [('synthetic_nonnegative', 'score_joint_eta1p0'),
                           ('uci_energy_with_simulated_releases', 'score_joint_eta1p0'),
                           ('uci_energy_with_simulated_releases', 'fixed_support')]:
        output.append(paired(f'Twin {track}, gradient 대 {control}', 'twinresolve/results/per_seed.csv',
            dict(track=track, scenario='independent'), 'gradient_joint_eta1p0', control, 'mean_interval_score'))
    return output


def long_results(output):
    columns = ['project', 'experiment', 'dataset', 'scenario', 'seed', 'method', 'metric', 'value', 'unit',
               'condition_json', 'source_file', 'source_row']
    count = 0
    per_table = []
    with output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for spec in TABLES:
            frame = read(spec['path'])
            local_count = 0
            for index, row in frame.iterrows():
                conditions = {key: row[key].item() if isinstance(row[key], np.generic) else row[key] for key in spec['keys']}
                dataset = row[spec['dataset_column']] if 'dataset_column' in spec else spec['dataset']
                for metric, unit in spec['metrics'].items():
                    value = row[metric]
                    if value == '' or pd.isna(value):
                        continue
                    if isinstance(value, str) and value.lower() in ['true', 'false']:
                        value = int(value.lower() == 'true')
                    value = float(value)
                    if not math.isfinite(value):
                        raise ValueError(f'Nonfinite metric {spec["path"]}:{index+1}:{metric}')
                    if unit == 'market_primary':
                        actual_unit = 'Wh' if row['objective'] == 'Wh_mae' else 'model_target_squared'
                    elif unit == 'twin_energy':
                        actual_unit = 'Wh' if str(row['track']).startswith('uci_') else 'normalized_energy'
                    else:
                        actual_unit = unit
                    writer.writerow(dict(project=spec['project'], experiment=spec['experiment'], dataset=dataset,
                        scenario=row[spec['scenario']], seed=int(row['seed']), method=row[spec['method']], metric=metric,
                        value=repr(value), unit=actual_unit, condition_json=json.dumps(conditions, ensure_ascii=False, sort_keys=True),
                        source_file='v5/'+spec['path'], source_row=index+1))
                    local_count += 1
            per_table.append(dict(source_file=spec['path'], primary_rows=len(frame), metric_rows=local_count))
            count += local_count
    return count, per_table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    verified = json.loads((HERE/'VERIFICATION.json').read_text())
    assert verified['status'] == 'passed'
    findings = key_findings()
    (HERE/'KEY_FINDINGS.json').write_text(json.dumps(findings, ensure_ascii=False, indent=2)+'\n')
    result_path = dest/'energy_methods_v5_results.csv'
    metric_rows, by_table = long_results(result_path)
    findings_table = [dict(비교=f'E{i}: '+x['label'], 후보=x['candidate_mean'], 대조군=x['control_mean'],
                           변화율=f"{x['relative_change_percent']:+.3f}%",
                           차이구간=f"[{x['t95_lower']:.6f}, {x['t95_upper']:.6f}]", 개선seed=f"{x['lower_loss_seeds']}/8")
                      for i, x in enumerate(findings, 1)]
    report = '''# 에너지 알고리즘·방법론 v5 개발 및 초기 실험 보고서

기준일: 2026-11-24. 대상은 에너지 방법론 프로젝트 DeviceGuard, MarketForge-QTR, SignalForge-QX, Physical, TwinResolve다.

## 1. 이번 버전의 결론

앞서 분석한 구조적·통계적 개선 방향을 다섯 프로젝트에 구현하고, 새로운 난수 seed의 초기 비교 실험을 완료했다. v5에서 가장 뚜렷하게 확인된 성능 개선은 시간별 반응이 달라지는 조건에서 예측 민감도에 따라 관측을 배분한 DeviceGuard와, 강한 충·방전 순서 효과에서 SOC와 교차항을 추가한 Physical이었다. 두 경우 모두 효과가 나타나는 조건이 제한적이며 가장 강한 단순 비교군을 모든 조건에서 넘지는 못했다.

MarketForge의 shrink 후 후보 선택, SignalForge의 전체 tree 혼합, TwinResolve의 실제 혼합 gradient는 목적함수와 논리적 계약을 더 정확하게 만들었다. 그러나 논리적 개선만으로 유한 표본 예측 성능이 자동으로 좋아지지는 않았다. 새로운 기능은 비교 가능한 연구 후보로 남겼고, 기존의 좋은 방법을 덮어쓰지 않았다.

통계적으로 중요한 새 결과는 보수적 선택이 작동하는 범위를 분명히 한 것이다. Device의 bounded-loss certificate는 현재 표본 예산에서 전부 full로 복귀했다. Signal의 joint-set gate도 기본 지연 스트림에서 전부 적응을 보류했다. 충분한 정보가 주어진 별도 Signal 패널에서는 prior shift를 교정했지만, 관측만으로 구별할 수 없는 conditional-law shift에서는 같은 선택이 해로웠다. 채택을 하지 않았다는 사실과 confidence set의 가정이 유효하다는 사실은 별개다.

## 2. 구현 상태

| 프로젝트 | 이번에 구현하고 실행한 변경 | 유지한 강한 대조군 | 남겨 둔 범위 |
| --- | --- | --- | --- |
| DeviceGuard | 독립 가구 private grid 선택, 표본+DP 오차 상한, state-weight 대조, predictor별 민감도, 관측하지 않기와 가격, signed utility | 같은 full 출력, full256/full384, residual, public selector, variance 구매 | 연속 moment 선택, curvature probe, shift를 식별하는 sentinel 설계 |
| MarketForge-QTR | shrink-profile OOF 선택, 방향 정규화, 최종 mixture로 checkpoint 선택, 완전 순열 auxiliary 초기화 | 동일 후보의 full-step OOF, noaux, shuffled, 강한 ridge/기존 anchor | 일반적인 uniform native-loss risk gate, 추가 외부 데이터 |
| SignalForge-QX | 전체 joint-tree 혼합, 최종 stage loss 정렬, LP joint set, baseline-relative worst-loss gate, 정보량 패널 | independence/global/history, matured baseline, spectral adaptation | 임의 law drift를 다루는 보장, 새로운 식별 관측, delayed Bayesian baseline |
| Physical | 초기 SOC 항과 CD 교차항, vertex 효율 제약, 독립 fit의 1·2차원 repair certificate, trace 관측 배분 | old area, gray4, constrained/unconstrained, all-fit/split | shifted target에 유효한 certification, 실제 배터리 검증 |
| TwinResolve | 실제 발행 mixture gradient, two-tail hint, signed idempotent ledger, objective×feedback 대조 | 같은 expert pool·posterior의 score learner, matured-only, fixed, uniform | direct-tail 학습, 비선형 outer calibration, 새로운 regret/coverage 정리 |

"남겨 둔 범위"는 실행하거나 입증했다고 주장하지 않는 항목이다. 실제 구현과 실험은 각 프로젝트의 source/protocol lock 및 아래 상세 기록에서 확인할 수 있다.

## 3. 핵심 비교 수치

각 행은 동일 seed의 후보−대조군 차이를 계산한다. 음수 변화율은 해당 오차가 낮아졌다는 뜻이다. 기술적 t95 구간은 독립 seed 8개에 대한 것으로, 여러 조건을 함께 조사한 효과를 보정한 확증적 검정이 아니다. 행 사이의 단위와 데이터가 다르므로 숫자를 프로젝트 간 순위로 합산하지 않는다.

'''
    report += table(findings_table)
    report += '''

E1~E4는 standardized target MSE, E5~E7은 kWh MAE, E8은 model-target MSE, E9는 Wh MAE, E10~E12는 nat log loss다. E13은 normalized energy interval score, E14~E15는 Wh interval score다. E1~E2는 price0에서 같은 실제 지출의 forced 정책만 비교했다. 여러 price에 반복 기록된 동일 강제 구매 결과를 독립 표본으로 세지 않았다.

각 비교의 전체 filter, candidate, control, 정확한 수치와 source_file은 v5/KEY_FINDINGS.json에 있다. 통합 CSV의 source_row는 header를 제외한 1-based 데이터 행 번호다.

## 4. 프로젝트별 판단

### DeviceGuard

Weather 반응계수가 calendar에 따라 달라지는 조건에서는 variance reduction에 fitted sensitivity의 제곱을 반영하는 변화가 도움이 됐다. 구현은 모든 가구에 동일한 0.65×sin(calendar)×weather 항을 더하며, fitted sensitivity는 calendar와 stale 상태에 따라 달라진다. 가구별 weather coefficient를 별도로 생성한 실험은 아니다. 예산이 작을수록 관측 순위가 중요해 seasonal heterogeneous 예산0.2에서는 약 8.47% 개선했다. 시간 반응이 동질적인 조건에서는 추정된 민감도 차이를 이용할 안정적인 이득을 확인하지 못했다. 채널 regime이 바뀌면 새 순위와 signed calibration 모두 실패할 수 있다.

Private exponential 선택은 response shift에서 잘못된 public shrink를 크게 완화했지만 full384보다 좋아지지는 않았다. 검증 가구를 떼어 두는 기회비용과 선택 잡음이 있다. full384는 단순히 같은 계산량의 비교군이 아니다. 동일 160 steps에서 q=.125일 때 기대 household-gradient 계산은 full384가 7680, split256이 5120이다. 추가 128가구는 operational-age 관측이어서 학습 자료의 분포 구성도 달라진다.

Gaussian certificate는 capped squared loss cap2에 대한 표본 반경0.563204와 DP 반경0.085422를 모두 적용했고 64개 비교에서 채택0이었다. 이 결과는 bounded risk를 raw MSE로 바꾸어 인증했다는 뜻도, validation 이후의 새로운 shift에 안전하다는 뜻도 아니다. 명목 단일 대안 pipeline epsilon은5.224781959, delta1e−6이며 모든 명목 학습/selector arm의 공개를 단일 epsilon으로 취급하지 않는다. 공개 난수와 raw diagnostics가 들어 있는 본 실험 패키지는 실제 개인정보 보호 release가 아니다.

No-query와 가격을 넣어 지출과 MSE 사이의 실제 tradeoff를 만들었다. 다만 signed utility를 얻는 공개 calibration 관측 비용은 cohort당 약9.2만 units다. 이 자료가 필요 없는 none/variance/sensitivity 정책의 운영 비용과 동일하게 취급하면 안 된다. 배치 목적함수와 첫 배치 전체 비용을 별도 표로 남겼고 임의 amortization은 가정하지 않았다.

### MarketForge-QTR

기존은 full-step 후보 위험으로 방향을 고른 뒤 선택된 방향만 축소했다. v5는 각 후보의 시간 순서 OOF shrink 성능으로 방향을 고르고, 별도 마지막 gate에서 최종 gamma를 정한다. 같은 평가 origin의 full_step_oof와 방향 RMS 정규화가 원인을 분해하는 비교군이다. 기존 moment_gamma의 보수적 형태는 유지했으며 새로운 통계 정리로 이름만 바꾸지 않았다.

실제 후보군에서는 작은 합성 평균 개선의 구간이0을 포함했고 UCI paired auxiliary도 개선하지 못했다. UCI Wh의 absolute 후보는 gamma0으로 꺼져 baseline과 같았다. 큰 correction을 축소한 뒤 좋을 수 있다는 논리적 반례를 해결한 것과, 주어진 후보에 그런 유용한 correction이 존재한다는 것은 다른 문제다. 후보 자체의 추가 정보와 모델 적합성이 남은 병목이다.

NN-ridge 최종 mixture를 기준으로 checkpoint를 고른 별도 anchor도 합성 평균은 낮췄지만 UCI에서 악화했고 확실한 전반 이득이 없었다. Auxiliary label 순열은 초기화까지 적용했다. noaux에서도 실행한 unused auxiliary-head initializer가 있으므로 label 접근과 선형 solve 비용을0으로 기재하지 않았다. 상세 cost 표에서 continuation loss에 사용한 label 수와 실제 초기화 접근을 구분한다.

### SignalForge-QX

Offline은 공통 root prior와 event contract를 가진 완성된 joint tree를 convex 혼합한다. 따라서 발행 tree의 확률 정합성이 보존된다. 최종 leaf loss를 직접 고려하는 history 탐색도 구현했다. 하지만 final-history의 leaf 후보 평가는180회에서2700회로 늘었고, 전체-tree 가중치를 독립적으로 고르려면 history build labels가640에서320으로 줄었다. 같은 자유도라도 계산·표본 비용은 같지 않다.

Dependent 조건의 기존 history는 좋은 부분으로 보존해야 한다. 새 전체-tree final 혼합이 기존 all-label history보다 나쁜 조건을 그대로 기록했다. 최대 coherence 오차 약1e−11은 정합성의 검증이지 정확도의 개선 증거가 아니다.

Online에서는 matrix inverse로 prior 하나를 강제로 정하지 않고 joint Q의 가능한 집합을 유지했다. baseline 대비 worst expected log-loss difference가 음수일 때만 전체 joint를 혼합한다. 기본 스트림에서는 pending 원시 관측이 평균4.931건이었고 prior interval의 평균 폭이1이었다. 두 gate 모두3840번의 검사에서 채택0, 빈 집합0으로 matured baseline을 유지했다.

Law-stable confidence set이 current truth를 포함한다는 해석에는 조건부 law의 안정성과 현재 pending cohort의 local prior 조건이 필요하다. 실제 law-shift 조건은 shift 후 current truth가 set 밖에 있었다. 보류했다는 이유로 이 가정 위반이 사라지지 않는다. Law-agnostic 방법도 event histogram의 local 동질성 가정은 남는다.

별도 strong-operator 패널은 balanced historical labels8192개와 pending events2048개를 제공했을 때 prior shift에서 약9.15% 개선했다. 그러나 같은 관측 분포의 law shift에서는 동일한 선택으로 약5.08% 악화했다. 과거 prior p0는 알려진 contract로 준 통제 실험이고, balanced strata를 실제 현장에서 모으는 비용과 p0 추정 비용을 추가로 해결해야 한다. 이 패널을 기본 online의 실증 성능으로 옮겨 적지 않았다.

### Physical

초기 SOC interaction C(s0−0.5), D(s0−0.5), charge-discharge CD/10를 순서대로 추가했다. 기존 finite anchor에서 모두0이 되는 방향이어서 이전 anchor equality를 보존했다. Gray7은 강한 순서 효과 B144에서 gray4보다 약12.52% 낮은 MAE를 보였지만 old_area와 차이가 확정되지 않았고 no-order에서는 약34.75% 악화했다. 필요한 표현력을 늘리는 것과 적은 자료에서 안정적으로 추정하는 것이 서로 다른 문제임을 보여 준다.

Independent fit으로 repair direction을 먼저 정하고, 별도의12개 source-menu에 반복 관측을 배분해 1·2차원 moment bound를 구성했다. 360개 correlated condition-method-seed 기록에서 채택41, 실제 menu에서 해로운 채택0이었다. 이 수치만으로 명목 확률 보장을 실증했다고 말하지 않는다. 알려진 독립 Gaussian pair noise와 고정 menu, 사전 배분에 조건부인 주장이다.

2차원 trace 방법의 joint ellipsoid 포함은69/72이며 선택된 방향의 scalar upper bound 충족72/72와 구분했다. 전자는 후자의 충분조건이고 선택λ=0에서는 scalar bound가 정확히0일 수 있다. 실제 direction2의 고유값 비율은 최소0.002656으로 numerical rank cutoff보다 충분히 커서 실행에서 방향을 잘라 버린 사례는 없었다.

Source에서 개선해도 hot/degraded target에 자동으로 이전되지 않았다. Weak, B144의 temperature+degradation 조건에서는 gray7 약0.09845 kWh, frozen 약0.02586 kWh로 차이가 크다. 또한 inherited .8kW anchor는9.464kWh로 operating 상한9를 넘는 기존 anchor이며 보존만 했을 뿐 안전하다고 바꾸어 설명하지 않았다.

### TwinResolve

실제 발행한 endpoint mixture의 convex interval score를 가중치에 대해 미분하고, 그 시점의 w/L/U를 고정해 지연 feedback을 교체했다. Hint는 동일한 기존 posterior에서 두 tail probability를 구해 계산한다. gradient는 signed 값이므로 nonnegative score ledger와 구분했다. 과거 발행 gradient를 나중의 weight로 다시 계산하지 않고, 비선형 outer calibration도 이번 주 비교에서 추가하지 않았다.

eta1의15개 트랙·조건에서 기존 score_joint 대비 차이 구간이 개선 방향인 경우6개, 악화 방향5개,0을 포함한 경우4개였다. UCI의 다섯 조건은 모두 악화 방향이었다. Nonnegative independent의 작은 개선도 uniform보다 낫다고 결론 내릴 근거는 없었다. 실제 목적함수와 학습 신호를 맞추는 변경은 정확하지만, 기존 score 경로를 무조건 대체할 근거는 아니다.

사후 첫 seed 진단에서 두 update가 달라지는 기하를 확인했다. Y가 모든 expert 구간 안에 있거나 모든 lower 아래 또는 모든 upper 위에 있으면 gradient와 expert score vector는 simplex에서 무의미한 공통 component만 다르다. UCI independent에서는 약91.73%의 최종 관측이 이 영역에 들어갔다. Expected hint는 다른 Y의 가능성도 적분하므로 이 비율을 성능 차이의 완전한 인과 설명으로 쓰지는 않았다.

## 5. 통계와 비교의 공통 원칙

1. 비교별 반복 단위는 seed8개다. 같은 seed의 방법, price, budget, prior contract와 여러 metric은 독립 반복이 아니다.
2. UCI target은 하나의 재사용된 집 시계열이다. Market과 Twin의 seed는 새로운 건물·계측 시기 또는 실제 publication vintage가 아니다. Synthetic의 seed는 새 target 생성까지 포함한다.
3. 같은 가구 수, 같은 epsilon, 같은 계산량, 같은 관측비용은 서로 다른 조건이다. 충족한 축만 주장하고 나머지 비용은 별도 기록한다.
4. Capped loss 인증, finite source-menu 인증, law-stable confidence set, 실제 interval score 학습은 서로 다른 estimand와 가정을 가진다. 하나의 성공을 다른 프로젝트의 안전성 보장으로 이전하지 않는다.
5. 성능이 나쁜 조건과 채택0 결과도 보존했다. 최종 seed를 본 뒤 방향, eta, threshold 또는 source lock을 다시 조정하지 않았다.
6. 최초 개발 오류와 최종 문서 정정은 별도 기록했다. 원문과 수정본을 함께 두어 어떤 근거로 바뀌었는지 확인할 수 있다.

## 6. 선행연구와 참신성의 범위

이번 버전은 알려진 구성 요소를 새 원리라고 주장하지 않는다. Private selection은 Dwork/Roth, RDP는 Mironov, 공개 subspace 활용은 Kairouz 등의 선행연구가 있다. Active feature acquisition은 [ACO, ICML2024](https://proceedings.mlr.press/v235/valancius24a.html)와 비용·정보 관점에서 가깝다. v5가 해당 알고리즘을 그대로 재현하거나 그 정리를 상속한 것은 아니다.

Auxiliary branch의 validation과 merging은 [ForkMerge, NeurIPS2023](https://proceedings.nips.cc/paper_files/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html)에 선행한다. Log-loss mixture도 [Soft-Bayes](https://proceedings.mlr.press/v76/orseau17a.html) 등에서 다룬다. Signal의 직접 constraint와 LP region은 [Li, Han, Ma, arXiv2609.14802](https://arxiv.org/abs/2609.14802)와 매우 가깝다. 이 자료는 primary search abstract만 확보했으며 full algorithm의 세부 동일성은 확인하지 못했다. LP 자체의 최초성은 주장하지 않는다.

Physical의 risk-based 채택은 [Learn then Test](https://arxiv.org/abs/2110.01052), [Adaptive Learn-then-Test](https://proceedings.mlr.press/v267/zecchin25a.html)와 연결된다. 현재 구현은 독립 Gaussian noise가 알려진 좁은 finite-menu 문제이며 이들의 일반 framework를 재현한 것은 아니다. Shift에 대한 별도 가정은 [High Probability Risk Control Under Covariate Shift](https://proceedings.mlr.press/v266/almeida25a.html)에서도 중요한 부분이다.

Interval aggregation의 gradient trick은 [AgACI, ICML2022](https://proceedings.mlr.press/v162/zaffran22a.html)에 이미 있다. Missing gradient 합에 대한 hint는 [Online Learning with Optimism and Delay, ICML2021](https://proceedings.mlr.press/v139/flaspohler21a.html)에 선행한다. Twin의 이번 차별화는 같은 전문가·정보에서 발행 시점의 실제 혼합 gradient를 고정하고 수정 관측과 원장 교체를 맞춘 구현 및 원인 분해다. 새로운 regret 또는 coverage 정리를 완성한 것으로 표현하지 않는다.

연구 기여 후보는 각 구성 요소의 이름보다 조건을 함께 해결하는 데 있다. Device는 privacy 예산과 관측 의사결정의 실제 효용, Physical은 anchor를 유지하는 표현력과 적은 관측의 방향 인증, Signal은 delayed observation에서의 식별 불가능성과 기권, Twin은 발행 결정과 revised feedback의 일관된 objective를 묶는 방향이다. 현재 결과는 이 기여를 정리 수준으로 완성한 것이 아니라 유효 범위와 실패 조건을 좁힌 단계다.

## 7. 검증과 재현

'''
    report += f"기존 파일 {verified['preserved_parent_files']:,}개의 SHA-256이 작업 시작 시 snapshot과 같다. 통합 진입점에서 검사 {verified['total_invariant_tests']}개가 통과했다. 별도 프로세스의 전체 실행에서 CSV {verified['csv_reproduction_count']}개가 원 실행과 byte 단위로 일치했다.\n\n"
    report += f"핵심 method-condition-seed 행은 {verified['total_primary_rows']:,}개이며, 통합 CSV는 그중 명시한 metric {metric_rows:,}행이다. 행 수가 독립 표본 수를 뜻하지 않는다. raw trace, 관측 원장, 가구별 평가, DP·source lock과 최초 오류 기록은 코드 압축본에 있다.\n\n"
    report += table([dict(프로젝트=x['project'], 실험=x['experiment'], 원시행=x['rows']) for x in verified['primary_table_rows']])
    report += '''

검사는 수식의 finite difference, 시간적 누수, 분할·민감도·예산, 발행 불변성, 확률 정합성, anchor equality, 제약 효율, 교체 원장 및 재실행 동일성을 다룬다. 실제 가구, 실물 배터리, 배포 privacy release 또는 일반 성능을 검증한 것으로 확대하지 않는다.

재실행 예:

```bash
python -B energy_method_lab/v5/run_all.py --output /absolute/new/v5_reproduction
python -B energy_method_lab/v5/verify_v5.py --reproduction-root /absolute/new/v5_reproduction
```

새 출력 경로가 필요하다. CPU/BLAS thread1을 사용한다. 제공한 전체 디렉터리 구조와 requirements.txt의 기존 의존 버전을 유지한다. 결과 파일을 자동으로 여는 동작은 없다. Twin의 factorial_interaction은 frozen per-seed 결과의 결정적 후처리다.

Data attribution: Candanedo (2017), [Appliances Energy Prediction, UCI](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction), DOI10.24432/C5VC8G, CC BY4.0. 원본 19,735행 및 데이터 가공·시간대·관측 vintage 한계는 함께 보존한 data/README.md와 source_manifest.json에 기록했다.

## 8. 상세 방법과 결과

아래에는 각 프로젝트의 완전한 상세 설명을 포함한다. 모든 reference URL, 수식, 비교표, 실패와 미실행 항목은 각 절의 맥락을 따른다.

'''
    for label, folder in [('DeviceGuard', 'deviceguard'), ('MarketForge와 SignalForge', 'market_signal'),
                           ('Physical', 'physical'), ('TwinResolve', 'twinresolve')]:
        report += f'\n\n# 상세: {label}\n\n'+(HERE/folder/'METHODS_RESULTS.md').read_text()
    report_path = dest/'energy_methods_v5_report_ko.md'
    report_path.write_text(report)
    review = '''# v5 통합 검토 및 최초본 보존 기록

## 통합 절차

작업 시작 전에 v1-v4와 기존 데이터·기록의 hash snapshot을 만들고, v5를 별도 디렉터리에 구현했다. 각 담당 작업은 개발 seed를 사용해 오류를 수정한 뒤 최종 source/protocol을 고정했다. 최종 seed의 성능을 본 뒤 알고리즘이나 threshold를 다시 고르지 않았다. 원시 결과와 재현 출력은 별도로 만들었다.

Root는 모든 기존 파일, 각 source lock, primary grain의 유일성, seed 수, null DGP 보존, 검사 로그와 각 재현 CSV의 hash를 다시 확인했다. Root가 집계한 KEY_FINDINGS는 후보와 대조군의 seed를 맞추어 원시 CSV에서 다시 계산했다. 여러 price에 반복 기록된 forced policy를 중복 표본으로 쓰지 않았다.

Device 담당은 Twin의 actual-gradient 부호, 발행 동결과 signed replacement를 검토했다. Physical 담당은 Device의 민감도·Hoeffding·Gaussian 반경·no-query 접근, Signal LP 제약·joint mixing·기권 논리를 검토했다. Root는 Market OOF/gate 분리, 전체-tree 혼합, Physical vertex 제약과 moment 인증을 검토했다. 발견한 비용·가정 제한은 보고서에 반영했다.

## 중요한 한정과 정정

Device는 최종 실행 전 add/remove 인접성에서 고정 public denominator를 유지하도록 수정했다. Physical은 SLSQP의 objective scale을 수치적으로 조정했다. Twin은 v4 test adapter의 단수 eta 누락, support 경계의 roundoff 처리를 개발 단계에서 수정했다. Signal의 최종 성능 실험 소스는 잠금 후 변경하지 않았다.

Twin 최초 설명의 동일 target sequence 문구는 UCI에만 해당한다. Synthetic은 seed별 target도 다시 생성한다. 이를 정정하고 최초 보고서와 생성기를 보존했다. Physical은 numerical rank와 exact-rank certificate의 차이를 문서에 보완하고 최초 설명을 보존했다. Device의 inherited unused acquisition metadata는 source를 변경하지 않고 README에서 v5 적용 범위를 명확히 했다.

이 보고서는 무조건 성공하는 새로운 알고리즘을 선언하지 않는다. 개선 조건, 성능이 나쁜 조건, 표본·계측·계산 비용, 보장 가정과 미실행 항목을 함께 제공한다.

## 통합 보고서 최초본과 최종 정정

최초 통합 보고서는 Device heterogeneous를 "이질적인 가구", "이질 가구", "weather 민감도가 실제로 가구마다 다른 조건"으로 표현했다. Device 담당의 최종 교차 검토에서 이 표현이 DGP와 다름을 확인했다. 실제 구현은 모든 가구에 공통으로 0.65×sin(calendar)×weather 항을 더하며 시간에 따른 반응 차이를 만든다. fitted sensitivity는 calendar와 stale 상태에 따라 달라진다. 최종 보고서와 E1/E2 표시 label은 "시간 반응 이질성"으로 고쳤다. 실험 소스, 원시 결과, 수치와 source lock은 바꾸지 않았다.

최초 답변 전체는 코드 압축본의 energy_method_lab/v5/audit_archive/energy_methods_v5_report_ko.initial.md에 보존했다. 당시 생성기와 KEY_FINDINGS도 같은 폴더에 있다. 사용자가 원문과 정정본을 모두 확인할 수 있도록 최초본을 제거하지 않았다. Market/Signal 담당의 최종 executive 수치·가정 검토에서는 구체적인 추가 결함이 발견되지 않았다.

'''
    for label, folder in [('DeviceGuard', 'deviceguard'), ('MarketForge와 SignalForge', 'market_signal'),
                           ('Physical', 'physical'), ('TwinResolve', 'twinresolve')]:
        review += f'\n\n# {label} 원 검토 기록\n\n'+(HERE/folder/'REVIEW_LOG.md').read_text()
    review += '\n\n# 검증 요약\n\n```json\n'+json.dumps(verified, ensure_ascii=False, indent=2)+'\n```\n'
    review_path = dest/'energy_methods_v5_review_log_ko.md'
    review_path.write_text(review)
    initial_path = dest/'energy_methods_v5_report_ko_initial.md'
    initial_path.write_bytes((HERE/'audit_archive/energy_methods_v5_report_ko.initial.md').read_bytes())
    metadata = dict(metric_rows=metric_rows, primary_tables=by_table, empty_values='not applicable, omitted from long metrics',
                    literal_null='Signal null is a real DGP name, not missing', source_row='1-based data row, excluding header',
                    references='Per-project METHODS_RESULTS and references.json; sources checked 2026-11-24')
    (HERE/'RESULTS_DICTIONARY.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    paths = [p for p in sorted(ROOT.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    manifest = '\n'.join(f'{digest(p)}  {p.relative_to(ROOT)}' for p in paths if p != HERE/'MANIFEST.sha256')+'\n'
    (HERE/'MANIFEST.sha256').write_text(manifest)
    code_path = dest/'energy_methods_v5_code_results.zip'
    with zipfile.ZipFile(code_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(ROOT.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                z.write(path, 'energy_method_lab/'+str(path.relative_to(ROOT)))
        for path in [report_path, result_path, review_path, initial_path]:
            z.write(path, 'deliverables/'+path.name)
    output_files = [report_path, code_path, result_path, review_path, initial_path]
    delivery = dict(files=[dict(filename=p.name, local_path=str(p), bytes=p.stat().st_size, sha256=digest(p)) for p in output_files],
                    verification=verified, metric_rows=metric_rows)
    (dest/'energy_methods_v5_delivery_manifest.json').write_text(json.dumps(delivery, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(metric_rows=metric_rows, files=[dict(filename=p.name, bytes=p.stat().st_size) for p in output_files])), flush=True)


if __name__ == '__main__':
    main()
