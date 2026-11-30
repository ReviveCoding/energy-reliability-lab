"""Build project documentation and tidy result tables from executed snapshots."""
from pathlib import Path
import csv
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent


def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |']
    out.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    return '\n'.join(out)


def main():
    market = pd.read_csv(ROOT/'market_signal/results/market_rows.csv')
    signal = pd.read_csv(ROOT/'market_signal/results/signal_rows.csv')
    physical = pd.read_csv(ROOT/'physical_twin/results/physical_per_seed.csv')
    twin = pd.read_csv(ROOT/'physical_twin/results/twin_per_seed.csv')
    device = pd.read_csv(ROOT/'deviceguard/results/all_runs.csv')
    refs = json.loads((ROOT/'references.json').read_text())['sources']
    mg = market.groupby(['dataset','method']).mean(numeric_only=True)
    sg = signal.groupby(['scenario','method']).mean(numeric_only=True)
    pg = physical.groupby(['scenario','budget','selector']).mean(numeric_only=True)
    tg = twin.groupby(['track','scenario','method']).mean(numeric_only=True)
    dg = device.groupby(['scenario','method']).mean(numeric_only=True)

    m_rows = []
    for method, name in [('previous_hour_persistence','직전 1시간 지속값'),('forecast_only_K','보조 과제 없음 80회'),
                         ('fixed_AB_K','A와 B 고정 조합'),('mean_path_selector_K','평균 경로 선택'),
                         ('guarded_path_selector_K','경로 제약 선택'),('one_step_guard_then_K','1회 평가 후 80회 학습'),
                         ('forecast_only_4K','보조 과제 없음 320회'),('ridge','Ridge')]:
        row = mg.loc[('uci_appliances',method)]
        m_rows.append([name,f'{row.weighted_mse:.6f}',f'{row.worst_path_mse:.6f}',f'{row.weighted_mae_Wh:.3f}'])
    s_rows = []
    for scenario, sc in [('matched','일치 조건'),('biased_prior','잘못된 초기 분포'),('biased_release_law','잘못된 발표 확률')]:
        methods = [('raw_independent_heads','독립 예측'),('projected_heads','KL 사영')]
        if scenario == 'matched': methods.append(('coherent_joint_histogram','정합적인 결합 빈도 모형'))
        for method, name in methods:
            row=sg.loc[(scenario,method)]
            s_rows.append([sc,name,f'{row.log_score:.6f}',f'{row.brier:.6f}',f'{row.ordered_crps:.6f}'])
    p_rows = []
    for scenario, sc in [('same_simulator','동일 시뮬레이터'),('hot_degraded_simulator','고온과 효율 저하')]:
        for method, name in [('frozen_base','수정 전 모형'),('uniform','무작위 선택'),
                             ('full_feature_information','전체 특성 정보 선택'),('editable_feature_information','수정 가능 특성 정보 선택')]:
            row=pg.loc[(scenario,0 if method=='frozen_base' else 32,method)]
            p_rows.append([sc,name,f'{row.response_mae_kwh:.6f}',f'{100*row.raw_operating_band_violation_rate:.4f}%'])
    t_rows = []
    for track, label in [('synthetic_dynamics','합성 동역학'),('uci_energy_with_simulated_releases','실측 목표와 모의 발표')]:
        for method, name in [('fixed_calibration','고정 보정'),('wait_maturity','최종값 대기'),
                             ('first_release_as_truth','첫 발표를 진실값으로 사용'),
                             ('optimistic_without_replacement','이전 추정치를 차감하지 않음'),('replacement','수정 위험을 교체')]:
            row=tg.loc[(track,'learned_risk',method)]
            t_rows.append([label,name,f'{100*row.coverage:.3f}%',f'{row.mean_width:.3f}',f'{row.mean_interval_score:.3f}'])
    d_rows = []
    for method, name in [('public_initial','공개 데이터 초기 모형'),('public_refit_all','공개 데이터 전체 재적합'),
                         ('nonprivate','비공개성 제약 없는 추가 학습'),('identity','등방 기하'),
                         ('isotropic_public_tuned','공개 데이터로 반경 조정'),('gradient_variance','공개 기울기 분산 기하'),
                         ('normal_output','정상 상태 목적함수'),('mean_output','평균 상태 목적함수'),
                         ('worst_output','최악 상태 목적함수'),('noise_only','잡음 항만 최소화')]:
        a,b=dg.loc[('matched',method)],dg.loc[('cohort_shift',method)]
        d_rows.append([name,f'{a.mse_worst:.6f}',f'{b.mse_worst:.6f}',f'{b.household_p95_worst_mse:.6f}'])

    body = r'''# 에너지 연구 후보 구현과 초기 실험 결과

작성일 2026년 11월 24일

## 1. 결과와 연구 판단

MarketForge-QTR, SignalForge-QX, Physical-Causal Interpretability, TwinResolve, DeviceGuard의 다섯 후보를 CPU에서 실행하는 코드로 구현했다. 가까운 선행연구와 비교하고, 고정한 설정으로 초기 실험을 수행했으며, 별도 폴더의 재실행에서 다섯 결과표의 수치가 재현되는 것을 확인했다.

이번 결과는 후보의 핵심 연산과 제한된 실험 조건에 대한 증거다. 기존 프로젝트의 Transformer 전체, 다섯 에너지 영역을 통합한 foundation model, 실제 가구를 대상으로 하는 private training 배포까지 구현한 결과는 아니다. 현재 작업 공간에는 그 전체 코드와 데이터가 제공되어 있지 않아, 후보를 검증할 수 있는 독립적인 연구 패키지를 만들었다.

| 프로젝트 | 확인한 성질과 결과 | 현재 판단 |
| --- | --- | --- |
| MarketForge | 여러 학습 분기를 실제로 실행하고 전달 경로별 개발 손실로 선택했다. UCI에서 같은 길이의 기본 학습보다 소폭 개선됐다. | 추가 학습 및 ridge보다 낮은 성능이다. 경로 제약의 추가 가치가 입증되지 않았다. |
| SignalForge | 순차 예측의 주변확률 정합성을 수치 정밀도 내에서 유지했다. 합성 일치 조건에서 log score와 순서형 점수가 개선됐다. | 후속 검증 가치가 있다. 잘못된 초기 분포와 발표 확률에서는 정확도가 크게 악화된다. |
| Physical | 보호한 출력이 보존됐다. 동일 시뮬레이터에서 무작위 실험 선택보다 적은 오차를 얻었다. | 기존 전체 특성 실험 설계에 대한 추가 이득이 불분명하다. 고온과 효율 저하 조건에서 크게 악화됐다. |
| TwinResolve | 같은 예측의 수정 위험을 교체하는 합산식과 미도착 피드백 항등식이 맞았다. 최종값 대기보다 일부 interval score가 개선됐다. | 발표 수정 처리 후보로 유지한다. 실측 목표 실험에서는 고정 보정이 더 좋은 점수를 보였다. |
| DeviceGuard | 전체 가구 clipping과 동일한 형식적 privacy budget을 구현했다. 공개 자료의 업데이트 왜곡 목적함수가 감소했다. | 최종 예측 우위는 확인되지 않았다. 한 단계 목적함수를 줄이는 것이 학습 성능을 높인다는 가설이 지지되지 않았다. |

성공한 성질과 실패한 성능 가설을 함께 기록했다. 실제 측정 자료를 사용하는 두 실험도 발표 지연, 소실, 수정 이력은 인위적으로 부여한 것이다. 현재 결과만으로 실제 운영 데이터의 발표 이력을 재현했다고 주장할 수 없다.

## 2. 데이터와 평가 범위

### 2.1 실측 에너지 자료

UCI Appliances Energy Prediction 자료는 한 주택의 10분 단위 관측 19,735개를 제공한다. Appliances 변수의 단위는 Wh이며, 본 실험은 연속한 여섯 관측을 더해 다음 한 시간의 사용 에너지를 목표로 삼았다. 데이터 기간은 2016-01-11 17:00부터 2016-05-27 18:00까지다. 원본 시각에 시간대가 명시되지 않아 UTC로 임의 변환하지 않았다. 자료는 CC BY 4.0으로 배포된다. [R15]

공항 기상 변수는 원본에서 시간 단위 자료를 보간한 값이고 발표 이력이 없다. 이번 과거 예측 입력에서 공항 기상, 임의 변수 rv1과 rv2, 미래 관측을 제외했다. 과거 에너지, 조명, 실내 온습도와 사전에 알려진 달력을 사용했다. 센서 관측은 해당 기록 구간이 끝난 뒤 사용할 수 있다고 가정하고, 입력은 예측 원점보다 앞선 기록에서 끝나도록 만들었다.

| 항목 | MarketForge 실측 실험 | TwinResolve 실측 실험 |
| --- | --- | --- |
| 예측 목표 | 다음 1시간 에너지 합계 | 다음 1시간 에너지 합계 |
| 원점 간격 | 10분 | 1시간 |
| 학습 원점 수 | 11,692 | 1,632 |
| 개발 또는 보정 원점 수 | 3,942 | 629 |
| 최종 시험 원점 수 | 3,942 | 980 |
| 시험 시작 | 2016-04-30 08:20 | 2016-04-16 22:00 |
| 주된 학습기 | 작은 공유 tanh 모형 | 고정 HistGradientBoostingRegressor |
| 모의 요소 | 전달 지연, 소실, 복구 | 발표 지연과 두 차례 수정 |

두 실험의 분할과 학습기가 다르므로 Wh 오차를 서로 비교해 프로젝트의 우열을 정하면 안 된다. MarketForge의 겹치는 한 시간 목표 3,942개는 서로 독립된 표본이 아니다. TwinResolve의 10개 반복도 서로 다른 실제 건물 10곳이 아니라 같은 측정 시계열에 대한 모의 수정 경로 10개다.

### 2.2 합성 실험

SignalForge는 문맥 8개, 목표 범주 8개, 발표 사건 4개, 두 단계 발표를 갖는 합성 에피소드에서 평가했다. Physical은 10 kWh 배터리의 12개 반시간 구간을 시뮬레이션했다. DeviceGuard는 공개 적합 128가구, 공개 기하 선택 64가구, 보호 대상 학습 256가구, 보지 않은 시험 128가구의 완전히 분리된 합성 ID를 사용했다.

MarketForge, SignalForge, Physical, TwinResolve는 seed 0부터 9까지 사용했다. DeviceGuard는 미리 지정한 8개 seed를 사용했다. 개별 설정은 프로젝트별 config.json 또는 protocol.json에 있다. 첫 전체 시험 전에 설정을 고정했고, 시험 수치를 본 뒤 더 좋은 성능을 만들기 위한 조정은 하지 않았다. 이후 변경은 수치 안정성, 시각 정합성과 입력 검증 수정이었다.

결과표는 조건과 방법별로 840행이다. 같은 체크포인트를 사용하는 선택기와 동일한 고정 기준선의 반복도 포함되므로 840개의 독립 실험을 뜻하지 않는다. 비교는 같은 seed 내 차이를 우선한다. seed 구간은 현재 시뮬레이션 또는 초기화 변동에 대한 기술 통계이며, 실제 시간 구간이나 전체 가구 모집단에 대한 불확실성 구간이 아니다. 다중 비교 보정을 거친 확증적 유의성 주장은 하지 않는다.

## 3. 선행연구와 후보의 기여 범위

아래 비교는 가까운 방법을 찾은 표적 문헌 조사다. 전체 문헌을 망라하거나 최초성, 특허 가능성, 논문 채택 가능성을 판정한 결과가 아니다. 논문상의 방법과 수치를 문헌에서 비교했으며, 그 논문들의 공식 실험 전체를 재현하지는 않았다.

| 후보 | 선행연구가 이미 수행한 일 | 이번에 구현한 차이 | 아직 입증되지 않은 부분 |
| --- | --- | --- | --- |
| MarketForge | ForkMerge의 분기 학습과 검증 기반 조합, ETAP의 과제 조합 이득 예측 [R01, R02] | 동일 물리 목표에 여러 전달 경로를 적용하고, 경로별 악화를 제한하며 하나의 실제 체크포인트를 선택 | 동일 계산 비용 우위, 여러 목표 과제 모두에 대한 무악화 |
| SignalForge | GLIM의 확률 경로 구조, Sinkhorn 행렬 조정, 순차 확률 보정 연구 [R03, R04, R05] | 미도착을 포함한 발표 사건 분할과 고정 목표 분포를 연결하는 최소 KL 결합표, 순차 상속과 중복 이력 | 실제 발표 확률을 모를 때의 보정성, 현실의 수정 자료에서 개선 |
| Physical | AlphaEdit의 영공간 보존, Sobolev 학습, 예측 분산을 줄이는 능동 실험 설계 [R06, R07, R08] | 보호 출력이 허용하는 수정 특성으로 실험을 선택하고, 수정 불가능한 잔차를 진단 | 기존 실험 설계보다 추가로 유리한 이유, 배터리 OOD 안전성 |
| TwinResolve | AcMCP의 지연과 자기상관 오차 처리, COP의 분포 정보를 활용한 갱신, 변화하는 피드백 연구 [R09, R10, R11] | 발행된 구간을 고정하고 한 예측의 이전 위험 추정치를 새 추정치로 교체하는 이력 | 임의 분포 변화에 대한 coverage 정리, 기존 공식 방법보다 우위 |
| DeviceGuard | AdaDPS, GeoClip, GEP와 RGP의 사전조건화 및 차원 구조 활용 [R12, R13, R16, R17] | 공개 정보 상태별 출력의 clipping 편향과 잡음 왜곡을 함께 줄이는 고정 기하 | 여러 단계 학습 손실 개선, 분포 이동에 대한 견고성 |

기본 연산을 새로운 것으로 표현하지 않았다. 남는 기여 후보는 발표 시각과 계보를 반영한 문제 설정, 목적함수, 검증 가능한 불변식의 조합이다. 이 조합의 연구 가치는 성능 증거와 더 가까운 선행연구 비교로 판단해야 한다.

## 4. MarketForge 전달 경로를 고려한 보조 과제 선택

### 4.1 알고리즘

공통 체크포인트에서 보조 과제 없음, A, B, A와 B 조합의 네 분기를 실제로 K회 학습한다. A와 B의 조합에서도 총 보조 손실 가중치는 0.5로 유지한다. 조합이 단순히 두 배의 보조 학습 강도를 받는 효과를 막기 위한 설정이다.

$$
\theta_a=U_K\left(\theta;L_F+\lambda\sum_d w_{a,d}L_d\right).
$$

정상, 지연, 소실, 소실 후 복구 경로에서 같은 개발 목표를 평가한다. 경로별 기준 분기와의 MSE 차이에 블록 평균 기반 표준오차의 1.28배를 더한다. 이 값이 기준 손실의 1% 이내인 분기만 허용하고, 허용된 분기 중 가중 평균 손실이 가장 작은 체크포인트를 선택한다. 보조 과제가 없는 분기는 항상 남겨 둔다.

$$
\widehat\Delta_{a,p}+1.28\,\widehat{SE}_{a,p}
\leq 0.01\widehat R_{0,p}.
$$

이는 경험적 선택 규칙이다. 시간 의존성, 여러 분기 중 선택, 반복 비교를 모두 처리하는 유효 신뢰상한을 증명한 것이 아니다. 시험 경로의 무악화 보장은 없다. 이번 구현은 주 목표의 경로별 손실만 제한한다. 수요, 발전, 가격 등 여러 주 목표를 동시에 보호하는 확장까지 검증한 것은 아니다.

### 4.2 구현과 비교 기준

공유 은닉층은 tanh 8개 단위다. 합성 자료는 123개, UCI 자료는 155개 파라미터를 사용한다. 360회 공통 학습 후 각 후보를 80회 학습하며, 후보들에는 같은 미니배치와 정보 상태를 사용한다. UCI 보조 목표는 다음 한 시간의 실내 T1 평균과 조명 에너지 합계다. 원래 프로젝트의 Transformer를 대체했다고 주장하지 않는 작은 목적함수 검증기다.

가중치는 정상 0.85, 나머지 세 경로 각각 0.05다. 가중 평균만 쓰는 선택기, 한 번의 학습 뒤 판단하는 선택기, 고정 A와 B, 보조 과제가 없는 80회 및 320회 학습, ridge와 직전 한 시간 지속값을 비교했다. 320회 기준은 분기 학습의 기울기 갱신 수를 맞춘다. 검증 비용과 연산량까지 완전히 맞춘 FLOPs 비교는 아니다.

### 4.3 실측 목표 결과

{MARKET_TABLE}

MSE는 학습 구간으로 표준화한 log1p 에너지 목표의 제곱 오차다. Wh MAE는 역변환한 에너지의 절대 오차다. 두 지표는 같은 척도가 아니며, log 목표에서 개선됐다고 큰 에너지 오차가 같은 비율로 줄어드는 것은 아니다.

제안 선택기는 80회 기준보다 가중 MSE가 약 0.43%, Wh MAE가 약 0.26% 낮았다. 그러나 UCI의 모든 seed에서 평균 경로 선택기와 같은 분기를 골랐다. 경로 제약 자체가 추가 이득을 제공했다는 증거가 없다. 더 오래 학습한 320회 기준과 ridge가 더 좋았다.

합성 자료에서도 제약 선택기의 가중 MSE는 0.304982로 80회 기준 0.305330보다 조금 낮았다. 평균 선택기 0.304884보다 평균 성능은 조금 나쁘고, 최악 경로 MSE는 0.359419로 평균 선택기의 0.360182보다 조금 낮았다. 이 차이는 ridge 0.296967과 추가 학습 0.302021을 넘는 결과로 이어지지 않았다.

현재 결론은 선택 규칙의 구현과 비교 기반을 확보했다는 것이다. 작은 학습 모형에서 이득을 확인하지 못한 상태로 이를 대규모 사전학습의 효율 향상이라고 표현하면 안 된다. 다음 단계의 진행 기준은 공개 시점이 검증된 자료와 같은 계산 비용에서 단순 기준선을 넘는 것이다.

## 5. SignalForge 발표 사건과 분포 수정의 최소 KL 정합화

### 5.1 알고리즘

같은 목표 시각과 같은 모형 버전에 대해 현재 목표 범주의 확률을 p0, 다음 발표 사건의 확률을 rho, 사건별 원래 예측을 q라고 한다. 미도착 사건도 rho의 한 범주다. 결합표 Q의 각 행은 발표 확률과 그 발표 뒤의 목표 분포를 곱한 값이다.

$$
Q_{rb}=\rho_r q_r(b),\qquad
J=\arg\min_{J\geq0}\mathrm{KL}(J\|Q),
\quad J\mathbf1=\rho,\quad J^\top\mathbf1=p_0.
$$

양의 support를 갖도록 학습 때 smoothing을 적용하고, 행과 열을 반복 조정한다. 관측된 사건 r 뒤의 분포는 J의 해당 행을 rho로 나눈 값이다. 다음 단계는 이 사영 결과를 자신의 현재 분포로 물려받는다.

$$
p_r(b)=J_{rb}/\rho_r,\qquad \sum_r\rho_r p_r(b)=p_0(b).
$$

등식은 채택한 발표 모형 rho 아래의 정합성이다. rho가 현실의 발표 법칙과 다르거나 p0가 잘못됐을 때 실제 정확도나 보정성까지 보장하지 않는다. 분포의 혼합에서 얻은 분위를 사용해야 하며, 분위를 단순 평균하는 규칙과도 다르다.

### 5.2 구현

학습 1,600개, 개발 800개, 시험 2,400개 에피소드에서 현재 분포, 두 단계의 발표 확률과 사건별 목표 분포를 빈도 모형으로 학습했다. smoothing은 개발 log score로 선택했다. 원래 독립 예측, KL 사영, 하나의 결합 빈도표에서 모두 유도한 기준선을 비교했다.

발표 범주는 미도착, 낮음, 중간, 높음이다. 같은 사건 ID와 같은 내용의 반복은 예측을 바꾸지 않는다. 같은 ID에 다른 사건 내용이 들어오면 오류로 처리한다. 목표 또는 모형 버전 변경도 별도 이력을 요구한다. 이 규칙은 완전히 같은 사건의 중복 처리에 관한 것이며, 새로운 도착 시각 자체가 제공하는 정보까지 무시하라는 규칙은 아니다.

### 5.3 결과

{SIGNAL_TABLE}

세 점수 모두 작을수록 좋다. 순서형 CRPS는 동일 간격의 순서 범주 경계에서 누적확률 오차를 합산한 이산 점수이며 연속 Wh 척도의 CRPS가 아니다. 일치 조건의 log score는 약 2.69%, 이산 순서형 점수는 약 2.49% 개선됐다. Brier는 0.000833 악화됐다. 지표를 선택적으로 골라 전체 확률 품질이 좋아졌다고 주장할 수 없다.

최대 주변확률 불일치는 9.97e-12 이하였다. 초기 분포에 잘못된 범주의 질량을 섞으면 사영 log score가 1.932490까지 악화됐다. 발표 확률을 오염시킨 경우에도 1.503440으로 원래 예측보다 나빴다. 예측값을 움직이지 않는 잘못된 분포도 정합적일 수 있다는 한계를 실제 구현에서 확인했다.

GLIM과 순차 보정 연구가 확률 경로의 구조를 다룬다는 점, Sinkhorn이 이미 알려진 수치 기법이라는 점을 유지한다. [R03, R04, R05] 이번 후보에서 남는 연구 질문은 실제 발표 이력과 불확실한 rho 아래에서 어떤 정보만 강제로 보존하는 것이 유익한가이다. 현재 시험은 합성 자료에 한정되며 실제 발표 계보를 가진 자료의 성능 증거가 필요하다.

## 6. Physical 보호 출력의 영공간에서 수행하는 반응 보정

### 6.1 알고리즘

고정 모형 f0에 선형 수정항을 더한다. 보호할 입력들의 특성 행렬을 Phi_A라 하고, 그 영공간의 정규직교 기저 N을 구한다.

$$
\Phi_A N=0,\qquad f_z(s,u)=f_0(s,u)+\phi(s,u)Nz.
$$

같은 초기 상태와 외부 조건에서 두 실행 가능한 제어 u0, u1을 비교한다. 실제 시뮬레이터의 반응 차이에서 기존 모형의 반응 차이를 빼 잔차 r을 만든다. 수정 특성 d는 두 입력의 특성 차이를 N으로 투영한 값이다. 선택한 질의의 d와 r로 ridge 선형 수정을 적합한다.

질의 선택은 수정 특성 공간에서 개발 후보들의 예측 분산을 줄이는 규칙을 사용한다. 정보 행렬 G와 개발 후보의 이차 모멘트 V에 대해, 비용이 같은 경우 점수는 다음과 같다.

$$
a(e)=\frac{d_e^\top G^{-1}VG^{-1}d_e}
{\sigma_e^2+d_e^\top G^{-1}d_e}.
$$

이 분산 감소식 자체는 선형 실험 설계의 알려진 원리다. [R08] 기여 후보는 보호할 출력이 허용한 수정 방향에서 실험을 고르는 것과, 그 방향으로는 줄일 수 없는 오차를 분리하는 것이다. 쿼리별 특성이 행인 D에 대해 비정규화 최소제곱의 최저 잔차는 다음과 같다.

$$
\min_z\|Dz-r\|_2^2=\|(I-DD^\dagger)r\|_2^2.
$$

이 값은 지정한 선형 수정 표현의 한계를 뜻한다. 관측 잡음도 포함할 수 있으므로 물리 법칙의 식별 불가능성이나 인과 식별성의 증명은 아니다. 모든 방향이 보호 조건에 의해 막히면 수정 가능한 차원은 0이 된다.

### 6.2 구현과 실험

배터리 용량은 10 kWh, 제어는 12개 반시간 구간, 최대 충방전 전력은 3 kW다. 실제 효율이 0.80부터 0.98 사이에 있어도 모든 중간 상태가 1부터 9 kWh 사이에 남도록 제어 쌍을 구성했다. 단일 시점의 제어를 독립적으로 자른 뒤 전체 경로가 실행 가능하다고 가정하지 않았다.

특성은 16차원이며, 보호 특성의 rank는 5, 수정 영공간은 11차원이다. 질의 후보 500쌍, 선택용 개발 후보 300쌍, 조건별 시험 500쌍을 사용했다. 질의 예산 4, 8, 16, 32를 모두 기록했다. 세 선택기는 같은 수정기와 같은 질의 잡음을 사용한다. 선택 시 시험 특성이나 아직 질의하지 않은 정답을 보지 않는다.

이번 수정기는 영공간 ridge이다. 수정된 출력에 전력과 에너지 보존 제약을 부여한 QP까지 구현한 것은 아니다. 물리 시뮬레이터의 제어 실행 가능성, 보호 출력 보존, 수정된 모형의 모든 물리 제약 만족은 각각 다른 조건이다. SOC를 사후 clipping한 수치도 별도로 기록했으며, clipping만으로 에너지 보존을 보장한다고 주장하지 않는다.

### 6.3 질의 32회 결과

{PHYSICAL_TABLE}

오차는 두 제어의 마지막 에너지 반응 차이에 대한 MAE이며 단위는 kWh다. 동일 시뮬레이터에서 제안 선택기는 무작위 선택보다 약 37.05%, 수정 전 모형보다 약 59.23% 낮은 오차를 보였다. 그러나 전체 특성 정보 선택과의 차이는 -0.000250 kWh이며 seed t 구간 [-0.001661, 0.001161]이 0을 포함했다. 표준 능동 실험 설계보다 추가로 좋은 방법이라는 주장은 지지되지 않았다.

고온과 효율 저하 조건에서 제안법 오차는 0.101183 kWh로 수정 전 0.026386 kWh보다 약 3.83배 컸다. 10개 seed 모두 악화됐다. 보호한 몇 개 출력이 그대로라는 사실이 다른 상태에서의 견고함을 의미하지 않는다는 직접적인 실패 사례다. 시뮬레이터의 구조가 달라졌을 때 수정항을 무조건 적용하는 설계는 유지하기 어렵다.

모든 예산을 합친 최대 보호 출력 변화는 2.65e-18 kWh였다. 32회 예산에서는 용량 0부터 10 kWh의 위반이 없었지만, 작은 예산의 일부 실행을 포함하면 최대 행 기준 위반률은 8.33e-5였다. 32회 고온 조건에서도 운영 범위 1부터 9 kWh의 위반률은 평균 0.2342%였다. 보호 출력 보존만을 물리적 안전성으로 표현하면 안 된다.

## 7. TwinResolve 수정 피드백의 정확한 교체

### 7.1 알고리즘

예측을 발행할 때 구간을 고정하고, 정해진 성숙 시점의 목표가 그 구간 밖에 있는지를 최종 miss e_i로 정의한다. 같은 예측에 대한 최신 miss 확률을 p_i로 저장하며 최초 값은 목표 miss 비율 alpha다. 수정 정보가 오면 이전 확률을 새 확률로 교체한다.

$$
c\leftarrow c+\eta(p_i^{new}-p_i^{old}),\qquad p_i^0=\alpha.
$$

정해진 시점에 최종값이 공개되면 p_i를 e_i로 바꾼다. 같은 사건의 중복은 무시하고, 서로 모순된 같은 ID나 잘못된 단계는 거부한다. 최종 단계보다 오래된 수정이 늦게 도착해도 최종 상태를 되돌리지 않는다.

하나의 예측에 누적되는 피드백은 정확히 eta 곱하기 e_i-alpha다. 모든 발행 N개 중 아직 성숙하지 않은 집합을 P라 할 때 다음 항등식이 성립한다.

$$
\frac1N\sum_i(e_i-\alpha)
=\frac{c-c_0}{\eta N}
+\frac1N\sum_{i\in P}(e_i-p_i).
$$

따라서 절댓값은 상태항과 미성숙 비율의 합으로 제한된다. 이는 상수 학습률과 내부 상태를 자르지 않는 현재 구현의 회계적 항등식이다. 상태항이 장기적으로 작아진다는 안정성까지 증명한 coverage 정리가 아니다. 상태 clipping, 학습률 변경, 오래된 예측의 삭제를 추가하면 그에 맞는 항을 다시 유도해야 한다.

### 7.2 구현

목표 coverage는 80%, alpha는 0.2, eta는 표준화 단위 0.06이다. 발표는 발행 뒤 2, 8, 24 단계에 온다. 처음 두 발표는 잡음과 편향을 가진 모의 수정값이고, 마지막은 목표로 정한 성숙값이다. 위험 추정기는 실제로 성숙한 과거 쌍만으로 학습한 ridge 정규 모형이며 24단계마다 재적합한다. 최근 800개 성숙 쌍을 사용한다.

하한과 상한의 초기 보정 폭은 각각 구하지만, 이후 확장 상태는 하나를 공유한다. 양쪽 꼬리를 독립적으로 제어하는 전체 확장안까지 시험한 것은 아니다. 폭에는 출력 단계에서만 작은 하한을 적용하고, 내부 누적 상태는 자르지 않아 항등식을 유지한다.

고정 보정, 최종값 대기, 첫 발표를 진실값으로 쓰는 방법, 새 위험을 매번 더하면서 이전 위험을 차감하지 않는 방법을 비교했다. 이들은 처리 방식의 차이를 보여주는 대조군이다. COP와 AcMCP의 공식 알고리즘을 그대로 재현한 기준선이 아니다. [R09, R10]

### 7.3 위험 추정기를 학습한 조건의 결과

{TWIN_TABLE}

합성 동역학의 폭과 interval score는 표준화 잔차 단위다. 실측 목표 행은 Wh 단위다. interval score는 구간 길이에 구간 밖 오차의 패널티를 더한 값이며 작을수록 좋다. 서로 다른 데이터 행의 절대 점수를 직접 비교하지 않는다.

제안법은 합성 동역학에서 최종값 대기보다 interval score를 약 1.74% 줄였다. 그러나 잘 학습된 위험 조건에서는 이전 추정치를 차감하지 않는 대조군이 3.665976으로 제안법의 3.688586보다 좋았다. 반대로 위험 평균을 의도적으로 편향시킨 조건에서는 제안법이 3.739110, 차감하지 않는 대조군은 3.936550이었다. 교체가 모든 조건에서 최저 점수를 준다는 결과는 아니다.

실측 목표와 모의 발표 조건에서는 최종값 대기 대비 score가 약 0.76% 낮고 구간 폭이 약 1.01% 줄었다. 같은 자료에서 고정 보정의 score는 1267.723으로 제안법 1288.373보다 좋았다. 제안법의 coverage는 79.745%, 고정 보정은 81.735%다. 폭, coverage, score를 함께 봐야 하며 폭 하나만으로 승자를 선언할 수 없다.

실측 목표 실험의 제안 구간 중 약 30.66%는 에너지 하한이 음수였다. 최초 설정을 유지해 이를 사후에 숨기지 않았다. 현재 잔차 모형은 수학적인 실수 구간을 내며, 비음수 에너지 support를 반영한 운영용 구간 구현은 추가 과제다.

최대 유한 시점 항등식 오차는 1.16e-16, 모든 피드백을 끝까지 반영한 누적 오차는 3.01e-14 이하였다. 이런 수치 일치는 이력 구현이 맞다는 증거다. 실제 계통 데이터에서의 보정성이나 예측력의 증거로 확대하지 않는다.

## 8. DeviceGuard 정보 상태별 출력 왜곡을 줄이는 공개 기하

### 8.1 알고리즘

공개 데이터만으로 학습한 표현과 선형 출력 계수 a를 사용한다. 가구 i의 여러 구간과 정보 상태 손실을 먼저 평균해 하나의 기울기 g_i를 만든다. 공개 자료에서 정한 양의 정부호 대각 M으로 변환한 뒤 가구 전체 기여를 한 번 clipping한다.

$$
h_i=M^{-1/2}g_i,\qquad v_i=h_i\min(1,C/\|h_i\|_2).
$$

Poisson 방식으로 선택한 가구 집합 S에 대해 고정된 공개 정규화 B0를 사용한다.

$$
a^+=a-\frac\eta{B_0}M^{1/2}
\left(\sum_{i\in S}v_i+\sigma C\xi\right),\qquad \xi\sim N(0,I).
$$

출력 변화의 행렬 A_r는 정상, 오래된 정보, 소실 상태별로 하루 평균, 지정 피크 시간대 평균, 인접 시점 변화와 전체 경로를 측정한다. 고정 선형 출력에서 clipping 없는 같은 배치 갱신 u0와 잡음 전 clipping 갱신 uM 사이의 추가 제곱 왜곡은 다음과 같다.

$$
D_r(M)=\|A_r(u_M-u_0)\|^2
+\left(\frac{\eta\sigma C}{B_0}\right)^2
\operatorname{tr}(A_r^\top A_rM).
$$

공개 probe 배치에서 상태별 기대 왜곡의 최댓값을 최소화해 M을 고정한다. 이는 참 목표값에 대한 예측 손실이 아니라 동일 비공개성 제약 없는 갱신과의 차이다. 선형 출력에서는 조건부 식이 정확하지만, 전체 학습 경로의 최종 성능을 직접 최적화하는 식은 아니다.

### 8.2 구현과 비교

각 합성 가구는 24시점 예측 경로 4개를 가진다. 계수는 10개이며 M의 대각 성분은 0.05부터 4 사이로 제한했다. 공개 적합 가구와 공개 기하 선택 가구까지 분리했다. M, 표준화, 초기 계수는 보호 대상 또는 시험 가구를 사용하지 않고 결정했다.

등방 기하, 공개 자료로 반경만 조정한 등방 기하, 공개 기울기 분산 기하, 정상 상태만 보는 목적함수, 평균 상태 목적함수, 최악 상태 목적함수, 잡음 항만 줄이는 대조군을 비교했다. 공개 데이터만 쓰는 두 기준과 비공개성 제약 없는 추가 학습도 포함했다. 공개 기하를 그대로 두고 보호 대상과 시험 가구의 입력 분포가 달라지는 조건을 별도로 평가했다.

### 8.3 결과

{DEVICE_TABLE}

MSE 단위는 공개 자료의 목표 표준편차로 표준화한 제곱 단위다. 최악 상태는 정상, 오래된 정보, 소실 세 상태의 평균 MSE 중 가장 큰 값이다. 마지막 열은 가구별 최악 상태 오차의 95백분위수를 다시 seed 평균한 값이다.

제안법과 등방 기하의 최악 상태 MSE 차이는 일치 조건 -0.000285, seed t 구간 [-0.000944, 0.000373]이었다. 분포 이동 조건은 -0.002170, 구간 [-0.006020, 0.001680]이었다. 두 조건 모두 0을 포함한다. 공개 자료로 반경만 조정한 기준에 대해서도 우위가 확인되지 않았다.

공개 probe의 최악 상태 왜곡 목적함수는 등방 기하보다 약 20.6%, 공개 반경 조정 기준보다 약 11.7% 작아졌다. 하지만 잡음 항만 줄이는 대조군은 더 나쁜 probe 목적함수를 가지면서 더 좋은 최종 MSE를 얻었다. 현재 목적함수의 개선이 여러 단계 학습의 이득으로 전달되지 않는다는 근거다. 제안법의 실제 학습 clipping 비율도 일치 조건 약 0.56%에서 분포 이동 조건 약 26.34%로 증가했다.

AdaDPS의 공개 보조 정보와 GeoClip의 변환 기저 clipping은 이미 존재한다. [R12, R13] 이번 기하의 신규성 후보는 정보 상태별 출력 왜곡 목적함수이며, 기하를 사용하거나 파라미터 수가 작다는 사실이 아니다. GEP와 RGP도 이런 차원 구조 활용에 가까운 선행연구다. [R16, R17]

### 8.4 Privacy 범위와 독립 계산 확인

보호 단위는 가구 전체의 추가 또는 제거다. q=0.125, sigma=2, T=160, C=1, B0=32, delta=1e-6이며, 정수 Renyi 차수 2부터 128까지 계산했다. 보수적인 RDP 변환에서 최소값은 차수 6의 epsilon=5.22478195877이다. 모든 private arm의 형식적 단일 실행 예산은 같다. M을 바꿔 epsilon이 줄었다고 주장하지 않는다. [R14]

변환 좌표에서 한 가구의 기여가 C로 제한되고, 공개 M으로 돌아가는 연산은 후처리라는 점을 사용한다. 가구 하나를 다른 가구로 교체하는 adjacency를 사용하려면 민감도와 accountant를 그 정의에 맞춰 다시 검토해야 한다. 새 가구의 원시 입력을 넣어 외부에 예측을 반환하는 서비스의 입력 privacy까지 이 학습 예산이 자동 보호하는 것도 아니다.

이번 실행은 공개한 고정 seed와 공통 난수로 비교하는 합성 실험이다. 그 seed를 그대로 공개한 학습 harness가 실제 private release를 보호한다는 뜻이 아니다. 실제 공동 공개에는 비밀인 독립 표본 추출과 잡음 및 적절한 합성 분석, 또는 별도로 검증한 결합 메커니즘 분석이 필요하다. 여러 방법에 같은 잡음을 재사용한 상태에서 주변 예산을 단순 합산하는 것으로는 충분하지 않다. 이번 clipping 비율과 가구별 시험 지표도 합성 진단값이다.

accountant의 유한 합을 별도로 작성한 Gaussian mixture 수치 적분과 12개 조건에서 비교해 최대 차이 3.97e-16을 확인했다. 선형 출력 왜곡식은 배치당 40,000개 Gaussian 표본을 명시적으로 생성한 Monte Carlo와 비교했고, 세 상태의 상대 차이는 모두 0.283% 이하였다. 이 검증은 구현 수식의 검증이며 배포 환경의 보안 감사는 아니다.

## 9. 구현 검토와 수정 이력

총 36개 단위 검증이 통과했다. 개수보다 의미가 중요한 검증은 다음과 같다.

1. 공개 시각과 수집 시각이 원점 뒤인 자료를 과거 입력으로 쓰지 않는지, 학습 목표는 적합 시점에 공개된 값인지 확인했다. 목표가 원점 뒤에 관측된다는 사실 자체를 leakage로 잘못 금지하지 않았다.
2. MarketForge 후보들의 보조 손실 총량, 학습 경계의 목표 시점, 작은 모형의 기울기를 확인했다.
3. SignalForge의 주변확률, 30단계 상속, 양의 support, 중복 이력과 다른 목표 또는 버전의 혼입을 확인했다.
4. Physical의 중간 상태 제어 가능성, 보호 출력 영공간, 0차원 수정 공간과 잔차 하한을 확인했다.
5. TwinResolve의 변경되지 않는 발행 구간, 중복과 늦은 이벤트, 최종 교체 합계와 유한 시점 항등식을 확인했다.
6. DeviceGuard의 가구 분리, 전체 가구 clipping, 등방 특수 경우, RDP 경계 경우와 단조성을 확인했다.

첫 실행에서 SignalForge의 미세한 확률 질량 오차가 다음 사영의 수렴을 막았다. 정규화와 종료 처리를 수정하고, 30단계 상속 검증을 추가한 뒤 같은 설정으로 다시 실행했다. 원래 연산의 의미를 바꾸는 성능 조정은 하지 않았다.

TwinResolve의 초기 합성 시계열에는 보정 자료의 성숙을 기다리는 24단계 간격이 빠져 있었다. 간격을 넣은 결과로 대체했다. 수정 전 수치는 physical_twin/audit_archive에 감사를 위한 별도 자료로 남겼고 현재 결과표와 보고서의 수치에는 포함하지 않았다. 이 초기 수치를 유효한 성능 근거로 사용하면 안 된다.

재사용 가능한 코드에서 MarketForge의 horizon 설정과 실제 여섯 슬롯 목표 사이의 불일치를 막기 위해 다른 horizon 값을 명시적으로 거부하도록 수정했다. 이벤트 ID의 모순된 재사용도 오류로 처리한다. 이러한 수정 내역은 개별 CHANGELOG와 교정 기록에 있다.

마지막으로 전체 코드를 별도 verification_run 폴더에서 다시 실행했다. 다섯 원시 결과표 840행을 상대 허용오차 1e-10, 절대 허용오차 1e-12로 비교해 모두 일치했다. 원래 결과 폴더를 덮어쓰지 않았다. 이력과 시각 조건을 지켜도 실제 발표 archive가 없는 자료의 출처를 복구할 수는 없다는 한계는 그대로 남는다.

## 10. 연구 진행 판단

SignalForge와 TwinResolve는 다음 검증의 우선 후보로 남긴다. SignalForge는 명확한 수치 불변식과 일부 확률 점수의 개선이 있다. 다음 진행 조건은 실제 발표 이력에서 초기 분포와 발표 모형의 오차까지 측정하는 것이다. TwinResolve는 수정 피드백을 중복 누적하지 않는 구현 성질이 분명하다. 실제 수정 빈도와 지연 아래에서 고정 보정, COP와 AcMCP의 공식 구현을 함께 비교해야 성능 기여를 판단할 수 있다.

Physical은 보호 출력 보존과 수정 불가능한 방향 진단을 유지하되, OOD 견고성을 현재 장점으로 소개하면 안 된다. 기존 전체 특성 실험 설계보다 나은 이유가 확인되지 않았고, 고온과 효율 저하에서 수정이 크게 해로웠다. 새로운 환경에서는 수정을 적용하지 않을 조건을 별도 개발 자료로 정하는 문제와, 에너지 보존 제약을 실제 수정기에 넣는 문제가 남는다.

MarketForge와 DeviceGuard는 현재 성능 개선 주장에 사용하기 어렵다. MarketForge는 단순 기준선을 넘지 못했고, DeviceGuard는 최적화한 공개 surrogate가 최종 성능을 설명하지 못했다. 이 결과를 보존한 채 더 큰 모형이나 여러 단계 목적함수를 검토할 수 있지만, 현재 시험을 보고 설정을 골라 같은 시험에서 다시 확인한 결과를 새로운 확증으로 삼아서는 안 된다.

다섯 프로젝트의 기존 성과 수치나 이력서 점수는 이번 실험으로 자동 변경하지 않는다. 지금 추가할 수 있는 증거는 재현 가능한 후보 구현, 제한된 초기 비교, 실패 조건의 발견과 시간 및 privacy 정의를 지키는 검증 절차다.

## 11. 실행과 파일 구성

Python 3.12 환경과 requirements.txt의 패키지를 사용했다. GPU는 사용하지 않았다. 다음 명령은 원래 결과를 남겨 둔 채 재현 결과와 검증 로그를 별도 폴더에 쓴다.

```bash
python run_all.py --output reproduced
```

단위 검증과 독립 privacy 계산만 실행하려면 다음과 같이 지정한다.

```bash
python run_all.py --tests-only --output checks
```

| 경로 | 내용 |
| --- | --- |
| market_signal/ | 두 후보의 코드, 고정 설정, 검사, 전체 선택 이력과 결과 |
| physical_twin/ | 두 후보의 코드, 질의 이력, seed 0 발행 및 수정 이벤트 이력, 결과 |
| deviceguard/ | 가구 단위 기하와 accountant, 합성 실험, 계수와 진단값 |
| common/ | 세 시각과 이벤트 계보의 계약, 독립 privacy 수치 검증 |
| data/ | 원본 실측 CSV, 저작권 표시, 다운로드 재검증과 SHA-256 |
| references.json | 선행연구의 출처와 이번 비교에 쓰인 범위 |
| literature_comparison.csv | 출처별 방법 비교 |
| experiment_results.csv | 프로젝트별 seed와 지표를 한 구조로 정리한 전체 결과 |
| results/verification.json | 마지막 전체 재현 검증 상태 |
| REPORT_KO.md | 이 보고서 |

experiment_results.csv의 단위와 조건 열을 함께 읽어야 한다. 서로 다른 단위의 지표를 한 수치로 평균하거나 프로젝트 순위로 사용하지 않는다. 개별 프로젝트의 논문 비교 기준선은 문헌 검토이며, 실제 실행한 단순 대조군과 구분되어 있다.

## 12. 참고문헌

{REFERENCES}
'''
    replacements={
        '{MARKET_TABLE}':table(['방법','가중 log 목표 MSE','최악 경로 MSE','가중 Wh MAE'],m_rows),
        '{SIGNAL_TABLE}':table(['조건','방법','Log score','Brier','순서형 CRPS'],s_rows),
        '{PHYSICAL_TABLE}':table(['시험 조건','방법','반응 MAE kWh','운영 범위 위반률'],p_rows),
        '{TWIN_TABLE}':table(['자료','방법','Coverage','평균 폭','Interval score'],t_rows),
        '{DEVICE_TABLE}':table(['방법','일치 조건 최악 MSE','분포 이동 최악 MSE','분포 이동 가구 P95'],d_rows),
        '{REFERENCES}':'\n\n'.join(f"[{ref['id']}] {ref['authors']} ({ref['year']}). {ref['title']}. {ref['venue_or_status']}.\n\n{ref['url']}" for ref in refs),
    }
    for key,value in replacements.items(): body=body.replace(key,value)
    (ROOT/'REPORT_KO.md').write_text(body,encoding='utf-8')
    tidy=[]
    specifications=[
        ('MarketForge',market,['dataset','seed','method'],['weighted_mse','worst_path_mse','worst_relative_regression','weighted_mae_Wh']),
        ('SignalForge',signal,['dataset','seed','scenario','method'],['log_score','brier','ordered_crps','maximum_marginal_error']),
        ('Physical',physical,['seed','scenario','selector','budget'],['response_mae_kwh','trajectory_mae_kwh','raw_soc_violation_rate','raw_operating_band_violation_rate','anchor_max_change_kwh']),
        ('TwinResolve',twin,['seed','track','scenario','method'],['coverage','mean_width','mean_interval_score','risk_brier','finite_identity_error','negative_energy_lower_rate']),
        ('DeviceGuard',device,['seed','scenario','method'],['mse_normal','mse_stale','mse_missing','mse_mean','mse_worst','household_p95_worst_mse','clipping_rate'])]
    for project,frame,keys,metrics in specifications:
        for _,row in frame.iterrows():
            for metric in metrics:
                if metric not in row or pd.isna(row[metric]): continue
                dataset=row.get('dataset',row.get('track','synthetic'))
                unit='dimensionless'
                if 'kwh' in metric: unit='kWh'
                elif metric=='weighted_mae_Wh' or project=='TwinResolve' and dataset=='uci_energy_with_simulated_releases' and metric in ['mean_width','mean_interval_score']: unit='Wh'
                elif project=='DeviceGuard' and 'mse' in metric: unit='public-standardized target squared'
                elif project=='MarketForge' and 'mse' in metric: unit='train-standardized log1p Wh squared' if dataset=='uci_appliances' else 'train-standardized synthetic load squared'
                elif project=='TwinResolve' and metric in ['mean_width','mean_interval_score']: unit='standardized synthetic residual'
                elif metric=='log_score': unit='nats'
                tidy.append(dict(project=project,dataset=dataset,scenario=row.get('scenario','four_information_paths'),
                                 method=row.get('method',row.get('selector')),seed=int(row['seed']),
                                 budget=row.get('budget',''),metric=metric,value=float(row[metric]),unit=unit))
    pd.DataFrame(tidy).to_csv(ROOT/'experiment_results.csv',index=False,encoding='utf-8-sig')
    print(f'Created REPORT_KO.md and {len(tidy)} tidy metric rows')


if __name__=='__main__':
    main()
