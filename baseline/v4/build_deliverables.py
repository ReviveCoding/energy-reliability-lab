"""Assemble evidence files without opening or previewing any artifact."""
from __future__ import annotations
import argparse,hashlib,json,math,re,zipfile
from pathlib import Path
import pandas as pd
from pandas.api.types import is_numeric_dtype

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def readable(value):
    if pd.isna(value):return None
    if hasattr(value,'item'):return value.item()
    return value


def tidy(output):
    spec=[
      ('DeviceGuard','main','deviceguard/results/per_seed.csv',
       ['seed','condition','predictor','method'],['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','household_p95_worst','nominal_epsilon']),
      ('DeviceGuard','private_probe','deviceguard/results/probe_per_seed.csv',
       ['seed','condition','predictor','method'],['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','probe_expanded','probe_epsilon']),
      ('DeviceGuard','acquisition','deviceguard/results/acquisition_per_seed.csv',
       ['seed','condition','budget_per_case','policy'],['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','mse_change_from_none','actual_cost','purchases','slow_purchases','late_purchases']),
      ('DeviceGuard','observation_audit','deviceguard/results/channel_diagnostics.csv',
       ['seed','condition','predictor','split','state'],['latent_mse','latent_bias','raw_variance','calibrated_variance','raw_coverage90','calibrated_coverage90']),
      ('MarketForge-QTR','main','market_signal/results/market_rows.csv',
       ['seed','dataset','objective','method'],['primary_loss','weighted_mse','weighted_mae_Wh','worst_relative_regression','any_path_regression_over_1pct','activation_rate']),
      ('MarketForge-QTR','linear_diagnostic','market_signal/results/diagnostic_rows.csv',
       ['seed','condition','method'],['mse','unshrunk_mse','gamma']),
      ('SignalForge-QX','offline','market_signal/results/offline_rows.csv',
       ['seed','dgp','prior_mode','contract_source','method'],['final_log_loss','prior_log_loss','stage1_log_loss','event1_log_loss','event2_log_loss','mean_event_response_tv','max_coherence_error','root_leaf_error']),
      ('SignalForge-QX','online','market_signal/results/online_rows.csv',
       ['seed','scenario','method'],['final_log_loss','post_log_loss','pre_log_loss','early_post_log_loss','post_prior_log_loss','max_coherence_error','mean_prior_l1_update','mean_pending_weight','update_fraction']),
      ('Physical','physical_suite','physical/results/per_seed.csv',
       ['seed','suite','mechanism','total_budget','cell','method'],['response_mae_kwh','response_mse_kwh2','trajectory_mae_kwh','operating_violation_rate','increment_violation_rate','capacity_violation_rate','deployed_mse','candidate_mse','reference_mse','accepted','upper_coverage','false_adoption']),
      ('TwinResolve','stream','twinresolve/results/per_seed.csv',
       ['seed','track','scenario','method'],['mean_interval_score','coverage','mean_width','coverage_error_abs','rolling_120_coverage_min','hint_relative_mse','hint_absolute_mse']),
      ('TwinResolve','projection_main','twinresolve/results/projection_per_seed.csv',
       ['seed','domain','hint_family'],['error_squared_before','error_squared_after','projection_movement_squared','max_pythagorean_residual','max_kkt_residual']),
      ('TwinResolve','geometry_addendum','twinresolve/geometry_results/per_seed.csv',
       ['seed','hint_family'],['relative_error_before','relative_error_after','projection_movement_squared','kkt_residual','numerical_certificate_error'])]
    records=[];inventory=[]
    for project,suite,relative,dimensions,metrics in spec:
        d=pd.read_csv(HERE/relative,keep_default_na=False,na_values=[''])
        assert not d.duplicated(dimensions).any(),relative
        selected=[m for m in metrics if m in d]
        before=len(records)
        for i,row in d.iterrows():
            keys={k:readable(row[k]) for k in dimensions}
            if project=='Physical':actual_suite=keys['suite']
            else:actual_suite=suite
            for metric in selected:
                if project=='TwinResolve' and suite=='stream' and metric in ('hint_relative_mse','hint_absolute_mse') and row['n_score_forecasts']==0:
                    continue
                value=readable(row[metric])
                if value is None:continue
                value=float(value)
                assert math.isfinite(value),(relative,i,metric)
                records.append({'project':project,'suite':actual_suite,'source_file':relative,'source_row':i+1,
                    'seed':int(row['seed']),'method':keys.get('method',keys.get('policy',keys.get('hint_family',''))),
                    'metric':metric,'value':value,
                    'dimensions_json':json.dumps(keys,ensure_ascii=False,sort_keys=True,separators=(',',':'))})
        inventory.append({'project':project,'suite':suite,'source_file':relative,'source_rows':len(d),
                          'metrics_included':selected,'long_metric_rows':len(records)-before})
    frame=pd.DataFrame(records);frame.to_csv(output,index=False,float_format='%.17g')
    return len(frame),inventory


INTRO=r'''# 다섯 에너지 프로젝트의 알고리즘·방법론 v4 개발 보고서

작성일: 2026-11-24

## 1. 이번 개발에서 얻은 결론

앞서 논의한 방향을 다섯 프로젝트의 v4 코드와 초기 실험으로 발전시켰다. 각 main 실험은 새로운 8개 seed와 고정된 비교군으로 실행했고, 별도 출력 폴더의 전체 재실행으로 결과를 대조했다. 기존 v1/v2/v3의 파일 506개는 내용이 바뀌지 않았다.

이번 버전은 모든 새 후보를 성능 개선안으로 승격하지 않는다. 개선을 확인한 것은 계절적 관측 관계를 포착한 DeviceGuard 표현, 일부 조건의 Signal history bridge, Physical의 작은 순서 효과 확장과 fitting 예산 재배분이다. Market의 새로운 auxiliary 차분, Signal의 빠른 spectral prior update, Twin의 모든 관측 공동 사용과 단순 구간 확장은 강한 대조군에 대해 안정적인 우위를 보이지 못했다. 좋은 기존 기준선을 보존한 채 실패 조건을 확인할 수 있게 했다.

참신성을 검토할 때도 같은 원칙을 적용했다. Public subspace, Gaussian 조건부 갱신, convex probability mixture, optimistic delayed feedback, confidence ellipsoid 자체는 기존 연구와 수학이다. 이번 연구 후보는 그 요소를 에너지 문제의 정보 도착 시점, 발행 계약, 실제 관측·추론·privacy 비용에 맞춰 구성하고 반증 가능하게 만든 부분이다. 새로운 일반 성능 정리나 최초성을 확보했다고 주장하지 않는다.

## 2. 무엇을 발전시켰고 어떻게 판정했는가

| 프로젝트 | v4의 구체적 변경 | 이번 실험의 판정 |
| --- | --- | --- |
| DeviceGuard | 동일 public history를 사용하는 AR1/empirical covariance/age regression, intercept를 포함한 random 대조, 한 DP output의 complement shrink, 비용을 합성한 private probe, timestamp acquisition | Seasonal 표현은 유효했다. Public selector와 작은 적응 공간은 response shift에서 실패했다. Probe는 일부 회복했지만 full DP를 넘지 못했다 |
| MarketForge-QTR | 동일 조건의 paired continuation 차분, 51,200까지 warmup 확장, native Wh의 선택·보정, full-X ridge와 shared-linear 진단 | 새 auxiliary 차분의 실익은 확인되지 않았다. 선형 DGP에서는 선형 기준의 이득이 더 컸다. 기존 global mixture를 유지한다 |
| SignalForge-QX | Contract 출처와 prior를 분리, independence endpoint를 포함한 3-way bridge, event 이전 history 가중치, 같은 cohort와 likelihood의 online 대조군, 관측상 구별 불가한 두 세계 | Hard coherence는 유지했다. History bridge는 dependent 조건에서 개선됐지만 다른 조건에서 손실이 있었다. Spectral inverse는 law shift에서 실패했다 |
| Physical | Gray3+area의 효율 제약, 12/84/48 배분, frozen risk-contrast replication, 같은 표본 fitting을 허용하는 finite-menu uniform moment certificate | 모델 크기와 누락된 효과의 절충을 확인했다. 예산 재배분은 fallback fitting을 개선했다. 정밀도 개선이 B144의 새 채택으로 이어지지는 않았다 |
| TwinResolve | Prior-only/one/joint 정보 대조군, final interval의 delayed expansion, 상대 손실 hull, 같은 계측 정보를 이용한 조건부 Gaussian 대조군 | Joint의 독립 이득은 작거나 없었다. UCI fixed 기준선을 넘지 못했다. Hull 보정의 유효 범위를 좁혔고 이미 coherent한 예측에 불필요한 처리를 막았다 |

이 이름들은 이번 에너지 연구 묶음의 프로젝트 이름이다. 다른 금융 프로젝트와 결합하지 않았다.

## 3. 핵심 수치

각 표의 차이는 같은 v4 데이터와 seed의 비교다. 이전 버전과 생성기·forecast lead·bin 수가 달라진 경우 절대 점수 차이를 버전 간 개선율로 계산하지 않았다.

| 질문 | 관측 결과 | 해석 |
| --- | --- | --- |
| 관측 family 가정을 완화하면 도움이 되는가 | Device seasonal full DP: AR1 MSE 0.448789, empirical 0.397267, −11.4803%, 8/8 개선 | Frozen과 nonprivate에서도 비슷하게 개선되어 DP 고유 효과보다 관측 표현의 효과다 |
| Public 선택만으로 private 적응 범위를 안전하게 고를 수 있는가 | Device response shift에서 public-selected shrink는 full DP보다 +10.2883%, 8/8 악화 | 공개 목적과 private 변화가 다르면 public selector도 필요한 방향을 제거한다 |
| DP 비용을 낸 방향 probe는 실패를 회복하는가 | Response shift에서 probe 0.481516, residual2 0.531175, full 0.477513 | 제한 적응의 손실 일부를 회복했지만 full보다 +0.8384% 나빴다 |
| 새 auxiliary 차분은 강한 예측 기준을 넘는가 | Market UCI Wh: 같은 B 164.113317, paired aux 164.962367, +0.5174%, CI는 0 포함 | 추가 모델과 update 비용을 정당화할 우위가 없다 |
| 더 단순한 함수 형태가 문제인가 | Additional 선형 진단: full-X residual ridge 0.355466, shared linear 0.355495, tanh noaux 0.403815 | 현재 선형 문제의 표현·학습 구조를 먼저 맞추는 것이 유효하다 |
| 계약을 바꾸지 않고 null event 과반응을 줄이는가 | Signal common prior/reserve contract에서 global 3-way null log loss −0.2509%, TV 0.021287→0.005166 | Independence endpoint가 유용했으나 selector가 항상 완전 무반응을 고르지는 않았다 |
| History 가중치는 보편적으로 유리한가 | Dependent에서 equal15 binary 대비 −0.3809%, independent에서는 +0.3638%, 각각 8/8 같은 방향 | 추가 자유도의 이익과 비용이 조건에 따라 바뀐다 |
| 빠른 joint event로 prior를 추정하면 좋아지는가 | Spectral 대 같은 mature_joint: release shift +1.0301%, both shift +1.7542%, 각 8/8 악화 | Rank와 정규화만으로 conditional law 안정성을 확인할 수 없다 |
| 작은 physical model에 순서 방향을 더하면 좋은가 | Strong B144 gray3 MAE 0.026376823→gray4 0.024455535, 8/8 개선. Old+area 0.020819920 | 빠진 방향은 일부 회복했지만 더 큰 모형의 표현력을 모두 대체하지 못했다 |
| 관측 배분을 바꾸면 adoption이 늘어나는가 | B144 fit-heavy gate는 classic보다 개선됐지만 48개 allocation 판단의 admission은 모두 거절 | 이득은 더 많은 fitting 관측을 받은 fallback에서 왔다 |
| 최종 score hint의 정보량을 늘리면 혼합이 좋아지는가 | Twin UCI joint−matured −0.279312 Wh, joint−one +0.002051 Wh, joint−fixed +7.010363 Wh | Pending prior 효과와 정보 효과를 구분해야 하며 강한 fixed 기준선을 넘지 못했다 |
| Feasibility projection이 충분한 inference를 대체하는가 | 추가 계측 실험의 제곱 L2 오차: raw 투영 후 10.154307, 같은 계측에 조건화한 Gaussian 4.121627 | 같은 정보의 강한 대조군이 더 좋았다. Projection은 불일치 힌트의 보정 역할로 범위를 좁힌다 |

표의 detailed paired CI, 비용과 원시 근거는 뒤의 프로젝트별 절에 있다. 신뢰구간은 8개 seed 차이의 기술적 t 구간이며 다중 비교 전체의 오류율이나 새로운 가구·장치의 성능을 보장하지 않는다. UCI 반복 seed는 독립 가구 수가 아니다.

## 4. 구조적으로 달라진 점

### 정보와 선택 비용을 명시했다

Device의 age holdout은 관측 age 1/2/3에서 6/9/12로 넘어가는 비교다. 다만 모든 관측 모델이 같은 public latent history의 lag 18까지 보므로 long-lag 정보 자체가 없는 외삽은 아니다. Sensor query는 현재 cutoff의 weather만 관측하며 target은 6 단위 뒤다. 비용, 측정 시각, 도착 시각, deadline과 counterfactual case를 기록했다. 느리고 비싼 sensor는 실제로 한 번도 선택되지 않아 이질성의 실용적 이득은 확인하지 못했다.

Market의 paired 차분은 aux/noaux의 초기값·batch·step을 맞췄다. 그러나 paired 후보는 anchor 외에 두 continuation 모델을 요구해 추론 모델 수가 최대 네 개다. 같은 후보 수가 같은 계산비용이라는 뜻은 아니다. Wh 정렬은 checkpoint·ridge·mixture·gamma 선택과 보정에서 구현됐으며 NN gradient 자체의 native-Wh loss 학습은 이번에 실행하지 않았다.

Signal은 같은 과거 label 2,560개 안에서 conditional fit, contract reserve, tuning과 선택을 구분했다. Whole tree를 발행 시 고정하고 미래 target는 성숙 시점에만 넣는다. Early event가 더 많아서 count의 cohort가 달라지는 효과와 실제 prior inference의 효과를 별도 대조군으로 나눴다.

Physical의 B는 pair 관측 수이며 pair당 rollout 두 번이다. B144는 rollout 288회다. Diagnostic을 fit에 재사용해도 비용은 한 번만 센다. Frozen contrast의 반복 배분은 candidate와 reference를 고정한 뒤 label을 보기 전에 정했다. Unknown noise와 adaptive repeated looking에 대한 보장은 포함하지 않는다.

### 정확한 제약과 예측 성능을 분리했다

확률의 marginal coherence, 발행 구간의 불변성, support 사실, hard anchor equality, exact replacement는 검증 가능한 구조적 성질이다. 그 성질을 지키는 후보도 예측은 나쁠 수 있었다. 이번 결과에서 Signal online과 Twin mixture가 그 구분을 보여 준다.

Finite-menu moment certificate는 고정한 dictionary·메뉴·가중치·표본 배분과 알려진 Gaussian noise에서 모든 coefficient pair의 위험 차이를 동시에 제한한다. 같은 데이터로 fitting한 계수에도 적용할 수 있지만 일반적인 continuous deployment distribution, 새 메뉴, 사후 feature 선택에 대한 위험 보장으로 확장하지 않는다.

Twin의 상대 손실 projection은 한 issue의 제곱 L2 오차에 대한 성질이다. 공통 alpha와 모든 lower endpoint가 a 이상인 경우 전역 하한은 상대 손실 hull을 줄이지 않는다는 점을 확인했다. 따라서 support를 사용하지 않은 공통 Gaussian 기대 점수도 이미 가능한 상대 hull 안에 있다. 더 좁은 결정론적 계측 또는 불일치 점수 예측이 있을 때의 역할로 후보를 좁혔다.

### 공개 지식이 어디에서 틀릴 수 있는지 시험했다

공개 geometry가 private response 변화와 맞지 않으면 shrink가 필요한 방향을 없앴다. Estimated event operator의 singular value가 크게 보이더라도 진짜 약한 방향이 추정 잡음으로 부풀었을 수 있었다. Source-only physical correction은 temperature와 degradation이 함께 바뀐 조건에서 frozen보다 나빴다. 수학적 구조를 추가하는 것만으로 이 전이 문제들이 해결되지는 않았다.

## 5. 선행연구와 기여 범위

공개 gradient 공간을 쓰는 private learning은 [Kairouz et al., COLT 2021](https://proceedings.mlr.press/v134/kairouz21a.html), public loss를 이용한 private optimization은 [Amid et al., ICML 2022](https://proceedings.mlr.press/v162/amid22a.html)에 선행한다. Active feature acquisition도 [Li and Oliva, ICML 2021](https://proceedings.mlr.press/v139/li21p.html)에 있다. Device의 새 후보 범위는 관측 channel의 오류, 제한 적응의 bias와 공개 선택의 실패를 비용을 맞춰 분리한 데 있다.

Auxiliary branch와 validation merge는 [ForkMerge, NeurIPS 2023](https://papers.nips.cc/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html)와 가까운 선행 구성을 갖는다. Market의 paired correction은 이미 알려진 branch 아이디어에 강한 기준 예측과 개입 차분을 결합한 제한된 가설이며 현재 성능 증거는 부족하다.

Stable conditional law 아래의 label-shift 식별과 추정은 [BBSE, ICML 2018](https://proceedings.mlr.press/v80/lipton18a.html)에 있다. Signal은 같은 발행 계약을 지키는 history bridge와 진행 중인 event cohort의 처리를 구체화했지만, law가 함께 바뀔 때의 비식별성을 해결하지 못했다.

모델 선택의 통계적 검정과 순차 효율은 [Adaptive Learn-then-Test, ICML 2025](https://proceedings.mlr.press/v267/zecchin25a.html), 지연 힌트는 [Flaspohler et al., ICML 2021](https://proceedings.mlr.press/v139/flaspohler21a.html), conformal set 결합은 [COMA, UAI 2026](https://proceedings.mlr.press/v337/gasparin26a.html)와 관련된다. 각 논문의 가정과 알고리즘이 이번 구현과 같지 않으므로 그 보장을 가져오지 않는다. 프로젝트별 절은 추가 1차 문헌, 직접 구현하지 않은 비교와 차이를 기록한다.

## 6. 완료한 범위와 남은 범위

| 프로젝트 | 구현·실행 완료 | 설계 또는 후속 검증으로 남김 |
| --- | --- | --- |
| DeviceGuard | 3개 channel, DP 공간 대조, 단일 output shrink, 합성 private probe, 2-source timestamp acquisition | 실제 meter/sensor 검증, public long-lag 정보 제거, online acquisition, probe의 sampling/clipping 불확실성 보장 |
| MarketForge-QTR | Warmup 확대, Wh 선택·보정, paired 차분, shared linear/tanh와 full-X 진단 | Native-Wh NN gradient, 전체 feature-use × gradient-transfer factorial selector, 독립 가구 우위 |
| SignalForge-QX | 3-way hard bridge, history 공통 가중치, mature-cohort 대조, regularized/spectral joint inverse, 두 세계 반례 | 새 soft-budget solver, 운영 contract version 시스템, A의 신뢰 가능한 불확실성 gate |
| Physical | Gray4 제약, budget 재배분, frozen contrast replication, fixed-menu uniform moment certificate | 실제 관측 regime feature의 성능 실험, target probe, unknown-noise/adaptive-design 인증, 실제 장치 안전 검증 |
| TwinResolve | All-arrived hint, prior-only control, empirical final interval expansion, relative hull과 같은 정보의 조건부 대조 | Projection의 온라인 optimizer 통합, 새 coverage/regret theorem, 실제 측정 release 데이터 |

동일 명칭으로 설계만 제공한 항목을 구현 완료로 세지 않았다. 실패한 새 방법을 지워서 결과가 좋아 보이도록 만들지도 않았다. 다음 작업에서 우선 보존할 것은 강한 기준선, 데이터 사용 시점, exact contract와 budget ledger이다. 추가 복잡성을 붙일 때는 그 복잡성만의 이득을 판별하는 대조군을 함께 유지해야 한다.

## 7. 검증과 산출물

| 항목 | 확인 결과 |
| --- | ---: |
| 보존한 기존 파일 | 506개 |
| 의미 있는 unit/invariant tests | 56개 통과 |
| 전체 독립 재실행에서 동일한 CSV | 55개, 바이트 단위 동일 |
| Core method-condition-seed 결과 | 10,432행 |
| Twin main issue별 projection | 4,608행 |
| Twin 별도 geometry 추가 실험 | 3,072행 |
| Device household 평가 | 239,616행 |
| 통합 long-format metric | __LONG_ROWS__행 |

Core 결과에는 Device main/probe/acquisition, Market main/선형 진단, Signal offline/online, Physical 세 실험, Twin stream을 포함한다. Project별 반복 seed는 8개이며 metric 행이나 방법 행을 독립 표본으로 세지 않는다. 같은 seed를 재실행한 결과는 재현성 증거이며 새 독립 성능 증거가 아니다.

실행 전 lock은 로컬 기록이며 외부 사전등록이 아니다. Twin의 geometry 추가 실험은 main 뒤에 별도 설계했고 첫 수치 검사 실패 뒤 membership 보존을 수정한 이력이 있다. 이 예외를 main의 사전 고정 실험과 구분했다. 자세한 증거는 v4/VERIFICATION.json과 verification 디렉터리에 있다.

통합 CSV는 핵심 원시 metric을 모은 파일이다. Twin의 실제 score hint가 없는 방법은 원시표의 초기화된 hint MSE 0을 정확도 0으로 오해하지 않도록 해당 metric 행을 제외했다. 모든 paired 표, cost ledger, household 행, fitted model, 실행 코드와 원래 데이터는 압축 파일에 있다. source_file/source_row/dimensions_json으로 각 수치의 원시 행을 찾을 수 있다. 상대적인 경로는 압축 파일의 energy_method_lab/v4를 기준으로 한다.

## 8. 최초 설명과 정정 내용

사용자가 원래 설명과 수정 설명을 비교할 수 있도록 별도 검토 기록과 초안을 보존했다. 핵심 정정은 다음과 같다.

| 최초 설명 또는 구현 | 확인 후 수정 |
| --- | --- |
| Physical joint ellipsoid가 72/72 truth를 포함했다고 쓴 초안 | Joint containment는 69/72다. 특정 후보의 scalar upper bound coverage 72/72와 구분했다. Raw 결과와 실행 코드는 바뀌지 않았다 |
| Twin raw Gaussian이 전역 support hull 밖에 있을 수 있다는 초기 가능성 | 모든 lower endpoint가 support 이상이고 common alpha이면 상대 hull은 전체 실수축과 같다. 같은 공통 분포의 기대 상대 점수에는 전역 하한 투영이 no-op다 |
| Twin 추가 실험에서 SLSQP가 가능한 힌트를 미세 이동 | 최초 source/lock/CSV/failure를 보존하고, LP membership을 확인한 값은 그대로 반환하도록 수정했다. Seed와 비교 조건은 바꾸지 않았다 |
| Twin 표의 L2 오차라는 표기 | 실제 계산에 맞춰 제곱 L2 오차로 수정했다. Main의 좌표 평균과 addendum의 좌표 합도 구분했다 |
| Market 첫 계획의 warmup 상한 25,600 | 최종 seed 평가 전에 51,200까지 늘리고 기존 두 상한을 모두 보존했다. 결과 후 변경이 아니다 |

수정 전 보고서와 source는 코드 압축본에 포함된다. 통합 검토 기록 파일에는 각 담당 영역의 초기 설계, 변경 이유, 제외 범위가 이어진다.

## 9. 프로젝트별 전체 방법과 결과

이하 네 개 상세 문서는 다섯 프로젝트를 다룬다. MarketForge와 SignalForge는 같은 실험 runner를 공유하되 데이터와 목적을 분리했다. 각 절의 로컬 파일 참조는 해당 프로젝트 폴더를 기준으로 한다.
'''


def shifted_headings(text):
    text=re.sub(r'(?m)^(#{1,5}) ',r'#\1 ',text)
    text=re.sub(r'(?m)^(\d+\. [^\n]+?: )(https?://\S+)$',r'\1[원문](\2)',text)
    return text


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    verification=json.loads((HERE/'VERIFICATION.json').read_text());assert verification['status']=='passed'
    csv=out/'energy_methods_v4_results.csv';long_rows,inventory=tidy(csv)
    (HERE/'CSV_INVENTORY.json').write_text(json.dumps({'rows':long_rows,'tables':inventory,
       'source_row':'1-based data row, excluding CSV header','nan':'Omitted metric only, never a renamed condition',
       'full_raw_tables':'Preserved inside each project/results; paired estimates and cost ledgers are not duplicated here'},indent=2)+'\n')
    report=INTRO.replace('__LONG_ROWS__',f'{long_rows:,}')
    folders=['deviceguard','market_signal','physical','twinresolve']
    for folder in folders:report+='\n\n'+shifted_headings((HERE/folder/'METHODS_RESULTS.md').read_text())
    assert '—' not in report and '**' not in report
    report_path=out/'energy_methods_v4_report_ko.md';report_path.write_text(report)
    review='# v4 최초 설계·초안과 정정 기록\n\n검토 과정의 최초 설명과 수정 내용을 함께 보존했다. 최종 결과와 해석은 통합 보고서를 기준으로 하고, 아래 기록과 압축본의 .initial.md 및 geometry_initial 파일에서 변경 전 내용을 비교할 수 있다.\n'
    for folder in folders:review+='\n\n## '+folder+'\n\n'+shifted_headings((HERE/folder/'REVIEW_LOG.md').read_text())
    review_path=out/'energy_methods_v4_review_log_ko.md';review_path.write_text(review)
    # Result payloads and scientific source are hashed; this manifest excludes itself.
    manifest=HERE/'MANIFEST.sha256';lines=[]
    for f in sorted(HERE.rglob('*')):
        if not f.is_file() or f==manifest or '__pycache__' in f.parts or f.suffix=='.pyc':continue
        lines.append(sha(f)+'  '+str(f.relative_to(HERE)))
    manifest.write_text('\n'.join(lines)+'\n')
    archive=out/'energy_methods_v4_code_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('START_HERE.md',(HERE/'README.md').read_text())
        z.write(report_path,report_path.name);z.write(review_path,review_path.name)
        for f in sorted(ROOT.rglob('*')):
            if not f.is_file() or '__pycache__' in f.parts or '.git' in f.parts or f.suffix=='.pyc':continue
            z.write(f,'energy_method_lab/'+str(f.relative_to(ROOT)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        archive_entries=len(z.infolist())
    records=[{'path':str(x),'name':x.name,'bytes':x.stat().st_size,'sha256':sha(x)}
             for x in [report_path,archive,csv,review_path]]
    (out/'energy_methods_v4_delivery_manifest.json').write_text(json.dumps({'files':records,
        'archive_entries':archive_entries,'long_metric_rows':long_rows,'verification':verification},indent=2)+'\n')
    print(json.dumps({'files':records,'archive_entries':archive_entries,'long_metric_rows':long_rows},ensure_ascii=False))


if __name__=='__main__':main()
