"""Reporting only: read locked results and create METHODS_RESULTS.md; no model execution."""
from pathlib import Path
import json
import pandas as pd

HERE=Path(__file__).resolve().parent
P=HERE/'results'
raw=pd.read_csv(P/'per_seed.csv');paired=pd.read_csv(P/'paired.csv');audit=pd.read_csv(P/'admission_audit.csv')
summary=json.loads((P/'summary.json').read_text());timing=json.loads((P/'timings.json').read_text())
cfg=json.loads((HERE/'protocol.json').read_text());lock=json.loads((HERE/'protocol_lock.json').read_text())


def table(data,index=False):
    frame=data.reset_index() if index else data
    def cell(value):
        if isinstance(value,float):return f'{value:.9g}'
        return str(value).replace('|','\\|')
    rows=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    rows+=['| '+' | '.join(cell(value) for value in row)+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(rows)


main=raw[(raw.suite=='deployment')&(raw.total_budget==144)&(raw.cell=='matched')]
mean=main.pivot_table(index='method',columns='mechanism',values='response_mae_kwh').reindex([
    'frozen_base','old_all_fit','old_area_all_fit','gray3_constrained','gray4_constrained','gray4_unconstrained',
    'classic_detect_admit','classic_admit_only','fit_heavy_detect_admit','fit_heavy_admit_only'])
pc=paired[(paired.suite=='deployment')&(paired.total_budget==144)&(paired.cell=='matched')&(paired.metric=='response_mae_kwh')&(
    paired.method.isin(['gray4_constrained','fit_heavy_detect_admit','fit_heavy_admit_only']))][
    ['mechanism','method','control','mean_difference','t95_lower','t95_upper','wins','ties','losses']]
ad=audit[audit.suite=='deployment'].groupby(['mechanism','total_budget','allocation']).agg(
    detected=('diagnostic_detected','sum'),accepted=('accepted','sum'),decisions=('accepted','count')).reset_index()
rep=raw[(raw.suite=='replication')&(raw.total_budget==144)]
rep_table=rep.groupby(['mechanism','method']).agg(mean_se=('standard_error','mean'),accepted=('accepted','sum'),
    false_adoption=('false_adoption','sum'),upper_coverage=('upper_covers_true_difference','sum'),n=('accepted','count'),
    deployed_mse=('deployed_mse_kwh2','mean')).reset_index()
mom=raw[(raw.suite=='moment')&(raw.total_budget==144)]
mom_table=mom.groupby(['mechanism','method']).agg(candidate_mse=('candidate_mse_kwh2','mean'),reference_mse=('reference_mse_kwh2','mean'),
    deployed_mse=('deployed_mse_kwh2','mean'),accepted=('accepted','sum'),n=('accepted','count')).reset_index()
mom_pc=paired[(paired.suite=='moment')&(paired.total_budget==144)&(paired.method=='uniform_all_fit')&
    (paired.control=='split_frozen')&(paired.metric=='deployed_mse_kwh2')][['mechanism','mean_difference','t95_lower','t95_upper']]
cons=pd.read_csv(P/'constraint_audit.csv');cons=cons[cons.total_budget==144].groupby(['mechanism','method']).agg(
    active_fits=('constraint_active','sum'),fits=('constraint_active','count'),minimum_slack=('constraint_min_slack','min')).reset_index()
shift=raw[(raw.suite=='deployment')&(raw.total_budget==144)&(raw.mechanism=='original_weak')&
    raw.method.isin(['frozen_base','old_all_fit','old_area_all_fit','gray4_constrained','fit_heavy_admit_only'])].pivot_table(index='method',columns='cell',values='response_mae_kwh')
viol=raw[(raw.suite=='deployment')&raw.method.isin(['gray4_constrained','gray4_unconstrained','old_area_all_fit'])].groupby('method')[
    ['operating_violation_rate','increment_violation_rate','capacity_violation_rate']].max()
coverage=raw[raw.suite.isin(['replication','moment'])].groupby(['suite','method']).agg(
    accepted=('accepted','sum'),false_adoption=('false_adoption','sum'),upper_coverage=('upper_covers_true_difference','sum'),records=('accepted','count')).reset_index()

text=r'''# Physical v4: 관측 목적과 모델 크기를 분리한 구현 및 초기 실험

## 1. 결과를 먼저 해석하면

Gray3에 area 하나를 더한4D 모델은 B144 matched의 weak와 strong에서 각각8개 seed 모두의 MAE를 줄였다. 그러나 no-order의 평균 MAE는 늘었고 strong에서는 더 큰 old+area 모델보다 나빴다. 낮은 차원의 이점과 빠진 물리 효과 사이의 절충을 실제로 확인했으며,4D 모델을 보편적인 승자로 결론 내리지 않는다.

기존48/48/48 대신12/84/48로 바꾼 예산 배분은 B144의 세 mechanism에서 기존 gate보다 좋아졌다. 하지만 B144의 admission은 두 배분 모두 전부 거절됐다. 이번 개선은 주로 더 많은 일반 fitting 관측을 쓴 fallback의 결과이며, 진단 필수조건 제거의 최종 의사결정 이득은 나타나지 않았다.

Frozen risk-contrast replication은 평균 표준오차를 줄였다. B144에서는 uniform과 contrast가 정확히 같은 채택을 해 배포 MSE도 같았다. Finite-menu uniform moment certificate는 동일 관측으로 학습한 coefficient를 포함하는 동시 상한을 구현했으나, 독립 split보다 우월한 최종 성능은 이번8seed로 확인하지 못했다.

## 2. 사전 고정 및 실행 기록

'''
text+=f"새 seed는 `{cfg['seeds']}`이고 entropy는 `{cfg['seed_entropy']}`이다. Protocol SHA-256은 `{lock['protocol_sha256']}`이다. Lock 시각은 `{lock['locked_at_utc']}`이며 main 시작은 `{timing['started_utc']}`이다. 설정, penalty, margin 또는 후보를 main 결과를 본 뒤 바꾸지 않았다. 첫 main 실행이 완료됐고 실패한 main 또는 invalidated completed run은 없다.\n\n"
text+=f"불변식{summary['tests_passed']}개가 통과했다. 총{summary['per_seed_rows']:,}행 중 deployment4,032행, replication144행, moment216행이다. 방법별1,296개 비용 그룹과124,416개 관측 비용 ledger 행을 검증했다. 실행시간은{timing['total_elapsed_seconds']:.3f}초였고 CSV와 분리한 `timings.json`에 기록했다. GPU를 쓰지 않았고 두 BLAS threadpool 모두1thread였다.\n\n"
text+=r'''## 3. 비용 및 정보 조건

B는 pair 관측 수다. B48/96/144는 각각96/192/288개 물리 rollout이다. Pair response에 sigma0.04kWh Gaussian noise를 직접 더한다. 두 개의 rollout이라는 이유로 sigma에 sqrt(2)를 다시 곱하지 않는다.

| B pairs | 물리 rollout | Classic 진단/일반fit/admission | Fit-heavy 진단/일반fit/admission |
|---:|---:|---|---|
|48|96|16/16/16|4/28/16|
|96|192|32/32/32|8/56/32|
|144|288|48/48/48|12/84/48|

Diagnostic 관측은 fitting에 재사용하되 비용은 한 번 센다. Main admission은 fitting에서 제외한다. All-fit 모델은 B개 일반 질의를 모두 쓴다. Gray3, gray4 constrained/unconstrained, old, old+area는 같은 old-TED 질의와 같은 관측값을 쓴다. Penalty는 기존 기본값4 하나를 사용한다.3개 penalty를 선택하던 v3를 그대로 재현한 arm이라는 의미는 아니며, v4 안에서 고정된 하나의 후보를 공정하게 비교한다.

Fitting/diagnosis/admission은 모두 nondegraded, T8..32의 source 관측이다. Diagnostic witness는 T20이다. Temperature shift는 T33..43, degradation은 teacher 조건만 바꾸어 평가한다. 테스트 bank는 fitting과 main admission 결정을 모두 끝낸 뒤 생성한다. 같은 seed 안에서 mechanism, budget, shift가 난수를 공유하므로 독립 표본처럼 풀링하지 않는다.

## 4. Gray4의 모델과 효율 제약

누적 charge C, discharge D, tc=(T-20)/10, 기존 signed area A를 이용한다.

$$f=f_0+b_0D+b_1Ct_c+b_2Dt_c+b_AA.$$

Area의 증분은 $(C_{t-1}\Delta D_t-D_{t-1}\Delta C_t)/10$이므로 유효 효율은 다음과 같다.

$$\eta_c=.93+b_1t_c-b_AD_{t-1}/10,$$
$$r_d=1/.94-b_0-b_2t_c-b_AC_{t-1}/10.$$

r_d는 방전 효율의 역수다. T8..43 및 누적 charge/discharge0..18의 box 꼭짓점에 .8≤eta_c≤.98,1/.98≤r_d≤1/.8을 건다.18은12step×0.5hour×3kW에서 나온 사전 고정된 보수적 상한이다. 두 식이 affine이므로 꼭짓점 제약은 box 내부에 적용된다. 실제 test control이 이 box 안에 있다는 조건도 확인했다.

Pure-charge T20 anchor에서는 D=A=0이므로 correction이0이다. 현재 gray4는 이전의 null-space 구조를 임의로 바꾸지 않는다. Area를 물리 모델 뒤에 무제약으로 더한 모델은 별도 gray4_unconstrained 대조군이다.

### B144 matched pair-response MAE

'''
text+=table(mean,True)+'\n\n'
text+=r'''### 주요 paired 차이

차이는 method−control, 단위kWh다. 음수는 method가 좋다. CI는8개 seed별 차이의 descriptive paired t95% 구간이다. 다수 비교 전체에 대한 유의성 보장은 아니다.

'''+table(pc)+'\n\n'
text+=r'''Gray4의 weak/strong 개선은 순서 방향 하나를 추가하는 가치를 지지하지만, strong에서 old+area와 남는 차이는4D class의 표현 한계 가능성을 보여 준다. 이를 실제 원인별 비율로 분해한 실험은 아니다. No-order에서는 불필요한 자유도가 오차를 늘리는 패턴이 나타났다. 이 결과를 보고 penalty를 재조정하지 않았다.

### 제약 활성 여부와 raw violation

'''+table(cons)+'\n\n'
text+=r'''B144 no-order/weak에서 gray4 제약은 모두 내부였다. 이 조건의 정확도 차이를 활성 clipping의 효과로 설명하지 않는다. Strong에서는8개 중1개가 경계에 있었고, constrained와 unconstrained의 평균 MAE 차이는 매우 작았다. 따라서 strong에서 남는 큰 정확도 손실을 box 제약만의 탓으로 돌릴 근거는 약하다.

아래 값은 모든 budget/seed/mechanism/shift cell에서 한 셀의 violation rate가 도달한 최댓값이다. 전체 pooled violation rate가 아니다. 모델 출력은 clipping하지 않았다.

'''+table(viol,True)+'\n\n'
text+=f"최대 hard-anchor 변화는{summary['anchor_max_change_kwh']:.12g}kWh다. 원래0.8kW anchor의 endpoint9.464kWh와36개 prefix 중2개 운영상한 위반은 유지했다. Anchor equality 자체를 안전성이라고 부르지 않는다.\n\n"
text+=r'''## 5. 진단 및 admission의 결과

'''+table(ad)+'\n\n'
text+=r'''각 row의 decisions는8이다. Fixed single-look known-sigma 진단과 single-candidate Student-t admission을 구분한다. Main t admission은 근사 검정이며 finite-sample distribution-free theorem이 아니다. 전체144개 allocation 설정 중4개가 admission을 통과했고, B144의48개 설정에서는 하나도 통과하지 않았다.

No-order classic B48에서1개가 채택됐지만 diagnostic은 검출하지 않아 detect-admit가 차단했다. 효과가 없는 mechanism의 채택을 곧바로 harmful adoption이라고 부를 수는 없다. 해당 seed3271의 독립 matched test에서도 area의 MSE가 old보다 작았기 때문이다. 후보의 불필요성과 추정 오차 사이의 우연한 개선을 구분해야 한다.

## 6. Frozen 후보의 risk-contrast replication

Train에 B/2 pair,12점 운영 메뉴의 독립 반복 관측에 B/2 pair를 쓴다. 후보와 reference를 fitting한 뒤 계수 hash를 저장하고, 메뉴의 label을 생성하기 전에 반복 횟수를 정한다. 메뉴 가중치는1/12로 고정한다.

$$\widehat\Delta=\sum_i p_i[f_1^2-f_0^2-2(f_1-f_0)\bar Y_i],$$
$$V=4\sum_i p_i^2(f_1-f_0)^2\sigma^2/m_i.$$

고정된 메뉴와 후보, 알려진 독립 Gaussian pair noise 아래에서 estimate−true contrast는 분산V의 정규분포다. UCB는 estimate+z(.975)sqrt(V)다. 이것은 단일 고정된 비교와 관측 종료점의 성질이다.

Contrast allocation은 각 메뉴에 최소1회를 할당한 후, 다음1회가 줄이는 분산에 따라 greedy로 배분한다. 현재와 같이 모든 pair 비용이2로 같을 때의 separable discrete optimum이다. Cost 인자가 있다고 해서 이질적인 정수 비용 문제 전체의 최적해를 구현한 것은 아니다.

### B144 결과

'''+table(rep_table)+'\n\n'
text+=r'''평균 SE의 감소는 no-order 약17.2%, weak18.3%, strong20.0%다. 그러나 B144의 각 method는 같은 채택 결정을 하므로 배포 MSE의 차이는 정확히0이다. 정밀도 이득이 곧 의사결정 이득은 아니었다.

아래 coverage를 숨기지 않는다. 전체 기록에서 contrast 상한은65/72, uniform은69/72번 true contrast를 덮었다. B144 no-order contrast는6/8로 낮았다.8개 seed의 작은 realization이며, shared noise와 nested budget 때문에72개가 독립 반복은 아니다. 이를97.5%의 경험적 coverage 검증으로 주장하지 않는다. Known Gaussian conditional calculation과 이 작은 run의 실제 coverage를 분리해 해석한다. Seed3067에서 같은 표준화 오차가 여러 mechanism에 반복되는 것은 동일 noise 및 단일 새 방향의 공유에 따른 의존성이다.

## 7. 동일 관측으로 학습하고 인증하는 finite-menu moment 파일럿

Dictionary는 D,Ctc,Dtc,A의4개 response feature로 고정한다.12점 source 운영 메뉴와 uniform weights 및 point별 반복 수를 label 전에 고정한다. B48/96/144에서 각 메뉴의 반복 수는4/8/12다.

$$S=\sum_i p_i z_i z_i^\top,\quad g=\sum_i p_i z_i r_i,$$
$$\Delta(\theta,\theta_0)=\theta^\top S\theta-\theta_0^\top S\theta_0-2(\theta-\theta_0)^\top g.$$

각 메뉴의 평균 관측으로 ghat을 만들고 covariance를

$$V_g=\sum_i p_i^2\sigma^2z_i z_i^\top/m_i$$

로 계산한다. Fixed design 및 known Gaussian noise이면 rank에 맞춘 chi-square ellipsoid가 g를 덮는다. 따라서 같은 사건 위에서 모든 coefficient pair에 대해 동시에

$$U=\theta^\top S\theta-\theta_0^\top S\theta_0-2(\theta-\theta_0)^\top\hat g+2\sqrt{\chi^2_{r,.975}(\theta-\theta_0)^\top V_g(\theta-\theta_0)}$$

가 실제 위험 차이 이상이다. 이 동시성 때문에 coefficient와 reference를 같은 관측으로 fitting한 뒤 U를 계산할 수 있다. Mean을 모르는 Gaussian confidence ellipsoid의 선형 support function을 적용한 결과이며, 새로운 일반 확률 정리를 주장하지 않는다.

비교하는 세 방법은 다음과 같다.

| 방법 | Fitting | 인증 |
|---|---|---|
|uniform_all_fit|B개 전체 관측|같은B개의 joint moment bound|
|uniform_half_fit|B/2개 앞 절반|B개 전체의 joint moment bound|
|split_frozen|B/2개 앞 절반|뒤B/2개 독립 frozen contrast normal bound|

All-fit와 split은 fitting된 후보도 다르다. Half-fit arm은 같은 후보를 놓고 인증 방식을 비교하는 데 필요하다. Moment ellipsoid의 임계값과 frozen normal 임계값이 다르므로 SE만 비교해 인증이 더 강력하다고 결론 내리면 안 된다.

### B144 결과

'''+table(mom_table)+'\n\n'
text+=r'''Uniform all-fit minus split의 최종 배포 MSE 차이 및 paired t 구간은 아래와 같다.

'''+table(mom_pc)+'\n\n'
text+=r'''Strong B144에서 각 방법이3/8을 승인했지만 승인한 seed가 항상 같지는 않다. All-fit의 평균 최종 MSE가 작았으나 모든 mechanism에서 paired CI가0을 포함한다. No-order/weak에서 모두 reject한 경우 all-fit의 이득은 reference gray3를 더 많은 label로 fitting한 데서도 온다. 인증으로 새 방향을 성공적으로 많이 승인한 결과로 설명하지 않는다.

모든 budget을 합하면 split은9/72, uniform all-fit와 uniform half-fit는 각각4/72를 채택했다. 동시성의 비용으로 power가 낮아질 수 있는 결과다. Joint moment ellipsoid가 truth를 포함한 기록은69/72다. Seed3001/B48의 동일한 noise 사건이3개 mechanism에 반복돼 joint statistic12.46169가critical11.143287을 넘었다. 이 경우에도 실제 선택한 coefficient의 scalar upper bound는 truth를 덮었다. 즉 scalar UCB coverage72/72와 joint ellipsoid coverage69/72는 다른 값이다. Containment 사건 위에서 upper bound 관계를 검증했다. 같은8seed의 noise를 공유하므로 이 결과를 경험적 오류율 보장의 증거로 확대하지 않는다.

### 모든 finite-menu 판단 기록의 요약

'''+table(coverage)+'\n\n'
text+=r'''False adoption은 true menu MSE difference가−margin보다 작지 않은데 승인한 경우다. 관측된0건이 오류 확률0을 뜻하지 않는다. 미세한 true improvement가 practical margin보다 작은 경우는 승인할 목표로 세지 않는다.

### 인증의 범위

이 결과의 target은 선언한12점 운영 메뉴다. 새 continuous deployment distribution의 위험을 인증한 것이 아니다. 모든 메뉴 점을 관측했고 menu/weights/dictionary/counts가 고정됐다. Adaptive replication, unknown noise, mean drift, 사후 feature/menu 선택은 이 구현의 보장에 들어 있지 않다. 개별 후보 t 검정 데이터를 refitting에 재사용하는 일반적 절차를 정당화하지도 않는다.

## 8. Shift와 hard-anchor regime 범위

### Original weak, B144의 response MAE

'''+table(shift,True)+'\n\n'
text+=r'''Source-only 보정은 joint temperature+degradation 조건에서 frozen보다 여전히 크게 나빴다. 이번 finite-menu 인증은 이 문제를 해결하지 않는다. Source 온도8..32와 target33..43은 support가 겹치지 않고 degradation은 Y|X 자체를 바꾼다. 단순 density-ratio weighting으로 해결됐다고 할 수 없다.

현재 모든 실행 모델은 원래 anchor를 global하게 보호한다. 관측 가능한 regime variable이 원래 setup에 없으므로 성능 실험에서 teacher의 degraded flag를 learner에게 주지 않았다. `scoped_charge_feature`는 nominal_regime_only 계약과 observed_before_prediction provenance가 명시됐을 때만 별도의 charge-offset feature를 허용한다. Global 계약 또는 oracle_teacher_flag에서는 예외를 내며, 이를 테스트했다. 이 API는 실험에 쓰지 않았다.

따라서 nominal-only anchor를 임의로 새 계약으로 간주하지 않았고, regime-conditioned 성능 개선도 측정했다고 주장하지 않는다. 실제 측정 가능한 SOH 등의 변수가 마련되면 그 측정 및 target probe 비용까지 포함하는 별도 protocol이 필요하다.

## 9. 선행연구와 새 기여의 범위

Sequential admission, confidence sequences, active sampling, gray-box/discrepancy 분리는 이미 선행연구가 있다. 이번 기여 후보는 보호된 anchor-null class, 동일한 물리 rollout 비용, 후보 간 risk contrast 및 제한된 finite-menu 인증을 한 실험 체계 안에서 결합하는 것이다. 현재 결과는 전체 알고리즘의 보편적 우위를 입증하지 않는다.

1. [Adaptive Learn-then-Test, ICML2025](https://proceedings.mlr.press/v267/zecchin25a.html): 순차 후보 검정 및 e-process. 현재 Gaussian noise가 들어간 unbounded contrast에 bounded-loss 공식을 그대로 적용하지 않았다.
2. [Time-uniform confidence sequences, Annals of Statistics2021](https://arxiv.org/abs/1810.08240): 계속보기에도 유효한 구간의 기반. 현재 finite-menu 파일럿은 한 번의 고정된 종료점이며 anytime 구현이 아니다.
3. [Robust Sampling for Active Statistical Inference, NeurIPS2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/6389470564214983604d1ac81631c2c5-Paper-Conference.pdf): 능동/균등 sampling 결합. 그 논문의 점근적 분산 결과를 본48개 admission의 유한표본 보장으로 가져오지 않았다.
4. [AD-EKI, JCP545,2026,114469](https://arxiv.org/abs/2504.20319): 저차원 physical parameter와 discrepancy 추론·설계 분리. Gray+area 결합만을 최초 방법이라고 주장하지 않는다.
5. [High Probability Risk Control Under Covariate Shift, COPA2025](https://proceedings.mlr.press/v266/almeida25a.html): Importance weighting 기반 risk control. 본 실험의 conditional shift와 비중첩 support에 자동 적용되지 않는다.

## 10. 검증과 남은 일

12개 invariant는 기존 teacher 동등성, no-order witness, anchor 예외, area 증분식, box 내부 효율, raw ridge 및 residualized penalty 동등성, 동일비용 replication 최적성, known pair sigma, data-dependent coefficient에 대한 moment support bound, rank 부족, 계약 scope와 비용 중복을 확인한다.

`verify_results.py`는 모든 raw row/hash, 비용과 관측 ID, fitting/admission 분리, 모든 all-fit의 같은 query, 조건부 moment 상한, 기존 source 복사본 hash를 확인한다. 이전 버전은 수정하지 않았다. 생성 파일을 자동으로 열거나 preview하지 않았다.

다음 단계의 실험을 이번 결과로 몰래 대체하지 않았다. Gray4의 초기SOC 잔차, 더 적절한 학습/인증 배분, 순차 confidence sequence, 실제 regime 관측은 각각 독립 가설과 새 protocol을 필요로 한다.
'''
(HERE/'METHODS_RESULTS.md').write_text(text)
print(f'Wrote METHODS_RESULTS.md ({len(text)} characters); reporting only')
