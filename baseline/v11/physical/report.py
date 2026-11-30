"""Describe locked results without changing candidates or thresholds."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run

HERE=Path(__file__).resolve().parent


def table(frame,columns):
    def fmt(x):
        if isinstance(x,(float,np.floating)):return f'{x:.9g}'
        return str(x)
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
        ['| '+' | '.join(fmt(r[c]) for c in columns)+' |' for r in frame.to_dict('records')])


def main():
    run.validate_lock()
    cfg=json.loads((HERE/'protocol.json').read_text());selection=json.loads((HERE/'SELECTED_PARAMETERS.json').read_text())
    verification=json.loads((HERE/'VERIFICATION.json').read_text())
    p=pd.read_csv(HERE/'results/primary_comparisons.csv');rows=pd.read_csv(HERE/'results/per_seed.csv')
    cert=pd.read_csv(HERE/'results/certificates.csv');cal=pd.read_csv(HERE/'results/independent_calibration.csv')
    keyed=p.set_index('id')
    def supported(key):return bool(keyed.loc[key,'practical_confirmed'])
    decisions={
        'target108_joint_iid':dict(promoted=supported('target108_joint_vs_legacy_joint'),
            reference='legacy_joint',contract='unknown common iid Gaussian audit variance',
            universal_accuracy_winner=False),
        'source_prior_selected_iid':dict(promoted=supported('source_prior_selected_vs_zero'),
            reference='source_prior0_joint',selected_strength=selection['selected_positive_strength'],
            strongest_baseline_superiority_established=False),
        'target72_block6_correlated':dict(promoted=supported('target72_block6_vs_legacy_block3') and supported('target72_block6_vs_target108_block3'),
            reference=['legacy_block3','target108_block3'],contract='independent Gaussian replicate vectors; within-vector arbitrary covariance'),
        'all_v1_v10_baselines_retained':True,
        'population_mae_or_hardware_safety_guarantee':False,
        'allocation_redesign_deferred':'Existing v10 allocation retained; earlier unconfirmed joint-allocation proposal not renamed or repeated.',
        'final_retuning':False}
    # The prior's controlled ablation cannot justify replacing the strong target108 arm.
    run.write_json(HERE/'DECISION.json',decisions)
    findings=dict(project='PhysicalTwin',version='v11',status='completed',selected_positive_prior=selection['selected_positive_strength'],
        raw_performance_rows=len(rows),final_seed_count=16,primary_comparisons=p.to_dict('records'),decisions=decisions,
        calibration=cal.to_dict('records'),verification_scope=verification['replay_scope'],
        no_new_measurement_data=True,source_cost_charged=True,cpu_only=True,
        primary_metric='continuous response MAE kWh',certificate_metric='fixed-menu MSE kWh^2',
        supported_certificate_event_failures=verification['supported_event_failures'],
        supported_harmful_adoptions=verification['supported_harmful_adoptions'])
    run.write_json(HERE/'KEY_FINDINGS.json',findings)
    iid=rows[rows.noise_mode.isin(['gaussian_nominal','gaussian_scale150'])].groupby('method',as_index=False).agg(
        response_mae_kwh=('response_mae_kwh','mean'),pairs=('n_observed_pairs','mean'))
    correlated=rows[rows.noise_mode=='gaussian_correlated'].groupby('method',as_index=False).agg(
        response_mae_kwh=('response_mae_kwh','mean'),pairs=('n_observed_pairs','mean'))
    keep=['frozen_base','legacy_joint','target108_joint','target108_bonf','source_prior0_joint',
          'source_prior_selected_joint','target72_unchecked','target108_unchecked','target144_unchecked']
    valid=cert[cert.certificate_assumptions_satisfied]
    text=f'''# PhysicalTwin v11: 동일 예산의 학습·감사 재배분 결과

## 실행과 판정

새 최종 시드 16개에서 3개 order 강도와 4개 분포 변화를 교차하고 5개 감사 잡음 조건을 평가했다. 원시 성능은 {len(rows):,}행이며, 통계 단위는 조건을 먼저 평균한 시드 16개다. 실제 배터리 실험은 아니며 기존 시뮬레이터를 사용했다. v1–v10 의존 소스는 수정하지 않았다.

최종 판정은 사전 지정한 비교별로 다음과 같다. 승격은 해당 비교와 감사 계약에 한정한다.

- target108+audit36 joint t 대 기존 family joint t: {'1% 실용 향상 확인' if decisions['target108_joint_iid']['promoted'] else '1% 실용 향상 미확인'}.
- source prior 양수 대 동일 정보·비용의 prior0: {'1% 실용 향상 확인' if decisions['source_prior_selected_iid']['promoted'] else '1% 실용 향상 미확인'}. 이 대조군 승리만으로 가장 강한 target108 방식보다 낫다고 주장하지 않는다.
- 상관 조건 target72+audit72 block t: {'두 동일 예산 대조군 모두에 1% 실용 향상 확인' if decisions['target72_block6_correlated']['promoted'] else '두 동일 예산 대조군 모두에 대한 1% 실용 향상 미확인'}.

## 사전 지정한 주요 결과

차이는 후보−비교군이며 음수가 개선이다. CI는 pointwise 95%다. Holm은 iid 3개, correlated 2개 검정군마다 별도로 적용하며, 전체 프로젝트나 두 검정군 전체의 동시 보장을 주장하지 않는다. 1% 실용 향상은 candidate−0.99reference의 검정군 Bonferroni 단측 95% 상한이 0 미만이고 Holm t p가 .05 미만인 경우다. 부호검정도 별도 Holm으로 제시한다.

{table(p,['id','candidate_mean','reference_mean','relative_change_percent','ci95_low','ci95_high','p_t_holm','p_sign_holm','wins','losses','practical_simultaneous95_high','practical_confirmed'])}

## 구현한 변화와 비용

| 정책 | source fit | target fit | audit | 합계 쌍 | 독립 Gaussian 벡터 반복 |
|---|---:|---:|---:|---:|---:|
| legacy family joint/block3 | 72 | 36 | 36 | 144 | block은 3 |
| target108 joint/block3 | 0 | 108 | 36 | 144 | block은 3 |
| source prior0/selected joint | 72 | 36 | 36 | 144 | 해당 없음 |
| target72 block6 | 0 | 72 | 72 | 144 | 6 |

한 쌍은 물리 rollout 두 번이다. target108의 36쌍 prefix 후보는 이미 구입한 자료를 사용하며 추가 비용이 없다. source 후보를 target108 run에 무료로 추가하지 않는다. prior0은 동일 정보·비용의 원인 분리 대조군이므로 source72를 구입하고 무시한 비용도 계산한다. 실제 저비용 target-only와 같다고 부르지 않는다. 별도 unchecked36/72/108/144 대조군은 자기 관측 수를 모두 부담한다.

target108 family의 네 후보는 target108 gray4/gray7와 그 36쌍 prefix gray4/gray7다. target72 block6도 target72 두 후보와 36쌍 prefix 두 후보를 사용한다. 기존 물리 앵커, gray 제약, convex 배포, 12점 감사 메뉴와 v10 인증 코드를 유지했다. 새 joint-allocation 방법은 추가하지 않았다.

source prior는 target 제곱손실과 기존 ridge에 source 중심의 이차 벌점을 더한다. source geometry는 Xs.T Xs/ns이고 벌점 강도는 lambda*ntarget이다. lambda0은 기존 target fit 함수를 그대로 호출하여 수치적으로 동일하다. 양수 grid {cfg['prior_strength_grid']}에서 개발 시드 4개만 사용해 {selection['selected_positive_strength']}를 고른 후 잠갔다. final 결과로 강도나 임계값을 바꾸지 않았다. 양수/0 family는 수정 방향과 감사 할당도 달라지므로 이 비교는 전체 정책 효과이며 순수 파라미터 벌점만의 인과효과가 아니다.

## 정확도와 인증의 비용을 분리한 비교

두 등분산 Gaussian 조건의 평균:

{table(iid[iid.method.isin(keep)],['method','response_mae_kwh','pairs'])}

상관 Gaussian 조건의 평균:

{table(correlated[correlated.method.isin(['legacy_block3','target108_block3','target72_block6','target72_unchecked','target108_unchecked','target144_unchecked'])],['method','response_mae_kwh','pairs'])}

unchecked와 인증 정책은 같은 기능이 아니다. 다만 강한 unchecked 대조군의 정확도와 비용을 숨기면 인증 개선을 전체 성능 우위로 과장하게 된다. source/target/audit 예산을 함께 바꾸는 비교를 반복 수만의 순수 효과라고 해석하지 않는다.

## 감사 계약과 악성 방향 검증

joint t는 독립·공통 분산 Gaussian 측정에서만 유효하다. 36개 관측과 12점이므로 df24다. block t는 12차원 Gaussian 벡터끼리 독립이면 벡터 내부 상관·이분산을 허용한다. 세 반복 df2를 여섯 반복 df5와 비교했다. 관측 전에 계획을 정하므로 실제 잡음 종류를 보고 좋은 인증법을 골라 쓰는 oracle 정책이 아니다.

기존 beneficial 방향 외에 g=0인 near_zero와 모든 후보의 g<0인 adversarial 기하를 사전 지정했다. 뒤 두 기하에서는 잘못 채택한 양수 수정이 실제 메뉴 MSE를 악화시킬 수 있어 harm 검정이 실질적이다. 각 기하·잡음 조건은 독립 trial {cfg['calibration_trials']:,}개를 사용하지만, 방법과 기하 간에는 같은 잡음을 공유한다. 이 반복을 성능 n16에 더하지 않는다. 아래 CP 구간은 개별 비율의 pointwise 95%다.

{table(cal,['noise_mode','method','geometry','failure_rate','cp95_low','cp95_high','harm_rate','harm_cp95_high','accepted_rate','assumptions_satisfied'])}

동시 모멘트 사건 실패와 해로운 채택은 다른 사건이다. 성능의 유효 계약 {len(valid):,}행에서 모멘트 사건 실패 {int((~valid.event_contains_truth).sum())}행, 해로운 채택 {int(valid.harmful_adoption.sum())}행이 관측됐다. 성능 행은 관측을 공유하므로 독립 Bernoulli 표본으로 신뢰구간을 만들지 않았다. 위험 상계의 범위는 고정 메뉴 MSE이며, 연속영역 MAE나 실제 배터리 안전성이 아니다. t4 결과는 가정 밖 stress 진단이다.

## 정보 순서, 검증, 재현

모든 후보 fit·메뉴·관측 배분·임계값을 만든 뒤 seed별 model_locks JSON을 먼저 저장하고 나서 감사 잡음을 생성했다. 독립 연속 test bank는 배포 결정 후 생성했다. 주어진 fitting 데이터 외에 실제 mechanism, test 정답, 감사 정답을 learner나 decide API에 넘기지 않는다. 표본 구매는 policy_footprints와 query_ledger로 확인했다.

사전 핵심 검사 10개와 최종 결과 검사가 통과했다. 앵커 변화 최댓값은 {verification['max_anchor_change']}, 제약 최소 slack은 {verification['minimum_constraint_slack']:.9g}다. 최종 첫 시드와 모든 고정 기하 보정 실험을 별도 프로세스에서 재실행했다. 성능·감사 표 7개는 첫 시드에서 정확 일치하고 보정 CSV/압축 trial/계획 및 첫 model lock은 SHA256이 일치했다. 16시드 전체를 독립 재실행한 것으로 확대하지 않는다. 재현은 동일 환경에서의 코드·수치 확인이며 새로운 통계 표본이 아니다.

## 근거와 한계

기존 유효한 joint t/unknown-variance 계약은 v10/physical/core.py를 직접 참조했다. Source prior는 이번에 구현한 constrained target fit 설계이며, 새로운 일반 최적성 정리를 주장하지 않는다. Multifidelity의 비용 배분을 다룬 [Peherstorfer et al. 2016](https://dspace.mit.edu/entities/publication/f104683d-44c4-40ec-bd06-47502c5c0bfd)은 관련 선행연구지만 그 Monte Carlo 통계 추정의 보장을 이 학습기에 그대로 적용하지 않는다. [NIST의 t 신뢰구간 설명](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)과 [Hothorn 등의 동시추론](https://onlinelibrary.wiley.com/doi/full/10.1002/pst.2428)은 기존 통계적 배경이다.

실제 배터리 반복 측정, 반복 간 의존성, 비정규 잡음의 유한표본 보장, 실사용 분포 MAE 인증은 완료되지 않았다. 과거 버전과의 개선율을 누적해서 더하지 않는다. 잠긴 최종 결과를 기준으로 실패한 후보도 그대로 보존한다.
'''
    (HERE/'REPORT_KO.md').write_text(text)
    (HERE/'REPRODUCE.md').write_text('''# PhysicalTwin v11 reproduction

Use the restored energy_method_lab directory with v4/v5/v8/v9/v10 dependencies intact. CPU only, one numerical thread. Existing final files are immutable; execute refuses to overwrite them.

```bash
cd v11/physical
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B run.py --phase reproduce
```

The recorded independent-process verification used `--phase reproduce_first`, reproducing the first final performance seed and all calibration trials. Full reproduction is available through `--phase reproduce` but is not claimed as already run. Do not overwrite development, SELECTED_PARAMETERS.json, protocol_lock.json or final results.

The development run used `--phase development`, then `verify.py --phase pre`, then `run.py --phase lock`, then `run.py --phase final`. Code, protocol, prior selection and frozen dependencies were locked before final evaluation. `verify.py --phase final` checks final data and the recorded first-seed replay. `report.py` only derives decisions and reports from locked results.

Raw performance: results/per_seed.csv. Per-policy acquisition IDs: results/policy_footprints.csv.gz. Actual shared measurements: results/query_ledger.csv.gz. Pre-audit fitted models: results/model_locks/. Certificate diagnostics: results/certificates.csv and candidate_bounds.csv. Independent adverse/zero/beneficial geometry trials: results/calibration_trials.csv.gz. Final comparisons: results/primary_comparisons.csv.

These are simulated battery experiments. No cloud/GPU or hardware measurements were used. Certification is fixed-menu MSE under the declared Gaussian contracts, not a population MAE or physical safety guarantee.
''')
    print(json.dumps(dict(report='REPORT_KO.md',decisions=decisions,verification=verification['status'])),flush=True)


if __name__=='__main__':main()
