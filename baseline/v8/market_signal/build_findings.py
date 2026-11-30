from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'

def fmt(x):
    if isinstance(x,(float,np.floating)):return f'{x:.6g}'
    return str(x).replace('|','/')

def table(frame):
    cols=list(frame.columns)
    lines=['| '+' | '.join(map(str,cols))+' |','| '+' | '.join('---' for _ in cols)+' |']
    lines.extend('| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))
    return '\n'.join(lines)

def aggregate(frame,groups,metrics):return frame.groupby(groups,sort=True)[metrics].mean().reset_index()

def main():
    verification=json.loads((ROOT/'FINAL_VERIFICATION.json').read_text())
    assert verification['status']=='passed' and len(verification['reproduced_csvs'])==20
    accounting=json.loads((ROOT/'ACCOUNTING_CORRECTION_VERIFICATION.json').read_text())
    assert accounting['status']=='passed' and accounting['corrected_rows']==320
    corrected_table=json.loads((ROOT/'accounting/VERIFICATION.json').read_text())
    assert corrected_table['status']=='passed' and corrected_table['all_original_nonhistorical_fields_identical']
    cfg=json.loads((ROOT/'config.json').read_text());runtime=json.loads((R/'runtime.json').read_text())
    runtime_repro=json.loads((ROOT/'reproduction/runtime.json').read_text())
    frames={n:pd.read_csv(R/(n+'_rows.csv'),keep_default_na=False) for n in ('market','offline','sentinel','acquisition')}
    m,o,s,a=[frames[n] for n in ('market','offline','sentinel','acquisition')]
    primary=pd.read_csv(R/'primary_comparisons.csv',keep_default_na=False)
    d=pd.read_csv(R/'market_diagnostics.csv');aud=pd.read_csv(R/'sentinel_audit.csv')
    scenarios=['stable','prior_shift','same_events_law_shift','partial_law_shift','combined_prior_law_shift']
    market_names=['ridge','ridge_base_pool','ridge_noaux_pool','ridge_aux_pool','ridge_base_objective_erm','ridge_base_temporal_shrink']
    market=aggregate(m[m.method.isin(market_names)],['dataset','objective','method'],['primary_loss'])
    marketdiag=aggregate(d[d.method.isin(['ridge_base_pool','ridge_base_objective_erm','ridge_base_temporal_shrink'])],['dataset','objective','method'],['candidate_headroom','selector_gap','gate_gap'])
    panel=s[(s.operator=='strong_control')&s.current_label_budget.isin([512,2048])&s.method.isin(['mature_baseline','sentinel_eb8','sentinel_certified_erm8','supervised_all','p0_only'])]
    signal=panel.groupby(['current_label_budget','scenario','method']).expected_log_loss.mean().unstack().reset_index()
    signal=signal[['current_label_budget','scenario','mature_baseline','sentinel_eb8','sentinel_certified_erm8','supervised_all','p0_only']]
    key=['operator','scenario','current_label_budget','seed'];old=s[s.method=='sentinel_eb8'].set_index(key);new=s[s.method=='sentinel_certified_erm8'].set_index(key)
    delta=new.expected_log_loss-old.expected_log_loss
    choice=[]
    for n in [512,2048]:
        for world in scenarios:
            left=old.xs(('strong_control',world,n),level=key[:3]);right=new.xs(('strong_control',world,n),level=key[:3]);dif=right.expected_log_loss-left.expected_log_loss
            choice.append(dict(budget=n,scenario=world,changed=int((left.selected_candidate!=right.selected_candidate).sum()),improved=int((dif< -1e-12).sum()),ties=int((abs(dif)<=1e-12).sum()),worse=int((dif>1e-12).sum())))
    choices=pd.DataFrame(choice)
    cost_names=['no_query','stop_eb8_cap512','stop_certified_erm8_cap512','stop_certified_erm8_cap2048','fixed_certified_erm8_n2048','fixed_supervised_n512']
    costs=aggregate(a[(a.operator=='strong_control')&a.method.isin(cost_names)],['scenario','method'],['expected_log_loss','objective_label_price_0_1','current_label_requests','paid_but_abstained_labels'])
    thresholds=[]
    for world in scenarios:
        q=a[(a.operator=='strong_control')&(a.scenario==world)];base=q[q.method=='no_query'].expected_log_loss.mean()
        for cap in [512,2048]:
            part=q[q.method==f'stop_certified_erm8_cap{cap}'];c=part.current_label_requests.mean();gain=base-part.expected_log_loss.mean()
            thresholds.append(dict(scenario=world,cap=cap,mean_labels=float(c),mean_risk_gain=float(gain),break_even_price=float(gain*1024/c)))
    off=o[o.method.isin(['independence','history_all','oof_whole_tree_refit','oof_whole_tree_refit_scaled','oof_whole_tree_ensemble'])].groupby(['dgp','method']).final_log_loss.mean().unstack().reset_index()
    summaries=[]
    for family,part in primary.groupby('family'):
        row=dict(family=family,n=len(part))
        for field,prefix in [('adjusted_conclusion','t'),('sign_sensitivity_conclusion','sign')]:
            row.update({prefix+'_'+name:int((part[field]==name).sum()) for name in ['improved','worsened','unresolved']})
        summaries.append(row)
    summary=pd.DataFrame(summaries)
    smallprimary=primary[['family','condition','reference','difference','descriptive_low','descriptive_high','p_holm','exact_sign_p_holm','wins','ties','adjusted_conclusion']].copy()
    smallprimary['condition']=smallprimary.condition.map(lambda x: ', '.join(f'{k}={v}' for k,v in json.loads(x).items() if k not in ['event_observations','law_samples_per_class','operator']))
    text=f'''# MarketForge·SignalForge v8 설계 적용 및 재검증 보고서

## 1. 결과와 적용 판단

Signal의 인증 후 선택 변경은 이번 새 표본에서 효과가 있었다. 동일한 후보, 데이터, 상한과 label 비용을 사용하면서 인증된 후보 집합 안의 경험위험을 최소화했다. strong 완전 law shift의 n512에서는 기존 EB8의 expected log loss 1.390587이 1.279899로 줄었고 16개 seed 모두 개선했다. 부분 law shift n2048과 prior/law 동시 변화 n2048에서도 paired-t Holm과 exact sign Holm이 모두 개선을 지지했다. 따라서 p0가 정확한 Bayes인 세계 하나에만 의존한 결과는 아니다. 다만 알려진 p0와 여기 고정한 합성 세계라는 범위는 남는다. 근거: results/sentinel_rows.csv, results/primary_comparisons.csv.

Market의 새 gamma 수축은 일반 대체안으로 채택하지 않는다. synthetic MSE 평균은 기존 base_pool보다 낮았지만 그 차이는 확인되지 않았고, UCI Wh-MAE는 158.932822에서 161.166562로 악화했다. 이 방향은 연구 후보로 구현해 남기고, UCI에서 이미 강했던 기존 base/noaux pool을 보존한다. 새 방법이 단순 ridge보다 standardized MSE에서 좋다는 결과만으로 v7 개선을 주장하지 않는다. 근거: results/market_rows.csv, results/primary_comparisons.csv.

비용은 별도의 병목이다. Signal 선택 변경은 EB8의 인증 여부와 첫 중단 시점을 유지하므로 label 수를 줄이지 않는다. stable과 prior_shift의 cap512는 예측을 바꾸지 못하고 label당 가격 0.1에서 목적을 정확히 0.05 높인다. 구매 전 가치 판단은 이번에도 해결되지 않았다. 근거: results/acquisition_rows.csv.

기존 v1~v7는 변경하지 않았다. 신규 seed는 16개이고 핵심 성능 행은 {verification['total_core_rows']:,}개다. 서로 다른 행을 독립 실험으로 세지 않는다. 26개 불변식, {verification['check_count']}개 결과 검사를 통과했고 별도 process 재실행에서 20개 numerical CSV가 byte 단위로 같았다. 재현은 추가 통계 표본이 아니다.

최종 뒤 독립 검토에서 fixed_supervised acquisition 정책320행의 historical dependency metadata 오류를 확인했다. 원본의8192를 보존하고 올바른0을 별도 correction overlay로 제공한다. 예측·현재 label 비용·primary 통계에는 변화가 없다. 정정 전 보고서와 최종본을 함께 남겼다. 근거: ACCOUNTING_ERRATA.md, accounting_corrections.csv.

## 2. 무엇을 유지하고 무엇을 바꿨는가

| 부분 | 유지한 내용 | 적용한 변경 | 현재 판단 |
| --- | --- | --- | --- |
| Market 후보 | ridge를 포함하는 7개 base 방향, 동일 OOF 방향 선택, 기존 noaux/aux 대조군 | 직접 목적 ERM gamma, selection 중심의 temporal shrink gamma | UCI의 기존 gate 유지 |
| Signal 후보와 인증 | 같은 8후보, 같은 fit/audit parity, 같은 range와 empirical Bernstein 상한 | 인증집합 안에서 empirical difference 최소 선택 | 제한된 계약 아래 유효한 개선 후보 |
| Signal 세계 | stable/prior/full law 3세계와 2연산자 | partial law, combined prior/law 2세계 | 유리한 특수 세계 밖의 확인 |
| Acquisition | prefix API, 최초 인증 후 중단, cap512/2048 | 새 선택기에 같은 중단 규칙 연결 | 같은 비용에서 손실 개선, 구매 판단 미해결 |
| Offline | prior64의 강한 기준과 기존 9방법 | 알고리즘 변경 없음 | 보존·재확인 |
| 메타데이터 | v7 원본과 erratum | synthetic 학습 목적, n=0 marginal historical dependency 수정 | v8에서만 바로잡음 |

코드·설정·프로토콜·전이 의존 입력 {verification['locked_files']}개를 final 전에 hash로 고정했다. 최종을 본 뒤 gamma prior, 후보, 세계, primary 비교를 조정하지 않았다. PROTOCOL.md와 protocol_lock.json이 사전 결정의 근거다.

## 3. Market 설계와 결과

### 3.1 같은 방향에 대한 단일 변경

v7 ridge_base_pool이 고른 방향 d를 그대로 쓴다. 후보 선택에서 이긴 neural checkpoint나 anchor를 새로 고르지 않는다. 앞선 selection 구간의 gamma를 prior 중심으로 구하고, 독립된 뒤 gate의 목적함수에 이차 penalty를 더한다. prior strength 64는 고정했다. selection은 방향과 prior 중심을 함께 정하므로 prior 중심까지 독립이라고 해석하지 않는다.

상태별 gate 가중 질량을 m, 방향 크기를 c라고 할 때 penalty coefficient는 64c/m이다. c는 MSE에서 평균 d², Wh-MAE에서 평균 |d|다. 목적은 weighted mean loss + coefficient × (gamma - prior)², gamma 범위는 [0,1]이다. 응답 단위를 바꿔도 gamma가 같도록 손실과 penalty의 단위를 맞췄다. MSE는 닫힌 해, native MAE는 convex 구간의 도함수 이분법으로 구한다. 직접 ERM은 같은 방법에서 penalty를 0으로 둔 원인 분해 대조군이다.

이는 정규화 방법이며 통계적 무해성 인증이 아니다. 오래된 selection 중심이 새로운 gate 환경과 다르면 수축이 불리할 수 있다. 이번 UCI 결과가 그 위험을 제거하지 못했다는 실증 근거다. 최종 gamma의 test oracle는 학습·선택 완료 후에만 계산했다.

### 3.2 실제 손실

단위는 synthetic mse의 standardized load MSE, UCI mse의 standardized log1p(Wh) MSE, UCI Wh_mae의 Wh다. 표의 평균은 16개 seed 평균이다.

{table(market)}

새 temporal shrink 대 기존 base_pool의 synthetic 평균 차이는 -0.002796이며 t-Holm 0.5106이다. UCI standardized log-MSE 차이는 +0.001144, t-Holm 0.5578이다. UCI Wh-MAE 차이는 +2.233740 Wh, t-Holm 0.001979이지만 exact sign Holm은 0.08508로, 평균 악화와 seed별 방향에 대한 검정 강도는 구분해야 한다. 16개 중 13개 seed에서 Wh 손실이 커졌다. 기존 ridge 대비 Wh 차이는 -0.058618 Wh로 사실상 이득을 확인하지 못했다.

직접 ERM도 UCI Wh-MAE 160.929478로 기존 158.932822보다 나빴다. temporal shrink만의 penalty 선택을 원인으로 돌릴 수 없다. 기존 uncertainty penalty를 제거한 직접 손실 최적화 자체가 이 holdout에서 나쁜 방향으로 움직였다. 이 설명은 고정된 동일 방향의 대조군에 따른 해석이며 모든 데이터에서의 인과 정리로 확장하지 않는다.

### 3.3 선택 손실과 gamma 손실 분해

candidate_headroom은 ridge와 해당 pool의 hindsight best gamma 사이의 차이다. selector_gap은 고른 방향과 pool 최적 방향의 hindsight 차이, gate_gap은 실제 gamma와 선택된 방향의 hindsight 최적 gamma 차이다. test labels를 쓰는 평가 전용 분해이며 배포가능 성능 상한은 아니다.

{table(marketdiag)}

같은 후보·방향으로 selector_gap이 유지되는데 UCI Wh gate_gap은 0.528510에서 2.762249로 커졌다. 이는 이번 변경이 후보 공간 확대 문제를 해결한 결과로 볼 수 없음을 보여 준다. 다음 연구에서는 시간 변화에 대한 gate 추정의 안정성을 별도 검증해야 한다. 이번 final로 prior64를 다른 숫자로 재튜닝하지 않는다.

새 두 방법의 logical continuation updates와 추가 auxiliary labels는 0이고, 모델이 활성화되면 ridge와 해당 단일 NN 예측을 결합한다. 전체 비교 실행에서는 기존 aux/shuffled 방법까지 모두 계산했으므로 이번 전체 wall time을 새 방법 자체의 실행비용으로 읽지 않는다. UCI는 이전 한 가구 holdout의 재사용이며 외부 건물이나 미사용 시간 구간 검증이 아니다. 유한 selection criterion에 대한 과적합 위험은 Cawley와 Talbot의 선행 분석과도 일치한다.[5]

## 4. Signal의 논리적 변경과 검증

### 4.1 인증과 인증 후 순위의 분리

각 후보 k와 예정 시점 t의 paired log-loss difference에 대해 U(k,t)를 계산한다. 새 방법은 U < -1e-6인 후보를 남긴 뒤 audit empirical difference가 가장 작은 것을 고른다. 기존 EB8은 U 자체가 가장 작은 후보를 고른다. bound bank, 후보 수8, 확인시점 수5, delta'=0.05/(8×5), fit/audit 분할을 모두 유지했다. 이때 모든 실제 difference가 U 이하인 simultaneous event에서는 인증집합의 어떤 선택도 baseline 대비 조건을 만족한다. 이는 기존 uniform bound의 직접 적용이며 새 일반 정리로 제시하지 않는다.[1][2]

이 선택의 변경이 empirical loss의 일반적 우월성을 보장하지는 않는다. empirical Bernstein 상한을 최소화하는 방식에는 variance penalization의 장점이 있을 수 있다.[1] 이번 가설은 더 작은 upper를 고르느라 이미 인증된 고성능 후보를 놓치는지였다. 데이터가 달라지면 반대의 tradeoff가 생길 수 있다.

모든 prefix에서 인증집합 채택 여부와 두 방법의 bound bank가 같고, cap512/2048의 첫 중단 예산도 같음을 확인했다. 따라서 적은 label로 같은 인증을 얻었다고 주장하지 않는다. aLTT에서 사용하는 e-process나 무제한 sequential testing은 구현하지 않았다.[3]

### 4.2 더 넓힌 세계

기존 완전 law shift는 사건 E와 target Y가 독립이고 p0가 실제 target marginal이다. p0-only가 정확한 Bayes인 유리한 경우라는 점을 명시한다. 추가 partial law는 stable joint와 완전 law-shift joint의 절반씩 mixture다. p0를 유지하지만 의존성이 남는다. combined는 prior-shift joint와 해당 joint의 marginal 곱을 절반씩 섞어 prior와 조건 법칙이 함께 변한다. p0-only는 두 추가 세계에서 Bayes가 아님을 테스트했다. 이 5세계가 모든 형태의 shift를 대표하지는 않는다.

### 4.3 strong operator 결과

단위는 expected log loss nats이며 true joint는 평가에만 사용했다. 실제 learner는 scenario 이름, true joint, test labels를 입력받지 않는다. supervised_all은 동일 total current labels를 전부 fitting에 사용하는 강한 대조군이다. p0_only는 알려진 계약이라는 정보를 이용하지만 current labels를 사용하지 않는다.

{table(signal)}

완전 law shift n512에서 16/16 seed 개선이고 mean difference -0.110688, t-Holm 1.4169e-5, sign-Holm 0.000305다. 새 선택은 p0-only 10회, supervised_fit 3회, current_marginal_fit 3회여서, 특정 후보 이름을 강제로 택한 결과가 아니다. p0-only의 Bayes 위험 1.274962에 비해 새 방법의 1.279899에는 선택·추정 손실이 남는다.

partial law n2048은 -0.012101, 16/16 개선, t-Holm 0.004063, sign-Holm 0.000305다. combined n2048은 -0.015718, 15개 개선·1개 동률, t-Holm 4.8776e-7, sign-Holm 0.000488이다. 두 조건에서는 supervised_fit을 15/16회 선택했다. 이는 무조건 event를 무시하는 p0 규칙으로 바뀐 것이 아니라 인증된 후보의 순위가 바뀐 효과다.

partial law n512는 -0.036618이지만 8개 개선과 8개 동률이다. paired-t Holm 0.01819와 달리 sign Holm 0.05469여서, 작은 활성 표본의 한계를 그대로 남긴다. combined n512는 12/16에서 인증을 얻지 못했고 supervised_all의 위험 1.135765보다 새 방법의 1.488742가 높다. 인증 절차의 데이터 분할과 보수성 비용이 크므로 전체 supervised 성능을 따라잡았다고 주장하지 않는다.

{table(choices)}

전체 2operator × 5세계 × 5budget × 16seed의 800개 비교 행에서는 새 선택이 기존 EB8보다 {int((delta< -1e-12).sum())}개 개선, {int((abs(delta)<=1e-12).sum())}개 동률, {int((delta>1e-12).sum())}개 악화였다. 이 800개는 독립 표본 수가 아니다. 많은 동률은 n0 또는 작은 budget에서 둘 다 baseline을 택하기 때문이다. 고정한 후보/세계 밖의 일반 우월성 증명은 아니다.

## 5. 비용과 실제 구매량

목적함수는 expected log loss + lambda × current labels / 1024다. 표는 lambda=0.1을 쓴다. historical 8192 labels, 독립 unlabeled 2048 events, known p0는 구매 전 공통 계약이며 이 현재 label 목적의 초기 비용에 넣지 않았다. 전체 수명주기 비용이 0이라는 뜻이 아니다. historical/current/unlabeled 의존성은 row와 별도 accounting overlay를 함께 읽는다. fixed_supervised의 standalone historical requirement는0이며 원본320행의8192는 metadata 오류다.

{table(costs)}

stable과 prior_shift cap512에서 새 방법은 모두 512개를 구매하고 기권한다. 예측위험은 baseline과 같고 비용만 0.05 더한다. 이 차이의 매우 작은 t p-value는 거의 상수인 비용 항의 부동소수점 차이에서 나온 것으로, 실용적 해석은 정확한 비용 산식과 16/16 악화가 결정한다. sign Holm도 악화를 지지한다.

완전 law shift는 cap2048이어도 512개에서 모두 멈춘다. cap512의 새 비용목적 1.329899는 기존 EB8의 1.440587보다 낮지만 구매량은 같다. no_query의 2.403168보다도 낮아 이 세계에서 현재 label의 가치가 크다.

부분 law shift cap2048은 10개 seed에서 512개, 나머지 6개에서 2048개를 써 평균1088개다. combined는 4개에서512, 12개에서2048로 평균1664개다. 이 중단은 새 선택 규칙 덕분이 아니라 두 방법에 공통인 인증 도달 규칙의 효과다. prior_shift cap2048의 새 위험 0.486581은 baseline0.527638보다 낮지만 목적은 0.686581로 커진다. 예측위험 인증과 총비용 우월성을 분리해야 한다.

평균 손익분기 가격은 (baseline mean risk - policy mean risk) × 1024 / mean purchased labels로 계산했다. 평균의 비율이며 배포 시 알고리즘이 아는 값, 개별 seed 보장 또는 현실 가격이 아니다.

{table(pd.DataFrame(thresholds))}

신규 선택기의 실제 효용은 같은 비용에서 좋은 인증 후보를 고르는 데 있다. 다음 비용 개선은 구매 전 정보의 가치와 기권해도 사라지지 않는 sunk cost를 대상으로 해야 한다. 이번 결과를 본 뒤 임의의 시나리오별 구매 스위치를 추가하지 않는다.

## 6. Offline의 보존 결과

이 모듈은 알고리즘을 바꾸지 않았다. 강했던 history prior64와 OOF-refit64를 유지하고 16개 새 seed에서 같은 실험을 확인했다. 다음 표는 기술적 평균이며 v8의 새 primary hypothesis가 아니다.

{table(off)}

dependent에서는 history_all64가 여전히 강하다. null에서는 independence가 가장 낮은 평균 위험을 보였다. 128로 바꾼 refit이 64를 안정적으로 지배한다는 근거로 읽지 않는다. 좋은 기존 구조를 새 지시에 맞추기 위해 불필요하게 바꾸지 않았다.

## 7. 통계적 결론의 범위

primary는 Market6, Signal10, acquisition5의 세 family이며 각각 별도로 Holm 보정했다. 전 프로젝트에 하나의 family-wise error를 통제했다는 뜻은 아니다. 95% 구간은 보정 전 paired-t 기술 구간이다. sign test는 non-tie 차이의 방향에 대한 별도 민감도이고 paired-t의 평균 차이 검정과 같은 null이 아니다.

{table(summary)}

paired-t 기준 총 개선8, 악화3, 미해결10이다. sign Holm 기준은 개선6, 악화2, 미해결13이다. 다중 보정에서 유의하지 않은 비교를 개선으로 승격하지 않는다. synthetic와 Signal은 새 RNG 표본이고 UCI의 불확실성은 같은 고정 target sequence 위 neural randomness에 조건부다.

{table(smallprimary)}

실용성 기술 기준은 Market reference 평균의0.5%, Signal0.01 nats, acquisition0.01 nats-equivalent 감소다. p-value와 이 기준을 모두 보고하며 seed별 비독립 행을 더 큰 n으로 포장하지 않는다.

## 8. 구현·재현 확인과 남은 한계

- 불변식26개 통과. fit/audit 비간섭, 미래 label 비간섭, 동일 range/bound, 동일 stop budget, actual ridge null, gamma 단위 동치와 목적함수 최적화, 비용 의존성 등을 확인했다.
- final 결과 검사 {verification['check_count']}개 통과. core row 수, 16 seed, primary family, 인증 후보 내 최소 선택, 비용 산식, output coherence를 점검했다.
- 14,080 candidate-audit 행에서 기록된 bound 미포함은 {verification['empirical_candidate_bound_failures']}개였다. 같은8후보의 bound가 두 selector에 중복 기록되는 점을 포함하며 독립 confidence trial 수가 아니다.
- 새 certifiedERM의 baseline 대비 채택 후 expected risk 악화 행은 {verification['adopted_certified_erm_harm_rows']}개다. 관측된 0회가 미지 조건에서 위험0을 증명하지 않는다.
- final과 별도 process reproduction의 numerical CSV20개가 완전히 같다. JSON의 runtime/실행경로 차이는 성능 결과 차이로 다루지 않는다.
- 전체 final wall time은 {runtime['total_seconds']:.3f}초, reproduction은 {runtime_repro['total_seconds']:.3f}초였다. CPU/BLAS1 설정이며 GPU나 remote desktop을 사용하지 않았다. 개별 방법별 속도 우월성을 측정한 실험은 아니다.
- n=0 marginal-fit/all의 historical dependency와 synthetic training objective는 v8에서 바로잡았다. v7 원본과 ACCOUNTING_ERRATA.md는 그대로 남아 있다. 순수한 metadata 정정과 알고리즘 성능 변화는 구분한다.
- 독립 교차검토에서 v8 fixed_supervised acquisition의 historical dependency320행을 추가로 바로잡았다. 이것은 공통 제공량을 standalone 필요량으로 잘못 기록한 별개 오류다. frozen source와 numerical CSV를 수정하지 않고 원본/정정값을 나란히 제공했으며 static supervised_all과320행을 일대일 검증했다.

남는 연구 문제는 unknown p0, historical strata 확보 비용, non-iid 및 시간 변화 current joint, 외부 건물 검증, 구매 전 가치 판단이다. 새 인증 선택을 운영에 적용하려면 현재 계약을 먼저 만족해야 한다. Market은 이번 실패 방향을 추가 튜닝으로 숨기지 않고 기존 강한 gate를 유지한다.

## 9. 선행연구와 이번 기여의 수준

[1] Maurer and Pontil, 2009. Empirical Bernstein Bounds and Sample Variance Penalization. 사용한 위험 상한과 variance-sensitive selection의 선행 근거다. https://www.cs.mcgill.ca/~colt2009/papers/012.pdf

[2] Angelopoulos et al. Learn then Test. fitting과 testing의 분리 및 다중 검정 관점의 위험 제어가 이미 존재한다. 이번 인증집합 내부 선택을 그 일반 이론의 신규 발명으로 제시하지 않는다. https://arxiv.org/abs/2110.01052

[3] Zecchin, Park, Simeone, 2025. Adaptive Learn-then-Test. e-process와 early termination을 쓰는 선행연구다. 이번 코드는 finite planned looks union bound이므로 해당 anytime 절차와 구분한다. https://proceedings.mlr.press/v267/zecchin25a.html

[4] Jiang et al., 2023. ForkMerge. target validation으로 auxiliary branch를 선택·결합하는 선행연구다. 이번 Market은 branch 학습의 새 이론이 아니라 고정 작은 pool의 gamma 효과를 분리한 실험이다. https://proceedings.neurips.cc/paper_files/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html

[5] Cawley and Talbot, 2010. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. 작은 selection sample의 criterion 과적합과 holdout 재사용 해석을 제한하는 근거다. https://www.jmlr.org/beta/papers/v11/cawley10a.html

참신성은 같은 인증을 유지하면서 선택 목적을 분리한 구체적 설계, 같은 방향의 gamma 분해, 비용과 information contract를 드러낸 검증에 있다. 이를 새로운 일반 보장이나 미검증 SOTA 주장으로 확대하지 않는다.
'''
    assert '—' not in text and '*' not in text
    (ROOT/'METHODS_RESULTS.md').write_text(text)
    findings=dict(version='8.0',seeds=cfg['seeds'],core_rows=verification['core_rows'],total_core_rows=verification['total_core_rows'],
        primary_family_counts=verification['primary_families'],primary_summary=summaries,primary_comparisons=primary.to_dict(orient='records'),
        signal_all_compared_cells=dict(total=len(delta),improved=int((delta< -1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),worse=int((delta>1e-12).sum()),independent_unit='seed, not the 800 comparison rows'),
        market_means=market.to_dict(orient='records'),signal_strong_panel=signal.to_dict(orient='records'),
        signal_selection_changes=choice,acquisition_strong=costs.to_dict(orient='records'),price_thresholds=thresholds,
        tests_passed=26,verification=verification,accounting_correction=accounting,corrected_acquisition_table=corrected_table,
        final_runtime=runtime,reproduction_runtime=runtime_repro,
        preserve_v7_market_uci_gate=True,unknown_p0_tested=False,uci_external_replication=False,
        selector_changes_acquisition_counts=False,certified_erm_general_dominance_claim=False)
    (ROOT/'KEY_FINDINGS.json').write_text(json.dumps(findings,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    core={'market_rows.csv','offline_rows.csv','sentinel_rows.csv','acquisition_rows.csv'}
    inventory=[]
    for p in sorted(R.glob('*.csv')):
        frame=pd.read_csv(p,keep_default_na=False)
        inventory.append(dict(path=str(p.relative_to(ROOT)),rows=len(frame),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            role='core_performance' if p.name in core else 'prespecified_primary_comparisons' if p.name=='primary_comparisons.csv' else 'derived_or_diagnostic',reproduction_byte_identical=True))
    (ROOT/'result_inventory.json').write_text(json.dumps(dict(version='8.0',files=inventory,core_total=sum(i['rows'] for i in inventory if i['role']=='core_performance'),
        correction_overlay=dict(path='accounting_corrections.csv',rows=320,sha256=accounting['correction_sha256'],changes_primary_statistics=False),
        corrected_accounting_table=dict(path='accounting/corrected_acquisition_rows.csv',rows=2080,sha256=corrected_table['corrected_sha256'],core_performance_already_counted=True)),indent=2)+'\n')
    review=f'''# MarketForge·SignalForge v8 검토 기록

## 적용 전

v7 source/결과를 읽어 실제 병목을 확인했다. 7방향 pool, 기존 후보군·information contract, strong supervised/p0 controls와 prior64 offline 방법을 유지했다. 변경은 gamma와 인증 후 선택 규칙으로 제한했다. 설계 검토에서 Wh penalty의 차원, 동일 후보·선택 고정, 동일 인증집합·중단 예산, synthetic 학습 metadata와 n0 label dependency를 명확히 했다.

최초 구현의 26개 검사는 모두 통과했고 DEBUG.log의 전체 경로 debug도 통과했다. debug에는 합성과 UCI Wh 경로를 포함했다. 최종 이전에 source/dependency 37개를 잠갔고 이후 해당 파일은 바꾸지 않았다. 이번 v8 모듈에서는 실패한 최종 실행이나 성능 결과를 본 뒤의 구현 수정이 없었다. v7 원본과 v7의 초기 수정·erratum은 상위 보존 대상에 그대로 있다.

최종 후 독립 읽기 전용 교차검토에서 v8 fixed_supervised acquisition의 historical dependency320행 오류를 찾았다. 원인은 공통으로 제공된 historical labels8192를 standalone 필요량에 잘못 대입한 것이었다. 실제 필요량은0이며 static supervised_all과320행을 대조했다. frozen source/results/reproduction을 보존하고 별도 accounting correction overlay를 만들었다. 예측·현재 label 목적·primary 통계는 바뀌지 않는다. 정정 전 보고서, key findings, 검토 기록, inventory와 report builder를 audit_archive에 보존했다.

apply_accounting_corrections.py가 전체2080행의 별도 파생 표를 만들고 원래 historical 값과 correction flag를 함께 남겼다. 원래 표의 그 외 모든 열이 문자열 수준에서 같음을 확인했다. v7과 v8의 반복된 dependency metadata 혼동 때문에 다음 버전의 단일 cost registry를 권고하되 현재 고정 소스를 변경하지 않았다.

## 결과 검토

primary family를 6/10/5로 고정해 총21개를 계산했다. 결과를 보고 비교군을 바꾸거나 실패한 UCI Wh 결과를 제거하지 않았다. Market의 단순 ridge 대비 MSE 개선을 v7 best control 개선으로 오인하지 않았다. UCI의 base_pool158.932822 대 새161.166562 악화를 명시하고 기존 strong gate를 유지하도록 판단했다.

Signal의 full-law n512, partial-law n2048, combined n2048은 두 검정에서 지지를 받았다. partial-law n512의 t/sign 결론 차이는 숨기지 않았다. 800개 비교 행의 114개 개선과686개 동률을 800개 독립 실험으로 세지 않았다. 실제 구매 수는 기존 EB8과 같고 stable/prior512의 비용 악화도 명시했다.

## 재검증

26개 불변식, {verification['check_count']}개 결과 검사, 별도 process20CSV 완전 동일을 확인했다. 근거 파일은 TESTS_BEFORE_LOCK.log, FINAL_VERIFICATION.json, FINAL_RUN.log, REPRODUCTION.log와 results/reproduction이다. numerical CSV equality를 독립 추가 seed로 계산하지 않았다.

UCI는 재사용 holdout이고 Signal은 known p0·iid current joint라는 제한이 있다. 위험 상한은 baseline 대비 예측위험 조건을 다루며 총비용, latency 또는 arbitrary anytime 보장으로 확대하지 않았다.

## 남긴 판단

- Signal 인증집합 내부 경험위험 선택은 추가 label 없이 개선을 보인 후속 후보로 유지한다.
- Market 새 gamma는 조건별 실패를 그대로 남기며 UCI의 기존 방법을 자동 대체하지 않는다.
- Offline의 좋은 기존64 구조는 보존한다.
- 다음 연구 대상은 unknown p0, 구매 전 가치 판단, gate의 시간 변화와 외부 holdout이다. 이번 실험을 보고 이들을 사후 구현·재튜닝하지 않았다.
'''
    (ROOT/'REVIEW_LOG.md').write_text(review)
    print(json.dumps(dict(report_bytes=(ROOT/'METHODS_RESULTS.md').stat().st_size,core_rows=verification['total_core_rows'],primary_rows=len(primary),numerical_csvs=len(inventory)),ensure_ascii=False))


if __name__=='__main__':main()
