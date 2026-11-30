"""Read-only analysis of locked final outputs; writes reports only."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,datetime
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent

def read(name):return json.loads((ROOT/name).read_text())

def markdown(frame):
    cols=list(frame.columns)
    def cell(x):
        if isinstance(x,(float,np.floating)):return f'{x:.6g}'
        return str(x).replace('|','/')
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+
                     ['| '+' | '.join(cell(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)])

def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def main():
    p=read('protocol.json');sel=read('development/selection.json');ver=read('VERIFICATION.json')
    review=read('INDEPENDENT_REVIEW.json');pre=read('PRECHECK.json')
    d=pd.read_csv(ROOT/'results/policy_rows.csv');primary=pd.read_csv(ROOT/'results/primary_comparisons.csv')
    overall=pd.read_csv(ROOT/'results/overall_summary.csv');cells=pd.read_csv(ROOT/'results/policy_summary.csv')
    exp=pd.read_csv(ROOT/'results/exploratory_comparisons.csv')
    diag=pd.read_csv(ROOT/'results/common_state_prediction_rows.csv')
    decomposition=[]
    for delay in p['delays']:
        tab=overall[overall.label_delay==delay].set_index('method')
        for reference in ['frozen_v10','early_anchor','refit_v9','v11_combined','fixed_certified','fixed_supervised']:
            diff=tab.loc['v12']-tab.loc[reference]
            decomposition.append(dict(delay=delay,reference=reference,J_difference=diff.objective,
                terminal_risk_difference=diff.expected_log_loss,label_cost_difference=diff.label_cost,
                waiting_loss_difference=diff.waiting_loss,labels_difference=diff.current_label_requests,
                batches_difference=diff.response_batches))
    dec=pd.DataFrame(decomposition);dec.to_csv(ROOT/'results/cost_decomposition.csv',index=False,float_format='%.17g')
    choices=d[d.method=='v12'].groupby(['label_delay','outer_plan','inner_plan']).size().reset_index(name='cases')
    choices.to_csv(ROOT/'results/selected_plan_counts.csv',index=False)
    errors=[]
    for key,g in diag.groupby(['delay','stage']):
        for prediction in ['predicted_raw','predicted_calibrated']:
            e=g[prediction]-g.target_difference
            errors.append(dict(delay=int(key[0]),stage=key[1],prediction=prediction,n_rows=len(g),
                independent_seeds=int(g.seed.nunique()),MAE=float(e.abs().mean()),RMSE=float(np.sqrt((e*e).mean())),bias=float(e.mean())))
    errors=pd.DataFrame(errors);errors.to_csv(ROOT/'results/prediction_error_summary.csv',index=False,float_format='%.17g')
    local=[]
    for (op,sc,delay),g in cells.groupby(['operator','scenario','label_delay']):
        z=g.set_index('method')
        for ref in ('frozen_v10','v11_combined','fixed_certified'):
            a=z.loc['v12'];b=z.loc[ref]
            local.append(dict(operator=op,scenario=sc,delay=int(delay),reference=ref,J_difference=a.objective-b.objective,
                risk_difference=a.expected_log_loss-b.expected_log_loss,label_cost_difference=a.label_cost-b.label_cost,
                waiting_difference=a.waiting_loss-b.waiting_loss,labels_difference=a.current_label_requests-b.current_label_requests))
    local=pd.DataFrame(local);local.to_csv(ROOT/'results/cell_cost_decomposition.csv',index=False,float_format='%.17g')
    passed=bool(primary[primary.delay==0].passed.all())
    selection_rows=pd.DataFrame([dict(delay=int(k),**v) for k,v in sel.items()])
    transfer=[]
    for delay in p['delays']:
        selected=sel[str(delay)]
        final=dec[(dec.delay==delay)&(dec.reference=='early_anchor')].iloc[0]
        transfer.append(dict(delay=delay,kappa=selected['kappa'],enabled=selected['enabled'],
            selection_candidate_minus_anchor=selected['selection_J']-selected['anchor_selection_J'],
            final_candidate_minus_anchor=float(final.J_difference)))
    runtimes={k:read(k+'/runtime.json')['seconds'] for k in ['development','results','reproduction']}
    findings=dict(project=p['project'],version='v12',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        default_replacement_passed=passed,primary=primary.to_dict('records'),
        selected_configurations=sel,selection_to_final_transfer=transfer,
        overall=overall.to_dict('records'),cost_decomposition=dec.to_dict('records'),
        selected_plan_counts=choices.to_dict('records'),prediction_diagnostics=errors.to_dict('records'),
        exploratory_ablation_comparisons=exp.to_dict('records'),
        prechecks=pre['passed'],final_checks=ver['passed'],independent_review=review,
        execution_seconds=runtimes,final_actual_new_seeds=16,final_actual_new_cases=160,
        calibration_new_seeds=32,selection_new_seeds=16,reused_training_seeds=96,
        live_truth_or_future_input=False,new_value_model_fitting=True,new_forecast_candidate_algorithm=False,
        historical_label_bank=8448,incremental_J_excludes_historical_and_offline_development_labels=True,
        baseline_offline_training_budget_matched=False,
        scope='Conditional synthetic new-seed evidence; no external real-data validation; no cost confidence theorem.',
        scientific_source_changed_after_lock=False,final_results_used_for_retuning=False)
    findings['material_interpretation']={
        'delay96_main_mechanism':'129/160 cases choose direct512; exact final risk and waiting loss equal fixed-certified while requests fall512 to426.4. Latency-aware complete-plan choice drives the gain.',
        'weak_prior_delay0_remaining_failure':'versus v11 J worsens by about0.016571; labels488 to374; three of16 cases stop uncertified at32, versus zero forv11.',
        'guard_evidence':'delay0/24 selected kappa0; delay96 kappa0.1-minus0 J is about-0.0000195, exploratory p.872. Guard benefit is not established.',
        'calibration_evidence':'Final common-state RMSE is slightly worse after residual-mean correction in all six stage/delay groups; inner MAE improves. No generic prediction-accuracy improvement claim.'}
    (ROOT/'KEY_FINDINGS.json').write_text(json.dumps(clean(findings),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    primarytable=primary[['delay','reference','candidate_mean','reference_mean','difference','ci95_low','ci95_high','p_holm','wins','ties','losses','practical_mean_improvement','passed']]
    notable=local[(local.delay==0)&(local.reference=='v11_combined')]
    result='사전등록된 기본 교체 기준을 통과했다.' if passed else '사전등록된 기본 교체 기준을 통과하지 못했다. 최종 결과를 보고 정책이나 벌점을 다시 바꾸지 않았다.'
    txt=f'''# SignalForge-QX-Acquire v12 실험 보고서

## 1. 결론과 평가 범위

{result}

가장 분명한 성과는 delay96에서다. J는1.119985로 v11의1.130891보다0.010906 낮아 해당 사전등록 비교의 통계 및 평균 실용마진을 통과했다. frozen-v10보다도0.027420 낮았다. 반면 delay0에서는 v11 대비 평균 개선0.001175가 유의하지 않았고, 모든 강한 대조를 넘는 기본정책 교체는 성립하지 않았다.

delay96에서 fixed-certified 대비 개선0.008359와 fixed-supervised 대비 개선0.004663도 관측되었으나 두 비교 모두0.01 실용마진 미달이다. fixed-supervised 비교의 t Holm p는0.00752, sign Holm p는0.07681이며16seed 중12승4패였다. 평균 개선 근거와 일관된 seed별 우위를 구별해야 한다.

판정 대상은 cap512, delay0에서 새 정책과 frozen-v10, refit-v9, v11-combined, fixed-certified, fixed-supervised의 다섯 비교다. 비교마다 seed 단위 J가 통계적으로 감소하고 평균 감소량이 기존 절대 기준0.01 이상이어야 기본 교체를 허용했다. delay24와96은 각기 별도로 사전등록한 스트레스 검정군이며, 세 지연을 합친 하나의 다중검정 보장을 주장하지 않는다.

새 final16seed에서 관측160조건과 기존 인증을 실제 생성했다. 서로 다른 정책은 같은 생성 관측의 등록 prefix를 재사용하는 공통 경로 평가를 했다. 따라서 새 관측 생성과 정책 replay가 함께 들어간 실험이다. 외부 실제 자료나 실제 인력 라벨링 서비스 실험은 아니다. 각 seed 안의 두 operator와 다섯 scenario는 상관된 열 조건이므로 독립 표본수는160이 아닌16이다.

## 2. 무엇을 바꿨는가

v11은 다음 prefix의 위험 감소를 추정한 뒤 다시 선택했다. v12는 소수의 완결된 구매정책이 서비스 horizon 전체에서 내는 비용을 예측한다. n0에서 선택하는 경로는 기존 frozen-v10 조기서비스, 즉시종료, 단일128, 단일512, 32개 probe 후 제한된 후속선택의 다섯 가지다. probe 뒤에는 현재32개에서 종료하거나128/512로 한 번 이동하거나 frozen-v10의 원래 후속경로를 따른다.

정책별 실제 목적값은 다음과 같다.

J(pi) = sum_j[(segment_end_j - segment_start_j) R(snapshot_j)] / 1024 + 0.1 N(pi) / 1024.

학습 target은 이 전체 J에서 같은 시작 상태의 anchor 전체 J를 뺀 값이다. 두 번 요청하면 두 번의 실제 대기 구간을 모두 계산하고, 중간에 인증하지 못하거나 최종적으로 baseline에 머물러도 구매한 라벨은 전부 청구한다. 미래의 실제 위험은 오프라인 target과 사후 평가에만 들어가며 runtime 함수에는 관측 feature, 등록 prefix 공급자, 알려진 지연, 잠긴 모델만 전달한다.

값 회귀는 가중하지 않은 ridge50이다. 독립 calibration의 target-minus-prediction 평균을 더해 편향을 보정하고, 중심화 잔차 RMSE에 kappa를 곱한 패널티를 더한다. 보정된 비용 차이와 패널티의 합이0보다 작을 때만 anchor에서 벗어난다. 이 패널티는 경험적 예측오차를 반영하는 장치다. 확률적 비용 신뢰구간이나 성능 악화 방지 정리는 아니다.

기존의 유효한 변경인 조기서비스는 유지했다. 새 fitted forecast를 만들면 해당 paid prefix의 원래 인증을 새로 요구하고, 라벨을 기다리는 동안에는 이미 인증된 불변 snapshot을 서비스한다. 기존8후보와0/32/128/512/2048의 다섯 planned look에 대한 delta 배분0.05/40은 그대로다. 실제 구매 상한512에서는2048 look을 쓰지 않지만 유리하게 alpha를 재분배하지 않았다.

## 3. 학습과 선택의 분리

기존96seed의 saved forecast/certificate 경로를 명시적으로 재사용했다. 각 원본 파일 안에서 seed 순서의 짝수48개는 probe 이후 가치모델에, 홀수48개는 n0 전체정책 가치모델에 사용했다. 그러므로 외부 모델의 probe target을 만든 후속정책은 그 외부 target의 seed로 학습하지 않았다.

새32seed는 앞16개를 내부 잔차보정, 뒤16개를 외부 잔차보정에 사용했다. 이어 별도의 새16 selection seed로 delay별 kappa를0/0.1/0.25/0.5 중 선택했다. 정확한 동률에서는 큰 kappa를 택했다. 선택 평균 J가 조기서비스 anchor보다 낮지 않으면 anchor로 복귀하도록 사전등록했다. 별도의 새16 final seed는 코드와 모델, 선택 설정 hash를 잠근 뒤 생성했다.

{markdown(pd.DataFrame(transfer))}

위 표의 selection과 final은 각각 다른16seed다. selection의 우위가 final로 옮겨갔는지를 직접 볼 수 있지만, 이 관찰로 다시 kappa를 고르지 않았다. 기존 baseline들은 동결된 controller다. 최종 runtime의 관측 및 역사 bank는 같지만 새32 calibration 노출은 v12의 추가 개발자료이므로 오프라인 개발 라벨 수까지 맞춘 비교는 아니다.

실행 provenance의 한 필드는 별도로 정정했다. 잠긴 TRAINING_PROVENANCE.json의 forecast_candidates_retrained:false는 표현이 너무 넓다. 후보 알고리즘과 hyperparameter는 그대로지만, 새 calibration32/selection16/final16seed에서는 각 prefix의 원래 even-label fitting과 odd-label audit를 실제로 다시 실행해 current-fitted 후보를 새로 추정했다. 재사용한 것은 기존96seed의 값 학습용 경로다. 원 잠금 파일은 보존하고 PROVENANCE_ERRATA.json에 실제 실행과 정정을 기록했다. 수치나 정책을 변경한 정정은 아니다.

## 4. 사전등록 최종 비교

{markdown(primarytable)}

차이는 v12-minus-reference이므로 음수가 유리하다. p_holm은 지연별 다섯 비교 안에서 보정한 양측 paired t 검정이다. exact sign 검정 결과도 primary_comparisons.csv에 보존했다. 표의95% 구간은 점별 평균차이 구간이며 다중검정 동시구간이 아니다. practical_mean_improvement는 평균차이가-0.01 이하인지를 나타낸다. 그 표시만으로 실제 모집단 향상이0.01 이상이라고95% 신뢰도로 입증한 것은 아니다.

## 5. 위험, 라벨비, 대기손실 분해

J = terminal risk + label cost + waiting loss로 분해했다. waiting loss는 episode-average risk에서 terminal risk를 뺀 값이다. 중간 snapshot이 최종 snapshot보다 실제 위험이 낮으면 음수가 가능하므로 항상 양수인 시스템 지연비라는 해석은 피해야 한다.

{markdown(dec)}

새 방식이 개선한 부분은 terminal risk 자체인지, 적은 구매인지, 서비스 시작이 빨라진 효과인지 이 분해로 구별해야 한다. fixed512는 한 번의 응답으로 모든 라벨을 받으므로 지연이 커질수록 강한 대조가 된다. v12가 sequential anchor보다 낫더라도 단일배치 대조를 이겼다는 결론은 별도 비교가 통과해야 한다.

## 6. 실제 선택 경로와 약한 사전분포 문제

{markdown(choices)}

각 지연의 총 조건수는160이다. 다음 표는 delay0에서 v11 대비 열 조건의 변화를 보여준다.

{markdown(notable)}

핵심 잔여 실패는 weak prior-shift다. delay0에서 v11의 평균488라벨을 v12가374개로 줄였으나 terminal risk가0.027703 악화되어 J도0.016571 나빠졌다. v12는16seed 중3개가32개에서 인증 없이 멈췄고, v11은 해당 조기종료가0개였다. 반대로 weak same-events-law-shift에서는216라벨을 줄여 J가0.016106 좋아졌으며 weak stable에서도126라벨을 줄여0.012305 좋아졌다. 전체 평균에서 과잉구매를 줄인 개선과 weak prior-shift의 과소구매 악화가 상쇄되는 구조다.

prior-shift와 same-events-law-shift는 n0의 관측이 같도록 구성한 조건이다. 독립 검토에서 모든 seed/operator/delay의 첫 선택이 같다는 점을 확인했다. 따라서 n0에서 숨은 scenario를 알아냈다는 주장은 할 수 없다. probe32가 선택되었을 때만 paid 라벨의 현재 audit/fit 통계로 이후 경로를 달리 정할 수 있다. weak-prior의 구매 증가 또는 early abandonment 감소는 해당 조건의 실제 J 및 risk와 함께 평가해야 한다.

## 7. 조기서비스와 지연 반영의 별도 대조

{markdown(exp[['delay','candidate','reference','difference','p_unadjusted','wins','ties','losses']])}

early_anchor와 frozen_v10은 구매 prefix, 응답 횟수, 최종 forecast가 정확히 같은 대조다. v12와 v12_no_early도 동일한 구매 trace에서 기다리는 동안의 서비스 snapshot만 바꾼다. 이 두 비교가 조기서비스의 직접 효과다.

v12_latency_blind는 delay0에서 선택한 설정과 가치모델, anchor의 delay0 결정을 사용하면서 실제 서비스 계산에는 해당 지연을 청구한다. 따라서 서비스시간을 가치판단에 넣는 효과를 본다. v12_guard0은 사전학습된 kappa0 내부/외부 모델을 일관되게 쓰고, v12_no_probe는 동일한 외부 값 모델에서 probe 선택지만 제거한다. 이 ablation들은 사후 기본정책 교체에 쓰지 않았다. 위 검정은 탐색적이며 별도 다중검정 보정은 하지 않았다.

delay96에서는160조건 중129개가 직접512 배치를 선택했다. latency_blind 대비 J 차이-0.021215는 뚜렷했지만, 조기서비스 ablation은 정확히0이고 kappa0.1 대비 kappa0의 이득은 약0.000020, p=0.872에 그쳤다. 따라서 이번 큰 지연 성과의 주된 근거는 완결정책의 지연비용을 반영해 배치를 크게 만든 결정이다. 불확실성 패널티나 새로운 probe 판단이 주된 개선 원인이라고 주장할 수 없다.

## 8. 공통 상태의 예측오차

{markdown(errors)}

모든 case의 같은 n0 또는 n32 상태에서 완결정책 비용차이를 평가했다. 실제 방문한 상태만 비교하여 생길 선택 편향을 피한 진단이다. 각 행의 예측 개수는 독립 표본수가 아니며 독립 seed는16이다. raw와 calibrated는 같은 모델의 편향보정 전후다. v11의 one-step gain과 target 정의가 다르므로 이 표를 v11 gain 회귀보다 정확해졌다는 직접 증거로 사용하지 않는다. 불확실성 패널티가 실제 행동과 J에 도움이 되는지는 위 guard0 대조로 확인한다.

실제 final의 여섯 stage/delay 조합 모두에서 잔차 평균보정 후 RMSE는 조금 나빠졌다. 내부 n32의 MAE는 줄었지만 외부 n0의 MAE는 일관되게 좋아지지 않았다. 보정 기법의 보편적 정확도 개선은 확인되지 않았으며, 이 실패를 그대로 남겼다.

## 9. 검증과 재현

개발 전 사전검사 {pre['passed']}개, 최종검사 {ver['passed']}개를 통과했다. 실제 첫 final seed {p['test_seeds'][0]}의 관측과 인증을 새로 생성하여 모든 수치, metadata, case, policy trace가 일치함을 확인했다. 저장된 학습/보정 경로에서 값 모델 전체를 다시 학습하여 잠긴 모델과 정확히 일치함을 확인했다.

별도 reviewer는 policy runtime 함수를 import하지 않고 모든 {review['checked_non_supervised_paths']}개 일반정책 trace와 {review['checked_supervised_rows']}개 supervised row의 목적값을 다시 계산했다. 최대 절대 계산차이는 {review['maximum_independent_arithmetic_error']:.3g}였다. 미래/미성숙 snapshot 서비스 위반은 {review['paid_prefix_future_violations']}건이다.

최종 감사행 {ver['audit_rows']}개 중 비어 있지 않은 bound는 {ver['nonempty_bounds']}개이며 관측된 bound 실패는 {ver['observed_bound_failures']}건이었다. 인증정책의 관측된 최종 risk harm row는 {ver['observed_certified_final_harm_rows']}개, 서비스 harm segment는 {ver['observed_certified_service_harm_segments']}개였다. 실패0건은 모집단 실패확률0을 뜻하지 않는다.

실행 시간은 개발 {runtimes['development']:.2f}초, final {runtimes['results']:.2f}초, 첫 seed 실제 재생성 {runtimes['reproduction']:.2f}초다. CPU에서 BLAS/OpenMP thread1로 실행했다. v1-v11은 읽기 전용 의존성이고 소스/모델 hash를 확인했다.

## 10. 비용 계약과 해석 한계

J는 새 runtime 구매라벨만0.1/1024 단가로 청구한다. 역사 channel8192와 독립 p0 추정256, 합8448개는 별도 bank로 기록하며 J에 다시 청구하지 않았다. 오프라인 값 학습, calibration, selection의 개발자료도 J 밖이다. 모든 구매를 총계로 합친 cold-start 비용의 우월성을 뜻하지 않는다.

fixed_supervised의 역사라벨0 metadata는 terminal predictor fitting의 요구량이다. 지연 중에는 다른 방법과 동일한 역사 baseline을 서비스하는 조건을 물려받았다. 따라서 지연이 있는 실험 전체를 역사자료 없이 수행했다고 해석하면 안 된다. 이 warm-start 조건을 INDEPENDENT_REVIEW.json에도 명시했다.

방법론상 성과는 완결정책의 비용을 직접 학습하고 학습된 후속정책의 자기평가를 피하도록 seed 역할을 분리하며, 기존 인증계약을 유지한 채 anchor 이탈을 제한하는 구현이다. 이것만으로 새로운 인증 정리, 전역 최적 구매정책, 모든 지연이나 실제 배포분포에서의 우월성이 확보되는 것은 아니다. 최종 수치가 통과한 비교와 통과하지 못한 비교를 함께 보존했다.

## 11. 선행연구와 관계

Adachi et al. (AISTATS2024)은 batch 크기에 따른 비용과 속도의 동적 교환관계를 다룬다. v12는 그 문제의식을 유한 certificate prefix와 실제 서비스 horizon으로 구체화했으며 논문의 quadrature 알고리즘을 구현했다고 주장하지 않는다.

Laroche et al. (ICML2019)의 SPIBB는 불확실성이 큰 상태에서 baseline에 의존하는 정책개선과 별도의 이론적 보장을 제시한다. v12의 anchor 복귀는 개념적으로 관련되지만 ridge 잔차 패널티가 SPIBB의 보장 조건을 충족한다는 주장은 없다.

Cawley and Talbot (JMLR2010)은 유한 선택자료에서 모델선택 자체의 과적합을 다룬다. v12는 내부/외부 학습, 보정, 선택, final seed를 분리했지만16selection의 불확실성이 사라진 것은 아니다.

1. https://proceedings.mlr.press/v238/adachi24b.html
2. https://proceedings.mlr.press/v97/laroche19a.html
3. https://www.jmlr.org/papers/v11/cawley10a.html

## 12. 근거 파일

protocol.json, source_lock.json, policy_lock.json: 사전 계약과 잠금.

development/TRAINING_PROVENANCE.json, training_policy_targets.csv, calibration_residuals.csv, selection_rows.csv, selection.json: 자료 역할과 선택 근거.

results/evaluation_raw_observations.json.gz, evaluation_cases.json.gz, evaluation_audit_rows.csv, policy_traces.json.gz, policy_rows.csv, per_seed.csv, primary_comparisons.csv: 새 관측부터 최종 검정까지의 원자료.

results/cost_decomposition.csv, cell_cost_decomposition.csv, selected_plan_counts.csv, common_state_prediction_rows.csv, prediction_error_summary.csv: 구조적 결과 분석.

PRECHECK.json, VERIFICATION.json, INDEPENDENT_REVIEW.json, reproduction/: 유효성 검사와 첫 seed 실제 재생성.

PROVENANCE_ERRATA.json: 원 잠금 metadata를 보존한 후보 재추정 실행 사실의 명확화.
'''
    (ROOT/'REPORT_KO.md').write_text(txt)
    reproduce='''# 재현 안내

Python은 -B와 PYTHONDONTWRITEBYTECODE=1을 사용한다. BLAS/OpenMP thread는1로 고정한다. 모든 v1-v11 의존성과 v12 scientific source/model lock을 보존한다. 기존 결과 디렉터리에 덮어쓰는 실행은 거절한다.

```bash
cd /workspace/scratch/175692e40ad2/work/energy_method_lab/v12/signal
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python -B run_v12.py reproduce --output reproduction_check_001
python -B run_v12.py evaluate --output results_check_001
python -B verify_v12.py final
python -B review_v12.py
```

첫 두 명령은 원 관측·후보 fitting·원 인증을 seed에서 실제로 다시 생성한다. 저장된 case만 불러와 정책을 돌리는 명령이 아니다. reproduction은 첫 final seed 한 개, evaluate는 잠긴 final16seed 전부를 생성한다. 생성된 policy_rows.csv는 원 results의 대응 seed와 비교할 수 있다. verify_v12.py final은 전달된 원 results/reproduction을 대상으로 모든 값 회귀모델을 저장된 학습/calibration 자료에서 재학습하여 정확히 일치하는지도 검사한다.

최초 개발부터 전체를 재실행하려면 기존 산출물을 덮어쓰지 않는 별도의 전체 프로젝트 복사본에서 v12/signal의 소스와 protocol만 둔 상태로 다음 순서로 실행한다. 상대 의존성은 v1-v11 원본과 동일해야 한다.

```bash
python -B verify_v12.py
python -B run_v12.py freeze
python -B run_v12.py development --output development
python -B run_v12.py evaluate --output results
python -B run_v12.py reproduce --output reproduction
python -B verify_v12.py final
python -B review_v12.py
python -B report_v12.py
```

development는 재사용96seed에서 모델을 새로 학습하며 새32 calibration과 새16 selection 관측을 실제 생성한다. selection이 저장되고 model lock이 완성되기 전에는 final 실행이 허용되지 않는다. source_lock은 signal_v12.py, run_v12.py, verify_v12.py, protocol.json과 inherited source/model hashes를 고정한다. review_v12.py/report_v12.py는 정책 결정을 하지 않는 산술검증 및 보고 코드다.

표본수는 final16seed다. 각 seed의10조건 및 여러 정책을 독립 표본으로 세지 않는다. 실제 외부 관측자료 검증은 포함하지 않는다.
'''
    (ROOT/'REPRODUCE.md').write_text(reproduce)
    (ROOT/'REPORT_MANIFEST.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        reports=['REPORT_KO.md','KEY_FINDINGS.json','REPRODUCE.md'],uses_final_for_retuning=False,
        generated_figures_or_previews=False),ensure_ascii=False,indent=2)+'\n')
    print('Reports written. Default replacement passed: '+str(passed))

if __name__=='__main__':main()
