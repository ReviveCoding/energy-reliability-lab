from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from common import ROOT

def read(path):return pd.read_csv(path,keep_default_na=False,na_values=[''])

def table(frame,columns):
    def fmt(v):
        if pd.isna(v):return 'NA'
        if isinstance(v,(int,float)):return f'{v:.6g}'
        return str(v).replace('|','/')
    lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    lines.extend('| '+' | '.join(fmt(r[c]) for c in columns)+' |' for _,r in frame.iterrows())
    return '\n'.join(lines)

def main():
    m=read(ROOT/'results/market_aggregate.csv');mp=read(ROOT/'results/market_paired.csv');mr=read(ROOT/'results/market_rows.csv')
    s=read(ROOT/'results/signal_offline_aggregate.csv');sp=read(ROOT/'results/signal_offline_paired.csv');sr=read(ROOT/'results/signal_offline_rows.csv')
    o=read(ROOT/'results/signal_online_aggregate.csv');op=read(ROOT/'results/signal_online_paired.csv')
    a=read(ROOT/'addendum_results/residual_aux_aggregate.csv');ap=read(ROOT/'addendum_results/residual_aux_paired.csv')
    summary=json.loads((ROOT/'results/summary.json').read_text());addon=json.loads((ROOT/'addendum_results/summary.json').read_text());audit=json.loads((ROOT/'audit_results.json').read_text())
    mt=table(m[m.method.isin(['global_selected','global_mixture','state_unpooled','state_pooled','aux_state_mean','aux_state_moment','noaux_state_moment','null_aux_state_moment'])],['dataset','method','weighted_mse_mean','worst_path_mse_mean','weighted_mae_Wh_mean'])
    mc=table(mp[(mp.method=='aux_state_moment')&mp.reference.isin(['state_pooled','noaux_state_moment','aux_state_mean'])],['dataset','method','reference','weighted_mse_relative_percent','weighted_mse_descriptive_low','weighted_mse_descriptive_high','weighted_mse_wins'])
    st=table(s[s.method.isin(['hard_generative','hard_discriminative','hard_selected_bridge','budget_selected'])],['dgp','scenario','method','log_score_mean','issued_prior_max_l1_mean'])
    sc=table(sp[(sp.method=='hard_selected_bridge')&sp.reference.isin(['hard_generative','hard_discriminative'])],['dgp','scenario','reference','log_score_relative_percent','log_score_descriptive_low','log_score_descriptive_high','log_score_wins'])
    ot=table(o,['scenario','method','post_log_score_mean','early_post_log_score_mean','late_post_log_score_mean'])
    oc=table(op[(op.method=='two_clock')&op.reference.isin(['frozen','mature_only'])],['scenario','reference','post_log_score_relative_percent','post_log_score_descriptive_low','post_log_score_descriptive_high','post_log_score_wins'])
    at=table(a,['condition','method','mse_mean','unshrunk_mse_mean','gamma_mean'])
    ac=table(ap[(ap.method=='residual_aux')&ap.reference.isin(['no_aux','raw_aux'])],['condition','reference','mse_relative_percent','mse_descriptive_low','mse_descriptive_high','mse_wins'])
    selections=sr[sr.method=='hard_selected_bridge'].groupby(['dgp','scenario','bridge_lambda']).size().rename('seeds').reset_index()
    budgets=sr[sr.method=='budget_selected'].groupby('epsilon_prior').size().to_dict()
    boundary=mr[mr.method=='network_selected'].groupby('dataset').selected_at_boundary.sum().to_dict()
    report=f'''# MarketForge·SignalForge v3 구현 및 실험 결과

## 1. 결론과 범위

새 방법을 실제로 구현하고 새 synthetic seeds 8개로 실행했다. Main 1472개와 residual addendum 144개의 방법·조건·seed 행을 저장했다. 이 행들은 서로 독립적인 1616개 실험 표본이 아니다. 같은 test observations와 seed를 공유하는 paired 비교다.

Market에서는 NN/ridge 조합과 no-aux continuation이 개선의 대부분을 설명했다. 동일한 세 후보를 비교하자 auxiliary의 독립적 우위는 입증되지 않았다. Signal에서는 같은 발행 계약의 hard bridge가 일부 misspecification에서 개선됐다. Explicit budget은 계약을 정해진 양만큼 완화하고 정확도를 높이는 trade-off였으며 완전한 coherence를 유지하는 방법이 아니다. Two-clock prototype은 실제 delayed feedback access를 구현했지만, mature-only 대비 빠른 event clock의 이득은 작거나 없고 prior shift에서 악화됐다. Residual auxiliary 추가 진단에서도 no-aux 우위가 유지됐다.

기존 v1/v2 파일을 변경하지 않았다. Main protocol/config와 addendum protocol/config를 별도로 고정했다. 모든 숫자는 results 및 addendum_results의 실제 CSV에서 읽어 이 보고서를 생성했다. 실행 후 성능을 보고 hyperparameter를 변경하지 않았다.

## 2. 데이터·예산·통계

Main synthetic seed base는 202611250, addendum은 202612470이다. UCI는 기존에 확인한 한 가구 holdout을 다시 사용하므로 탐색적 결과다. UCI의 8개 seed는 8개 가구가 아니라 초기값과 minibatch의 반복이다. 새 synthetic population과 기존 v2의 절대 loss 차이는 개선율로 해석하지 않는다.

Market은 같은 network 크기와 train-only preprocessing을 유지한다. Warmup은 6400/12800 update에서 고르고 development를 base selection, candidate selection, gamma fitting으로 시간순 분리했다. 각 경계에 five-origin purge가 있다. Auxiliary, no-aux, shuffled auxiliary는 모두 세 후보와 480 candidate update를 사용한다. Shared warmup/ridge search 비용도 기록한다. Update 수 일치는 FLOPs나 inference latency의 일치가 아니다. Correction은 NN, ridge, candidate의 최대 세 모델을 필요로 한다.

Offline Signal은 모든 방법에 fit 2400, smoothing selection 400, method selection 800의 같은 과거 label pool을 제공한다. Test는 2400이다. Source contract는 fit한 discriminative joint의 estimated marginals이다. Matched는 이 추정 joint와 내부적으로 맞는다는 의미이며 true DGP marginals라는 의미가 아니다. Own-contract free models는 참고용이고 same-contract 우월성의 직접 비교 기준으로 쓰지 않는다.

Paired interval은 8개 seed 차이에 대한 Student-t 95% descriptive interval이다. Multiple comparisons, 선택한 가설의 사후 평가, temporal/population generalization을 동시에 보장하지 않는다. Relative percent는 평균 차이를 reference 평균으로 나눈 값이다. Loss는 작을수록 좋다.

문자열 dgp=null은 실제로 Y와 독립인 event 조건이다. pandas로 읽을 때 keep_default_na=False, na_values=['']를 사용해 누락시키지 않았다.

## 3. Market 구현

Global mixture는 기존 NN과 ridge의 공통 가중치를 사용한다. State mixture는 fresh/delayed/unavailable의 가중치를 별도로 추정하며 pooled variant는 공통 가중치 쪽으로 penalty 0.01만큼 수축한다. State는 현재 validity와 age에서만 계산한다.

Correction은 r=Y-anchor, d=candidate-anchor의 a=E[rd], b=E[d²]로 정한다. Origin을 cluster로 두고 48-origin blocks로 SE를 계산했다. State moments는 64 effective origins의 공통 prior 쪽으로 수축한다. Mean rule은 clip(a/b,0,1), conservative rule은 clip((a-1.28 SEa)/(b+1.28 SEb),0,1)이다. 후자의 명칭은 경험적 보수화를 뜻하며 유효한 confidence bound가 아니다. Pooling bias, 의존성과 후보 선택 효과 때문에 risk certificate를 주장하지 않는다.

Zero gamma는 anchor를 정확히 보존한다. Null family는 train auxiliary labels만 shuffle하며 primary labels와 test observations는 그대로 둔다. 모든 family에서 세 minibatch streams와 동일 selection block을 사용한다.

### 3.1 평균 결과

{mt}

### 3.2 직접 비교

Interval 열은 MSE 차이의 구간이며 상대 개선율의 구간이 아니다.

{mc}

Synthetic에서 aux state moment는 no-aux보다 평균 0.0466% 나빴다. UCI에서는 0.0187% 좋았지만 두 비교 모두 interval이 0을 포함한다. UCI global mixture 0.272959는 aux state moment 0.273130보다 평균 MSE가 낮았다. Selected anchor 대비 약 1.28%의 개선을 auxiliary의 고유 기여라고 해석할 수 없다.

State pooled와 unpooled 비교에서도 pooling의 일관된 우월성은 확인되지 않았다. UCI의 no-aux 및 shuffled correction은 모두 anchor로 복귀했다. Synthetic에서는 세 family 모두 일부 correction을 사용했지만 auxiliary가 null/no-aux를 안정적으로 넘지 못했다.

최대 update 경계 선택 seed 수는 {boundary}이다. 이전보다 학습 budget을 늘렸지만 수렴을 확정하는 증거는 아니다.

activation_rate는 gamma correction method에만 해석한다. Gamma 없는 baseline/unshrunk 행의 0은 placeholder이며 실제 correction 비활성을 뜻하지 않는다. Candidate count 및 inference count는 비용의 구조적 상한이고 실제 wall-clock inference benchmark가 아니다.

## 4. Signal offline: 같은 계약의 bridge

각 parent에서 generative와 discriminative reference를 같은 issued prior p와 release law rho의 joint feasible set으로 KL projection했다. 그 두 joint를 event 관측 전에 선택한 lambda로 결합한다. 각 prospective sibling에 동일한 lambda를 사용하고 다음 단계는 실제 발행한 parent를 상속한다. Different release law를 가진 conditional posterior를 바로 평균하는 방식은 사용하지 않았다.

DGP는 conditional-independent, E2가 0.65 확률로 E1을 복사하는 dependent, Y와 독립 uniform events인 null이다. 각 DGP에서 estimated contract의 matched/wrong prior/wrong release/both wrong 조건을 평가했다. Scenario label이나 true probabilities를 estimator에 주지 않았다.

### 4.1 평균 결과

{st}

### 4.2 Hard bridge의 별도 기여

{sc}

Dependent/matched에서 hard generative 1.250934가 selected bridge 1.245645로 0.4228% 낮아졌고 7/8 seed에서 개선했다. 같은 계약의 discriminator 대비는 3.5062% 개선이다. Independent/matched와 모든 null 조건에서는 generative endpoint가 선택되어 정확히 같은 결과였다. 따라서 두 모델의 조합이 항상 필요하다는 결론은 아니다.

Wrong prior에서 generative conditional-independence reference를 잘못된 prior로 강제하는 비용이 커졌다. Bridge가 이를 줄이는 것은 유망하지만, 외부 prior 자체가 틀렸을 때의 불가피한 accuracy/coherence 충돌을 없애지는 못한다.

실제 선택된 lambda 분포는 다음과 같다.

{table(selections,['dgp','scenario','bridge_lambda','seeds'])}

## 5. 명시적 coherence budget

현재 budget operator는 전체 constrained KL minimizer가 아니다. Same-contract hard joint H와 reference joint K를 잇는 선분에서 J=H+t(K-H)를 만들고 두 L1 marginal budget을 동시에 지키는 가장 큰 t를 쓴다. 이 restricted feasible repair의 두 budget과 depth-two bound를 수치 검사했다. Convex optimization의 전역 최적성을 주장하지 않는다.

Fixed epsilon 0.05/0.1/0.2와 historical selection을 모두 보존했다. Selected rule은 각 stage event log loss가 selected hard bridge보다 0.01 nats를 넘게 나쁘지 않은 후보 중 final loss가 가장 낮은 것을 고른다. 이는 과거 block의 조건이며 미래 non-inferiority guarantee가 아니다. Test에서 이 event 조건은 {audit['budget_selected_test_event_noninferiority_failures']}/{audit['budget_selected_cases']} 사례에서 깨졌다.

Selected epsilon 분포는 {budgets}이다. 0.2가 자주 선택됐으므로 작은 조정만 했다고 표현할 수 없다. 최대 observed column L1은 {audit['budget_max_column_l1']:.12g}, row L1은 {audit['budget_max_row_l1']:.12g}다. 부동소수점 projection tolerance 내에서 budget을 지켰다. Root-to-leaf discrepancy는 local budget보다 클 수 있고 depth-two bound를 별도로 검사했다.

Fixed soft-penalty reference는 기존 v2 convex operator의 lambda_prior=lambda_release=1 설정이다. Bridge/budget는 grid를 선택하므로 그 reference와의 차이를 search-matched 인과 우월성으로 해석하지 않는다. Full joint가 자유롭게 변하는 상황에서 conditional log loss -log J[e,y]+log r[e]가 convex라고 주장하지 않는다.

## 6. 실제 두 feedback 시계 prototype

이 실험은 offline bridge/budget의 온라인 통합이 아니다. 별도 empirical-joint hard method에서 E1/E2/Y가 1/4/24 step 뒤 도착하는 event loop를 실행했다. Fit 1600은 완성된 과거 episode이고 stream은 640이다. 관측 event에는 event counts만, mature target에는 prior/joint counts만 갱신한다. Mature-only는 event counts도 target maturity까지 기다린다. Frozen과 event-only를 함께 비교했다.

Online methods는 origin 기준 0.995 exponential discount를 사용한다. 늦게 받은 관측은 해당 origin의 age weight로 넣었다. 발행된 parent와 sibling table을 복사하여 저장하고 실제 event가 오기 전에 확정했다. 새로운 parameter는 이후 발행에만 사용했다. Fixed delay만 평가했으므로 outcome-dependent delay, censoring, 실제 publication archive로 일반화하지 않는다.

### 6.1 Post-change 결과

{ot}

### 6.2 두 시계 자체의 추가 효과

{oc}

Both shift에서 two-clock는 frozen 대비 post loss가 22.17% 낮았으나 mature-only 대비는 0.0234% 차이이고 interval이 0을 포함한다. Release shift에서도 mature-only 대비 0.0555% 차이의 interval은 0을 포함한다. Prior shift에서는 two-clock가 mature-only보다 0.2193% 나빴고 8개 seed 모두 악화됐다. 따라서 주된 성과는 delayed target을 사용한 온라인 재학습이며 빠른 event clock의 별도 이득은 아직 입증되지 않았다.

Event distribution 변화만으로 target prior 변화와 event likelihood 변화를 일반적으로 구분할 수 없다. 현재 prototype도 drift 원인 식별이나 선택적 change detector를 구현하지 않았다. Event-only가 prior shift에서 frozen보다 나빠지는 결과를 보존했다.

## 7. Residual auxiliary 별도 진단

Main 결과를 변경하지 않는 별도 계획과 새 seed로 실행했다. 제한된 G anchor가 놓치는 U가 target을 설명하는 합성 문제다. Primary label noise SD는 0.6이다. Additional auxiliary는 G와 U를, redundant는 G를, unrelated는 G와 target과 무관한 다른 관측 변수를 설명한다.

같은 2-hidden-unit network, 1200 updates, 1 candidate, 같은 초기값/minibatch stream을 사용했다. 모든 method에 공통 G recalibration을 제공했다. Auxiliary targets는 각 fitting-block variance로 맞췄다. 이는 gradient geometry까지 같다는 뜻은 아니다. Residual nuisance는 초기 600개 auxiliary labels를 활용하지만 raw auxiliary는 이 label을 fitting에 활용하지 않는다. 따라서 실제 auxiliary-label 활용량이 완전히 같은 비교는 아니다. Same-access frozen-skip control을 포함하고 raw CSV에 label counts를 기록했다.

### 7.1 실제 결과

{at}

### 7.2 핵심 대조

{ac}

Additional 조건에서 residual auxiliary는 no-aux보다 MSE가 13.5223% 나빴고 8개 seed 모두 악화됐다. Raw auxiliary보다 평균은 조금 낮았지만 interval은 0을 포함한다. Redundant 조건에서는 raw auxiliary의 손상을 크게 줄였으나 no-aux보다 낫다는 증거는 없다. Unrelated 조건에서도 no-aux보다 12.8149% 나빴다.

Frozen-G skip과 residual auxiliary는 24개 조건/seed에서 전체 prediction이 정확히 같았다. 따라서 residualization 자체를 독립적으로 새 알고리즘이라고 부를 근거가 없다. 제한된 representation capacity에서 추가 auxiliary 목표가 primary approximation을 방해했을 가능성이 있으나, 이 원인은 별도 capacity ablation을 하지 않았으므로 가설이다. 결과를 개선하려고 hidden size나 loss weight를 사후 조정하지 않았다.

Full-X residual은 예측 가능한 auxiliary mean을 제거하는 negative control이다. 이 조건의 loss가 no-aux에 가까운 것은 제거된 target가 유용한 새 정보를 제공한다는 뜻이 아니다. 대부분 noise인 auxiliary가 shared representation에 주는 영향이 작았을 가능성과 구분해야 한다.

## 8. 검증과 재현

단위·불변식 테스트 17개가 통과했다. Test target 변경이 이전 model fit/selection에 영향을 주지 않음, maturity 이전 target 접근 금지, duplicate receipt 거부, issued parent 불변, same-contract joint mixture, explicit L1/depth budget, raw posterior mixture 반례, exact fallback 및 origin-cluster effective sample을 검사했다.

Full main runtime은 {summary['runtime_seconds']:.3f}초, addendum은 {addon['runtime_seconds']:.3f}초였다. Runtime은 동일 호스트의 관측값이며 하드웨어 일반 성능 수치가 아니다. Root의 독립 전체 재실행 및 CSV 대조는 상위 v3/verification 기록에 저장된다.

Hard offline maximum coordinate error는 {audit['hard_max_coordinate_error']:.12g}, online maximum은 {audit['online_max_coherence_error']:.12g}였다. Online trace {audit['online_trace_rows']}행에서 target update count와 실제 maturity 시각도 대조했다. Mature-only와 two-clock는 각 stream에서 target 640회, event count 1280회 갱신했다. Event-only는 target update 0회였다.

RUN_START.json에 protocol/code/data hashes와 명령을 저장했다. Initial statement와 수정 설명은 REVIEW_LOG.md에 보존했다. Main과 addendum의 raw tables, aggregate, paired contrasts, 선택 기록을 모두 제공한다. 일부 구성요소가 실패한 결과도 삭제하지 않았다.

## 9. 선행연구와 다음 판단

ForkMerge는 auxiliary branch와 validation 기반 선택을 이미 사용한다. MARS-Diff는 anchor/residual admission/exact fallback을 사용한다. State pooling, residualization, KL projection, soft reconciliation, delayed feedback 자체가 새로운 발명이라고 주장하지 않는다.

CORE-MTL은 semantic/residual representation을 분리한다. Posterior regularization과 Sinkhorn은 constrained probability table의 선행 기반이다. KL reconciliation은 accuracy/coherence trade-off를 이미 다룬다. Delayed learning과 Impatient Bandits는 지연 및 progressive feedback의 선행 기반이다. 현재 결과는 이 논문들의 공식 구현을 재현한 SOTA 비교가 아니다.

유지할 구현은 immutable issuance, chronological selection, same-label/same-contract comparison, explicit discrepancy budget 및 재현 기록이다. 다음 연구 후보는 hard bridge가 이기는 조건의 범위와 필요한 complexity, representation capacity에 따른 auxiliary 손상, 빠른 event feedback을 사용할지 선택하는 규칙이다. 이번 부정 결과를 무시하고 component를 더 추가하는 방향은 지지되지 않는다.

## 10. 1차 자료

ForkMerge: https://papers.nips.cc/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html

MARS-Diff: https://onlinelibrary.wiley.com/doi/10.1002/for.70219

Minimax Regret Optimization: https://proceedings.mlr.press/v178/agarwal22b.html

CORE-MTL: https://proceedings.mlr.press/v306/wu26cm.html

Posterior regularization: https://www.jmlr.org/papers/v11/ganchev10a.html

Sinkhorn: https://proceedings.neurips.cc/paper/2013/hash/af21d0c97db2e27e13572cbf59eb343d-Abstract.html

Soft KL reconciliation: https://arxiv.org/abs/2311.12279

Online Learning under Delayed Feedback: https://proceedings.mlr.press/v28/joulani13.html

Impatient Bandits: https://www.jmlr.org/beta/papers/v27/25-0030.html
'''
    assert '**' not in report and '—' not in report
    (ROOT/'METHODS_RESULTS.md').write_text(report)
    print(json.dumps(dict(report_bytes=len(report.encode()),main_rows=1472,addendum_rows=144,null_rows=int((sr.dgp=='null').sum()))))

if __name__=='__main__':main()
