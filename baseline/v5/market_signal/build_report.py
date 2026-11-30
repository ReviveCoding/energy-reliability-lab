"""Create the Korean narrative from frozen result CSVs without opening a preview."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np,pandas as pd
from common import ROOT


def table(headers,rows):
    def text(v):
        if isinstance(v,(float,np.floating)):
            return '해당 없음' if not np.isfinite(v) else f'{v:.6f}'
        return str(v).replace('|','/')
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(text(x) for x in row)+' |' for row in rows])


def read(name):return pd.read_csv(ROOT/'results'/name,keep_default_na=False)


def main():
    market=read('market_aggregate.csv');mp=read('market_paired.csv');offline=read('offline_aggregate.csv');op=read('offline_paired.csv')
    online=read('online_aggregate.csv');onp=read('online_paired.csv');info=read('information_aggregate.csv');ip=read('information_paired.csv');rawon=read('online_rows.csv')
    runtime=json.loads((ROOT/'results/runtime.json').read_text());audit=json.loads((ROOT/'audit_results.json').read_text());rep=json.loads((ROOT/'reproduction.json').read_text())
    def mvalue(dataset,objective,method):return float(market[(market.dataset==dataset)&(market.objective==objective)&(market.method==method)].iloc[0].primary_loss_mean)
    method_list=['full_X_ridge','global_mixture_cap12800','global_mixture_cap51200','profile_aligned_anchor','absolute_aux__full_step_oof','absolute_aux__shrink_profile_oof','absolute_noaux__shrink_profile_oof','paired_aux__full_step_oof','paired_aux__shrink_profile_oof','paired_shuffled__shrink_profile_oof']
    market_table=table(['방법','합성 standardized MSE','UCI standardized log-MSE','UCI Wh-MAE'],[[m,mvalue('synthetic','mse',m),mvalue('uci_appliances','mse',m),mvalue('uci_appliances','Wh_mae',m)] for m in method_list])
    matched=mp[mp.method.str.endswith('shrink_profile_oof')&mp.reference.str.endswith('full_step_oof')]
    matched=matched[matched.method.str.split('__').str[0]==matched.reference.str.split('__').str[0]]
    selector_table=table(['데이터/목적','family','profile−full-step','기술적 95% 구간','개선/동일 seeds'],[[f'{r.dataset}/{r.objective}',r.method.split('__')[0],float(r.primary_loss_difference),f'[{r.primary_loss_descriptive_low:.6f}, {r.primary_loss_descriptive_high:.6f}]',f'{int(r.primary_loss_wins)}/{int(r.primary_loss_ties)}'] for r in matched.itertuples()])
    aligned=mp[(mp.method=='profile_aligned_anchor')&(mp.reference=='global_mixture_cap51200')]
    aligned_table=table(['데이터/목적','정렬 anchor−기존 anchor','상대 변화 %','기술적 95% 구간'],[[f'{r.dataset}/{r.objective}',r.primary_loss_difference,r.primary_loss_relative_percent,f'[{r.primary_loss_descriptive_low:.6f}, {r.primary_loss_descriptive_high:.6f}]'] for r in aligned.itertuples()])
    off=offline[offline.contract_source=='independent_reserve']
    offline_table=table(['방법','independent','dependent','null'],[[m]+[float(off[(off.method==m)&(off.dgp==d)].iloc[0].final_log_loss_mean) for d in ['independent','dependent','null']] for m in ['independence','global_all','global_holdin','history_stagewise_all','history_stagewise_holdin','history_final_holdin','whole_tree_stagewise','whole_tree_final']])
    delta=op[(op.contract_source=='independent_reserve')&(((op.method=='history_final_holdin')&(op.reference=='history_stagewise_holdin'))|((op.method=='whole_tree_final')&op.reference.isin(['history_stagewise_all','whole_tree_stagewise','global_all'])))]
    offline_diff=table(['DGP','비교','차이','기술적 95% 구간','개선/동일 seeds'],[[r.dgp,r.method+' − '+r.reference,r.final_log_loss_difference,f'[{r.final_log_loss_descriptive_low:.6f}, {r.final_log_loss_descriptive_high:.6f}]',f'{int(r.final_log_loss_wins)}/{int(r.final_log_loss_ties)}'] for r in delta.itertuples()])
    onrows=[]
    for scenario in sorted(online.scenario.unique()):
        a=online[(online.scenario==scenario)&(online.method=='mature_joint')].iloc[0]
        b=online[(online.scenario==scenario)&(online.method=='spectral_joint')].iloc[0]
        p=onp[(onp.scenario==scenario)&(onp.method=='spectral_joint')&(onp.reference=='mature_joint')].iloc[0]
        onrows.append([scenario,a.post_log_loss_mean,b.post_log_loss_mean,p.post_log_loss_difference,f'[{p.post_log_loss_descriptive_low:.6f}, {p.post_log_loss_descriptive_high:.6f}]'])
    online_table=table(['조건','matured 및 두 joint-set','spectral','spectral−matured','기술적 95% 구간'],onrows)
    strong=info[(info.operator=='strong_control')&(info.law_samples_per_class==2048)&(info.pending_observations==2048)]
    info_table=table(['조건','matured baseline','spectral','stable-law gate','agnostic gate'],[[s]+[float(strong[(strong.scenario==s)&(strong.method==m)].iloc[0].expected_log_loss_mean) for m in ['mature_baseline','spectral','joint_set_stable','joint_set_agnostic']] for s in ['stable','prior_shift','same_events_law_shift']])
    infod=ip[(ip.operator=='strong_control')&(ip.law_samples_per_class==2048)&(ip.pending_observations==2048)&(ip.method=='joint_set_stable')&(ip.reference=='mature_baseline')]
    info_diff=table(['조건','gate−baseline','상대 변화 %','기술적 95% 구간','개선/동일 seeds'],[[r.scenario,r.expected_log_loss_difference,r.expected_log_loss_relative_percent,f'[{r.expected_log_loss_descriptive_low:.6f}, {r.expected_log_loss_descriptive_high:.6f}]',f'{int(r.expected_log_loss_wins)}/{int(r.expected_log_loss_ties)}'] for r in infod.itertuples()])
    sections=[]
    sections.append(r'''# MarketForge·SignalForge v5 구현과 초기 실험

## 판정

v5는 후보 선택, 발행 결과와 학습 목적의 정렬, 결합분포 정합성, 불확실성에 따른 기권을 실제 코드로 구현했다. 그러나 Market selector나 Signal offline 혼합을 기존 기본값보다 우월하다고 판단할 근거는 나오지 않았다. 가장 명확한 성과는 정보가 부족한 online 조건에서 불필요한 prior 적응을 중단하는 동작과, 관측량을 늘려도 conditional law 가정이 틀리면 같은 결정이 해로워진다는 재현 가능한 반례다.

Market의 shrink-profile 선택은 작은 gamma가 필요한 좋은 방향을 full-step 선택이 버리는 논리적 반례를 해결했다. 실제 후보군에서는 대부분 기존 선택과 같거나 차이가 작고, 기술적 paired 구간이 0을 포함했다. Signal의 final-history는 construction 목적에 대해 stagewise보다 나쁘지 않지만 테스트 위험 개선은 확인되지 않았다. 별도 holdout에서 고른 전체-tree 혼합은 정합성을 보존했으나 dependent 조건의 강한 기존 history보다 악화했다.

결론은 새 알고리즘을 모두 기본값으로 승격하는 것이 아니다. 구조적 정정을 선택 가능한 구현으로 유지하고, 이미 좋은 단순 모델과 강한 이전 대조군을 보존한다. 비교에서 실패한 후보도 제거하지 않았다.

## 1. 실행 범위와 자료

최종 seed는 7103, 7159, 7211, 7267, 7321, 7373, 7433, 7489다. 개발용 97103은 별도 폴더에 있고 최종 평균에 포함하지 않는다. Market 576행, Signal offline 576행, online 192행, 정보량 패널 1152행으로 원시 method-condition-seed 결과는 2496행이다. 각 비교의 표본 수는 8이며 여러 조건이나 metric 행을 더해 표본 수를 키우지 않는다.

Market은 기존 합성 에너지 생성기와 UCI Appliances 한 가구 자료를 사용한다. UCI holdout은 여러 버전에서 반복 사용한 탐색 자료다. 새로운 seed가 새로운 가구 또는 시계열 구간을 뜻하지 않는다. Signal은 4 contexts, 4 target bins, 3 release events의 합성 모델이다. independent는 E1과 E2가 Y를 조건으로 독립이라는 뜻이며, Y와 무관한 정보는 null DGP에서 별도로 시험한다.

코드·설정·전이 의존 코드·UCI 데이터 16개 파일의 hash를 최종 seed 실행 전에 고정했다. v1~v4는 수정하지 않았다. `results/*_rows.csv`가 수치의 원자료이며 `*_paired.csv`의 차이는 method minus reference다. 음수는 작은 손실을 뜻한다. paired t 95% 구간은 8 seeds의 기술적 요약이며 다중 비교 보정, 외부 일반화 또는 배포 보증이 아니다.

## 2. Market: 실제 보정 예측으로 후보 선택

기존 예측을 B, 후보 보정 방향을 d_j라고 하면 최종 출력은 B+gamma_s d_j다. 기존 선택은 B+d_j를 비교한 뒤 선택된 방향에만 gamma를 맞췄다. 두 최적화 대상이 다르다.

잔차 r에 대해 d1=10r, d2=.5r라면 full-step 제곱손실은 각각 81 E[r²], .25 E[r²]이므로 d2를 선택한다. d1에 gamma=.1을 쓰면 잔차가 0이다. 이 반례를 unit test에서 실제 선택 함수로 확인했다. 반례 해소는 실제 데이터의 성능 개선과는 별개다.

개발 구간은 base/candidate/gate로 분리한다. candidate 구간 내부에서 앞 40%로 gamma를 맞춰 다음 30%를 평가하고, 앞 70%로 gamma를 맞춰 마지막 30%를 평가한다. 입력과 6-slot target이 겹치지 않도록 각 경계에서 5 origin을 제거한다. 최종 gate는 고른 후보 하나에만 사용한다.

| 선택법 | 비교 대상과 정보 |
| --- | --- |
| full_step_all | 기존 방식. candidate 구간 전체에서 B+d_j를 비교 |
| full_step_oof | profile과 같은 뒤쪽 평가 origin에서 B+d_j를 비교 |
| normalized_oof | 방향 RMS를 공통 base residual RMS로 맞춰 순위 선택, 최종 보정은 원래 방향 사용 |
| shrink_profile_oof | 이전 prefix에서 맞춘 gamma가 만든 실제 보정 예측을 다음 구간에서 비교 |

primary 비교는 shrink-profile과 full_step_oof다. full_step_all도 남겨 평가 표본을 줄인 효과와 목적 정렬 효과를 구분한다. 신경망 후보는 전부 공통으로 재사용하며 profile은 후보 3개마다 gamma fit 2회만 더 한다.

family는 absolute auxiliary, absolute noaux, absolute shuffled, auxiliary-minus-noaux, shuffled-minus-noaux다. shuffled는 auxiliary head 초기화부터 continuation까지 순열 targets를 사용한다. 기존 v4에서는 shuffled 초기화에 informative auxiliary head가 남아 있었는데, 그 대조군을 이번에 강화했다.

noaux의 auxiliary head도 실제 실행에서는 계산된다. 해당 head는 auxiliary loss weight가 0이어서 primary gradient에 영향을 주지 않지만 initializer solve와 label 읽기 비용은 발생한다. `market_rows.auxiliary_labels`는 continuation auxiliary-loss에 쓰인 label 수이며 initializer 접근량이 아니다. 모든 family가 실제로 읽은 initializer labels는 train 구간 크기이고 실행 ledger에 3개의 initializer solve가 기록된다. primary target labels는 모두 동일하다.

기존 moment gamma는 그대로 사용했다. block 48, pooling 64, SE multiplier 1.28 규칙은 v3부터 있던 휴리스틱이다. 엄밀한 동시 위험 신뢰상한으로 새롭게 소개하지 않는다. Wh-MAE에서는 Wh 공간에서 선택·혼합·gamma를 맞추지만 신경망 학습은 기존 log-MSE다.

### Market 결과
''')
    sections.append(market_table+'\n\n'+selector_table+'\n')
    sections.append(r'''동일한 후보에서 선택 목적을 바꾼 효과는 작았다. 합성 paired auxiliary의 profile 차이는 약 -0.000125이고 기술적 구간은 0을 포함했다. 합성 noaux와 shuffled absolute는 profile에서 평균이 오히려 커졌다. UCI Wh의 absolute 후보들은 gamma=0으로 꺼져 baseline과 같았다. paired auxiliary profile의 Wh-MAE는 full_step_oof보다 약 0.241 높았으나 이 차이도 기술적 구간이 0을 포함한다.

Wh에서 ridge는 161.225179로 51200-cap mixture보다 작았다. 큰 warmup 예산이 더 좋은 holdout 위험을 보장하지 않는 기존 문제도 남았다. UCI에서 후보 선택만 바꾸는 것으로 현재 base의 한계를 해결했다고 말할 수 없다.

### Base checkpoint 목적 정렬

추가 baseline은 NN 단독의 개발 위험으로 checkpoint를 고르는 대신, 선택된 공통 ridge와의 최종 mixture 위험으로 checkpoint를 고른다. 추가 신경망 학습은 없다. fixed ridge 후보 선택 절차는 유지한다. 이 base에서 continuation을 다시 학습하는 factorial 실험은 실행하지 않았다.
''')
    sections.append(aligned_table+'\n')
    sections.append(r'''합성 평균은 약 0.89% 낮아졌지만 8-seed 기술적 구간은 0을 포함한다. UCI에서는 방향이 반대다. 이 변경도 자동 기본값 승격 대상이 아니다. 다음 단계는 후보를 더 많이 추가하는 것보다 base 선택의 시간 안정성과 native loss 학습의 독립 효과를 먼저 확인하는 것이다.

## 3. Signal offline: 전체 tree 혼합과 최종 손실 정렬

기존 prior와 event contract를 보존한다. 모든 expert tree는 같은 p0(y), rho1(e1), rho2(e2|e1)를 가진다. 완성된 tree를 다음 결합분포로 복원한다.

\[
J(e_1,e_2,y)=\rho_1(e_1)\rho_2(e_2\mid e_1)q_2(y\mid e_1,e_2).
\]

independence, global, history tree의 결합분포를 하나의 simplex weight로 혼합하면 같은 event marginal과 root prior가 보존된다. weight는 전체 tree가 발행되기 전에 결정하며 관측된 event에 따라 sibling마다 다르게 바꾸지 않는다. 테스트 중 weight를 다시 맞추지도 않는다.

원래 selection 640개를 history construction 320개와 mixture selection 320개로 나눈다. global_all/history_stagewise_all은 기존 방식대로 640개 전체를 쓰는 강한 대조군이다. split에 의해 history fit에 사용할 표본이 줄어드는 실제 비용을 숨기지 않는다.

final-history는 parent 후보 15개마다 세 child의 후보 15개를 평가하고, 최종 target log loss와 같은 KL penalty의 합으로 parent를 고른다. stagewise는 parent를 stage1 위험으로 먼저 고른다. 두 방법의 weight grid와 자유도, construction labels는 같지만 계산량은 다르다. 4 contexts 기준 leaf 후보 평가는 stagewise 180회, final-history 2700회로 15배다. 부모 후보 평가는 둘 다 60회다. 전체-tree 선택은 별도 simplex grid 15개를 더 평가한다.

construction 목적은 final-history가 기존 stagewise 후보보다 나쁘지 않아야 한다. 실제 생성된 toy 데이터에서 그 부등식과 정합성을 별도 검사했다. 이것은 테스트 위험의 부등식이 아니다.

### 독립 reserve contract의 결과
''')
    sections.append(offline_table+'\n\n'+offline_diff+'\n')
    sections.append(r'''final-history는 raw stagewise와 비교해 평균 차이가 작고 구간이 0을 포함했다. 전체-tree final 혼합은 dependent 조건에서 640개 전체로 만든 기존 history보다 약 0.004302 높았고, 8 seeds 모두 개선하지 못했다. 기술적 구간은 [0.000855, 0.007749]이다. independent와 null에서 전체-tree 혼합이 가장 단순한 적절한 대조군을 일관되게 앞서지도 못했다.

따라서 정합성을 보존하는 출력 결합 구조는 구현됐지만, 그 구조 자체가 정확도를 올린다는 결론은 없다. 추가 선택 구간과 분산의 비용이 충분히 크다. 기존 dependent history의 장점을 유지하고, whole-tree 후보는 추가 분석용으로 남긴다. G-induced와 D-induced contract 결과도 같은 원시 파일에 모두 있다. 본문에 독립 reserve를 둔 이유는 공통 prior/event 정보로 비교한 핵심 조건이기 때문이며 다른 조건을 추가 독립 표본으로 세지 않는다.
''')
    sections.append(f"관측된 최대 local coherence 오차는 {audit['checks']['coherence']['max_local']:.3e}, 최대 root-leaf 오차는 {audit['checks']['coherence']['max_root_leaf']:.3e}다. 이 수치는 발행한 확률의 내부 정합성이고 실제 calibration 보증은 아니다.\n")
    sections.append(r'''## 4. Signal online: 불확실한 결합분포를 그대로 남기는 gate

현재 prior를 event histogram에 역행렬로 맞추는 대신 joint set을 구성한다. e는 9가지 event pair, y는 4 target bins다.

\[
Q_{ey}\ge0,\quad \sum_{e,y}Q_{ey}=1,\quad p_y=\sum_eQ_{ey},
\]
\[
l_{ey}p_y\le Q_{ey}\le u_{ey}p_y,\qquad
r_e^-\le\sum_yQ_{ey}\le r_e^+.
\]

l/u는 최근 1600개 matured records에서 추정한 conditional law의 cell별 Clopper-Pearson 구간이다. r는 현재 pending complete event histogram의 구간이다. 예정된 gate 80회와 한 gate의 45개 cell을 대상으로 delta=.05를 Bonferroni 분할한다. 확률적으로 정확한 binomial 구간의 사용법은 SciPy 공식 문서와 원래 Clopper-Pearson 방법을 따른다.[6]

이 구간은 안정적인 conditional law와 pending cohort를 대표하는 현재 prior라는 조건이 있어야 current joint를 덮는다. abrupt prior shift 직후에는 pending 안에 shift 전후 cohort가 섞여 이 조건이 깨진다. conditional law 자체가 변하면 과거 법칙 구간은 현재 법칙 구간이 아니다. agnostic 버전은 l=0/u=1로 과거 conditional-law 가정을 제거하지만 pending event marginal의 대표성 가정은 남는다. 결과표의 포함률은 DGP truth를 밖에서 대조한 진단이다. inference 함수에 현재 truth를 주지 않는다.

p의 각 좌표 최소·최대를 LP로 계산한다. set이 비면 그 상태를 기록하고 baseline을 발행한다. set이 넓으면 정밀한 숫자 하나로 숨기지 않는다. 후보 Q1은 같은 spectral prior 후보를 사용한다. Qalpha=(1-alpha)Q0+alpha Q1을 먼저 만든 뒤 conditional qalpha를 유도한다. 서로 다른 event marginal을 가진 q0/q1을 고정 weight로 직접 평균하지 않는다.

\[
U(\alpha)=\sup_{Q\in\mathcal C}\sum_{e,y}Q_{ey}\log\frac{q_0(y\mid e)}{q_\alpha(y\mid e)}.
\]

alpha가 고정되면 이 목적은 Q에 대해 선형이다. grid 0/.25/.5/.75/1에서 U<-1e-6일 때만 채택한다. Q0가 set 안에 있으면 그 점에서 conditional KL이 비음성이므로 엄격한 robust 개선은 불가능하다. 이 경우 LP 반복 없이 기권한다. 집합 포함 가정이 맞고 최악 위험 계산이 유효할 때만 이 논리가 해당 현재 위험을 제한한다. 임의의 shift 전체에 대한 no-harm 정리가 아니다.

### 기본 지연 stream 결과
''')
    sections.append(online_table+'\n')
    sections.append(r'''새 두 gate는 각각 3840회에서 채택 0회, 빈집합 0회였다. prior interval의 평균 폭은 1.0이고, pending raw event 수는 평균 4.93125였다. 모든 발행은 matured baseline으로 돌아가므로 위험은 그 baseline과 수치오차 범위에서 같다. gate는 8 origin마다 계산하며, 실제 원시 파일에는 전체 origin의 위험과 gate origin만의 위험을 따로 둔다.

기권이 모든 가정을 만족시킨다는 뜻은 아니다. stable-law set의 관측된 truth 포함률은 stable/prior shift 조건에서 1.0이었지만 release shift, both shift, indistinguishable law에서 전체 0.5였다. shift 후 true joint는 전부 set 밖이었다. 기권 덕분에 잘못된 적응을 실제 채택하지 않았을 뿐, 가정 위반 상태의 신뢰구간을 유효하다고 재해석하지 않는다. agnostic set은 이번 유한 표본에서 truth를 포함했고 항상 기권했지만 그 관측 결과를 모든 시간 변화에 대한 보증으로 확대하지 않는다.

spectral은 release shift에서 baseline보다 평균 0.013685 높았고 기술적 구간 [0.007886, 0.019484]도 양수다. 다른 조건의 기술적 구간과 승패는 표와 원자료에 보존했다. prior shift에서는 spectral 평균이 조금 낮지만 그 구간은 0을 포함한다.

## 5. 정보가 많아질 때와 법칙이 틀릴 때를 분리한 패널

기본 stream에 추가 관측을 넣지 않았다. 별도 정적 panel에서 law labels per class 128/2048, pending events 8/128/2048을 바꾸고 원래 weak operator와 강하게 구별되는 synthetic operator를 비교했다. strong operator는 각 class마다 다른 event에 질량 .8을 두고 나머지 .2를 공통으로 분산한다.

이 panel에서는 과거 prior p0가 알려진 공통 contract다. 현재 conditional law는 관측된 counts로만 추정한다. balanced class strata가 이미 주어진 통제실험이므로 4×law_n은 제공된 label record 수다. 실제 수동 수집에서 그 strata를 확보하는 비용과 p0 추정 비용은 포함하지 않는다. 기본 online stream의 label cost와 직접 같은 것으로 간주하면 안 된다.

아래는 과거 labels 8192개와 pending events 2048개의 strong-control 결과다. 기대 log loss는 DGP true joint를 사용해 밖에서 계산하며, truth는 inference 입력이 아니다. 신뢰구간은 이 패널의 단일 결정에 delta=.05를 사용한다.
''')
    sections.append(info_table+'\n\n'+info_diff+'\n')
    sections.append(r'''실제 prior shift에서는 stable-law gate가 8/8에서 alpha=1을 선택하고 기대 손실이 0.525949에서 0.477836으로 감소했다. 그러나 event marginal이 정확히 같은 law-shift 세계에서도 8/8에서 똑같은 결정을 내렸고, 기대 손실은 2.423443에서 2.546589로 증가했다. 두 세계의 현재 event histogram을 같은 난수로 만들어 실제 선택 alpha가 같은지 audit에서도 확인했다.

이 반례는 관측량 부족만 해결하면 되는 문제가 아님을 보여준다. 법칙 변화가 허용되는 세계에서는 unlabeled event만으로 prior shift와 law shift를 식별할 수 없다. 과거 law labels를 늘려 더 좁은 잘못된 구간을 만들면 가정 위반 상태의 잘못된 적응도 확신 있게 수행할 수 있다. agnostic gate는 두 세계에서 모두 기권했다.

원래 weak operator에서는 패널의 모든 관측 예산에서 새 gate가 기권했다. strong operator에서도 law labels가 class당 128개일 때는 전부 기권했고, class당 2048·pending128에서 두 indistinguishable 세계 각각 1/8, pending2048에서 각각 8/8 채택했다. 이를 별도의 18개 독립 성공 실험으로 세지 않는다. 같은 seed와 관측을 공유한 반사실 비교다.

실제 후속 개선은 current-law 정보를 주는 matured labels, 독립 측정 채널 또는 검증 가능한 drift 상한을 확보하는 방향이어야 한다. 같은 정보를 더 공격적으로 역산하는 것으로 비식별성을 없앨 수 없다.

## 6. 선행연구와 기여의 범위

| 선행연구 | 이미 알려진 부분 | 이번 실행의 실제 위치 |
| --- | --- | --- |
| ForkMerge, NeurIPS 2023 [1] | target validation으로 auxiliary branches를 평가하고 결합 | 동일 energy 후보의 shrink 이후 선택을 분리한 실험. ForkMerge 재현이나 신규 원리 주장은 하지 않음 |
| Soft-Bayes, ALT 2017 [2] | log loss에서 expert mixture 및 online 분석 | 사전에 고른 coherent whole-tree mixture. Soft-Bayes 알고리즘 또는 regret 보증을 구현하지 않음 |
| BBSE, ICML 2018 [3] | stable conditional law에서 prior shift 보정, 식별성 | sparse delayed evidence의 joint uncertainty와 기권을 실제 코드로 드러냄 |
| Calibration-Aware Online Adaptation, UAI 2026 [4] | calibration 오차와 online prior 추정의 관계 | law 추정 불확실성과 가정 위반을 분리하는 대조 실험. 논문 전체 benchmark 비교는 아님 |
| Matrix constraints for label shift, arXiv 2609.14802 [5] | 직접 제약식, joint confidence region, LP interval | LP 접근 자체는 가까운 선행연구가 있음. delayed immutable tree의 baseline-relative gate로 연결한 제한적 pilot |

[5]는 primary arXiv 검색 결과의 초록을 확인했고 원문 직접 접근은 실패했다. 따라서 full-text 수준의 알고리즘 동등성이나 독립적 신규성은 판정하지 않는다. 전체-tree convex mixing, gamma profiling, LP uncertainty 각각을 새 원리라고 부르지 않는다. 연구 기여 후보는 실제 발행 제약·시차·정보 비용 아래 이 요소들을 연결하는 문제 설정과 실패 조건의 체계적 검증에 있다.

## 7. 아직 실행하지 않은 내용

Market의 엄밀한 time-uniform risk gate, native Wh loss 학습, aligned anchor에서 새 auxiliary branches를 학습하는 factorial 비교는 남아 있다. Signal의 연속형 대형 joint optimization, delayed Bayesian residue-stream comparator, online current-law 검정, 추가 target label acquisition 정책은 구현하지 않았다. 이번 코드의 coarse whole-tree grid 및 CP+Bonferroni 경계가 최적인 방법이라는 주장은 없다.

후속 실험에서는 v5가 개선하지 못한 후보를 억지로 늘리지 않는다. Market은 현재 base의 안정성과 aux가 남기는 실제 residual 정보부터 확인한다. Signal offline은 전체 640 labels를 쓰는 좋은 기존 history를 보존하고, construction/selection 분리 비용을 줄이는 사전 고정 cross-fitting을 별도 검증한다. Online은 현 관측만으로 식별 가능한 부분과 새 정보가 필요한 부분을 구분한 뒤 추가 관측 비용을 맞춘다.

## 8. 검토와 재현
''')
    sections.append(f"14개 unit/invariant test를 통과했다. 정보 누출 반례, 시간 순서 purge, 0-direction 처리, 전체-tree marginal, final construction objective, LP 식별/비식별/빈집합, 확률 경계, 이전 발행 tree 보존을 검사했다. Clopper-Pearson 구현은 별도 SciPy exact API와 5개 경계·내부 사례를 대조했다.\n\n독립 프로세스와 새 출력 디렉터리에서 CSV {rep['csv_files']}개가 byte-identical하게 재현됐다. 원 실행 시간은 Market {runtime['modules_seconds']['market']:.2f}초, offline {runtime['modules_seconds']['offline']:.2f}초, online {runtime['modules_seconds']['online']:.2f}초, 정보 panel {runtime['modules_seconds']['information']:.2f}초다. 동일 환경의 실행 기록이며 다른 환경의 속도 보장이 아니다. 같은 seed로 다시 계산한 결과를 독립적인 추가 데이터 증거로 세지 않는다.\n")
    sections.append(r'''root의 Market/offline 코드 검토와 Physical 담당 agent의 online LP 읽기 전용 검토를 받았다. 두 검토 모두 선택 정보의 시점, 결합분포에서의 혼합, 빈집합 처리와 현재 law 가정을 확인했다. 최종 seed를 본 뒤 알고리즘 소스·설정·잠금은 수정하지 않았다. 사후 요약 중 CSV의 빈 weight 열 때문에 수치형 변환을 빠뜨린 집계가 한 번 실패했고, 명시적 numeric conversion으로 다시 계산했다. 원 결과와 실험 코드는 영향을 받지 않았다. 그 최초 집계식과 정정은 REVIEW_LOG.md에 남겼다.

## 참고문헌

1. Jiang et al. ForkMerge: Mitigating Negative Transfer in Auxiliary-Task Learning. NeurIPS 2023. https://proceedings.nips.cc/paper_files/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html
2. Orseau, Lattimore, Legg. Soft-Bayes: Prod for Mixtures of Experts with Log-Loss. ALT 2017. https://proceedings.mlr.press/v76/orseau17a.html
3. Lipton, Wang, Smola. Detecting and Correcting for Label Shift with Black Box Predictors. ICML 2018. https://proceedings.mlr.press/v80/lipton18a.html
4. Jeong et al. Calibration-Aware Online Adaptation under Label Shift. UAI 2026. https://proceedings.mlr.press/v337/jeong26a.html
5. Li, Han, Ma. From matrix inversion to constraints: provably tighter confidence regions for importance weights in label shift. arXiv:2609.14802, 2026. 초록 수준 확인. https://arxiv.org/abs/2609.14802
6. SciPy 공식 BinomTestResult.proportion_ci 문서. Clopper-Pearson exact method 및 Clopper·Pearson 1934 원문 서지. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html

접근일: 2026-11-24. references.json에 접근 범위와 선행 방법 대비 해석 범위를 별도로 기록했다.
''')
    report='\n\n'.join(sections)+'\n';(ROOT/'METHODS_RESULTS.md').write_text(report)
    print(json.dumps({'report_bytes':len(report.encode()),'primary_rows':audit['primary_rows']}))

if __name__=='__main__':main()
