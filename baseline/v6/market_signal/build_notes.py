"""Deterministic post-run Korean readout from frozen CSVs. Does not train or tune."""
from pathlib import Path
import json
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parent;R=ROOT/'results'


def md(frame,digits=6):
    frame=frame.copy();columns=[str(c) for c in frame.columns];lines=['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']
    for row in frame.itertuples(index=False,name=None):
        values=[]
        for x in row:
            if isinstance(x,(float,np.floating)):values.append('NA' if not np.isfinite(x) else f'{x:.{digits}f}')
            else:values.append(str(x))
        lines.append('| '+' | '.join(values)+' |')
    return '\n'.join(lines)


def load(name):return pd.read_csv(R/name,keep_default_na=False)


def main():
    m,o,s,t,p,d,f=[load(x) for x in ('market_rows.csv','offline_rows.csv','sentinel_rows.csv','timeline_rows.csv','primary_comparisons.csv','market_diagnostics.csv','market_factorial.csv')]
    assert [len(x) for x in (m,o,s,t,p,d,f)]==[576,504,12960,15552,36,480,120]
    repro=json.loads((ROOT/'reproduction.json').read_text());runtime=json.loads((R/'runtime.json').read_text())
    selected=['ridge','cap12800','old_base','aligned_base','old__paired_aux__full_step_oof','old__paired_aux__shrink_profile_oof','aligned__paired_aux__shrink_profile_oof']
    mm=m[m.method.isin(selected)].groupby(['dataset','objective','method']).primary_loss.mean().unstack().reset_index()
    mm=mm[['dataset','objective']+selected]
    dd=d[(d.family=='paired_aux')&(d.selector=='shrink_profile_oof')].groupby(['dataset','objective','anchor'])[['baseline_loss','deployed_loss','oracle_all_candidates_loss','candidate_headroom','selector_gap','gate_gap']].mean().reset_index()
    oo=o[o.contract_source=='independent_reserve'].groupby(['dgp','method']).final_log_loss.mean().unstack().reset_index()
    main_s=s[(s.operator=='strong_control')&(s.law_samples_per_class==2048)&(s.event_observations==2048)]
    ss=main_s[main_s.current_label_budget.isin([0,128,512,2048])].groupby(['current_label_budget','scenario','method']).expected_log_loss.mean().unstack().reset_index()
    ss=ss[['current_label_budget','scenario','mature_baseline','spectral','stable_law_v5','sentinel_eb','sentinel_erm','supervised_all','label_prior_all']]
    weak=s[(s.operator=='weak_original')&(s.law_samples_per_class==2048)&(s.event_observations==2048)&(s.current_label_budget==2048)]
    ww=weak.groupby(['scenario','method']).expected_log_loss.mean().unstack().reset_index()[['scenario','mature_baseline','sentinel_eb','supervised_all','sentinel_erm']]
    tt=t[(t.operator=='strong_control')&(t.sentinel_rate==8)&(t.time==64)].groupby(['label_delay','scenario','method']).expected_log_loss.mean().unstack().reset_index()
    tt=tt[['label_delay','scenario','mature_baseline','stable_law_v5','sentinel_eb','sentinel_erm','supervised_all']]
    counts=p.groupby(['family','adjusted_conclusion']).size().unstack(fill_value=0).reset_index()
    for x in ('improved','worsened','unresolved'):
        if x not in counts:counts[x]=0
    counts=counts[['family','improved','worsened','unresolved']]
    statics=main_s[main_s.current_label_budget.isin([512,2048])&main_s.method.isin(['mature_baseline','sentinel_eb','supervised_all'])].groupby(['current_label_budget','scenario','method'])[['expected_log_loss','objective_label_price_0_1']].mean().reset_index()
    detail=json.loads((R/'timeline_decisions.json').read_text())['decisions'];ident=pd.DataFrame([x for x in detail if x.get('summary_record')]);ident=ident[ident.operator=='strong_control']
    ident=ident.groupby(['sentinel_rate','label_delay','scenario'])[['first_prior_rejection','first_law_rejection','first_eb_adoption']].agg(['count','mean']).reset_index();ident.columns=['_'.join(x).rstrip('_') if isinstance(x,tuple) else x for x in ident.columns]
    harm=[]
    for label,frame in [('static',s),('timeline',t)]:
        for method in ('stable_law_v5','supervised_all','sentinel_erm','sentinel_eb'):
            z=frame[frame.method==method];harm.append(dict(panel=label,method=method,rows=len(z),harmful_rows=int((z.expected_difference>1e-10).sum()),maximum_harm=float(z.expected_difference.max())))
    primary_small=p[['family','condition','method','reference','difference','descriptive_low','descriptive_high','p_holm','adjusted_conclusion']].copy()
    text=f'''# MarketForge·SignalForge v6 구현과 초기 실험

## 판정

v6의 분명한 진전은 현재 target labels를 제한된 시점에 확보하면, 같은 event marginal을 가진 prior 변화와 conditional-law 변화를 구분하고 위험을 줄이는 보정을 실제로 발행할 수 있다는 점이다. 새로운 sentinel gate는 독립 audit labels로 baseline 대비 손실 차이의 상한을 확인한다. 관측된 악화 채택은 없었지만, 같은 labels를 전부 학습에 쓰는 단순 supervised baseline보다 손실이 높은 조건이 많았다. 안전한 보정을 선택하는 비용과 빠르게 학습하는 이득이 분리돼 드러났다.

Market의 anchor 정렬×auxiliary continuation과 Signal offline의 공통contract OOF를 구현하고 실행했다. 두 부분의 사전 primary 비교는 Holm 보정 뒤 모두 차이 미확정이었다. 특히 Market UCI에서는 고정 paired-aux 후보를 test hindsight로 최적으로 고르고 gamma까지 최적화해도 ridge를 따라잡지 못했다. 이 후보군의 selector만 더 복잡하게 바꾸는 것으로 해결할 수 없는 병목이 확인됐다.

## 1. 범위, 원자료, 실행

최종 seed는11103,11159,11211,11267,11321,11373,11433,11489다. 개발 seed9911103은 별도이며 최종 요약에 합치지 않았다. 아래 수는 method-condition-seed 결과행이고 독립 연구의 수가 아니다.

| 원자료 | 행 수 | 기본 단위 |
| --- | --- | --- |
| market_rows.csv | {len(m)} | dataset/objective/seed/method |
| offline_rows.csv | {len(o)} | DGP/contract/seed/method |
| sentinel_rows.csv | {len(s)} | operator/과거label/event/currentlabel/world/seed/method |
| timeline_rows.csv | {len(t)} | operator/rate/delay/time/world/seed/method |
| 합계 | {len(m)+len(o)+len(s)+len(t)} | 같은 seed의 조건을 독립 표본으로 합치지 않음 |

별도 oracle diagnostic480행, factorial120행, 사전 primary contrast36행이 있다. 비용·aggregate·paired CSV는 원자료의 별도 표현이다. independent test sample4096개는 원시 예측위험 평가에 사용하며, DGP expected risk는 알려진 true joint로 바깥에서 계산한다. 어느 것도 learner에 공급하지 않는다. UCI Appliances는 이전부터 반복 사용한 한 가구 holdout이고 새seed는 새가구나 새시계열구간을 뜻하지 않는다.

최종 실행시간은 Market {runtime['modules_seconds']['market']:.2f}초, offline {runtime['modules_seconds']['offline']:.2f}초, static sentinel {runtime['modules_seconds']['sentinel']:.2f}초, timeline {runtime['modules_seconds']['timeline']:.2f}초다. 각 process는1 BLAS thread이며 GPU를 사용하지 않았다.

## 2. Market: 진단과 실제 anchor factorial

### 구현

warmup checkpoints6400/12800/25600/51200과 동일한 ridge 후보를 공유한다. old anchor는 NN의 개발손실로 checkpoint를 고른다. aligned anchor는 NN-ridge mixture의 개발손실로 고른다. 두 anchor 각각에서 aux/noaux/shuffled continuation을 같은 minibatch streams로 다시 학습했다. 따라서 v5에서 남아 있던 aligned anchor와 continuation의 상호작용을 이번에는 실제로 실행했다.

shuffled는 초기 auxiliary head부터 순열 labels를 사용한다. noaux도 실행상 auxiliary initializer labels를 읽고 solve를 수행하므로 이를0비용으로 기록하지 않았다. 각 anchor에는 absolute aux/noaux/shuffled와 paired aux-minus-noaux/shuffled-minus-noaux 방향군이 있다. 같은 후보를 full-step OOF와 shrink-profile OOF로 비교하고, 분리된 최종 gate는 선택된 하나의 방향에만 사용한다.

Wh 목적에서는 선택·gamma·발행 출력을 Wh-MAE에 맞추지만 학습은 standardized log-MSE를 유지했다. native-loss 학습을 구현했다고 주장하지 않는다. 기존 moment gamma는 block48/pooling64/SE multiplier1.28의 경험적 규칙이며 엄밀한 위험보증이 아니다.

### 실제 손실

{md(mm)}

사전 primary family6개는 모두 Holm 보정 뒤 차이 미확정이다. 합성에서 aligned paired profile은 old paired profile보다 평균0.000769 낮았지만 기술적구간은[−0.002566,0.001029]다. UCI Wh에서는 aligned paired profile이 평균0.570520 높았고 구간[−0.778545,1.919585]는0을 포함한다. UCI의 ridge가 두 mixture anchor와 corrected 후보보다 평균 손실이 작다는 강한 대조군 결과를 유지한다.

### 후보·선택·gate 분해

모든 배포결정을 완료한 뒤에만 test oracle을 계산했다. 후보별 state gamma를[0,1]에서 최적화한다. MSE는 해석해를 사용하고, clipped Wh-MAE는 prediction이0또는target을 통과하는 모든 선형구간 경계와 endpoints를 평가하는 전역해를 사용한다. 각 방향을 선택한 뒤 gamma를 최적화한 손실을 L_selected_oracle, 전체 방향 중 최적값을 L_best_oracle라 하면 다음 항등식을 기록한다.

```text
candidate headroom = baseline loss - L_best_oracle
selector gap = L_selected_oracle - L_best_oracle
gate gap = deployed loss - L_selected_oracle
deployed loss - L_best_oracle = selector gap + gate gap
```

이 oracle은 test에 맞춘 낙관적 진단 상한이다. 미래데이터의 가능성 보증이나 배포가능한 selector가 아니다. oracle 전후 모든 배포예측 hash가 같음을 확인했다.

paired-aux profile의 평균 분해는 다음과 같다.

{md(dd)}

합성 old anchor의 candidate headroom은0.001035로 baseline의 약0.39%다. selector gap0.000535가 gate gap0.000153보다 크지만, 현재 후보군 자체의 추가 가능량도 작다. 다른 family에서는 양상이 다르다. 합성 absolute auxiliary는 headroom0.001998, selector gap0.000410, gate gap0.001237이며 gate쪽 비용이 더 크다. 따라서 모든 후보군의 병목을 하나로 묶으면 안 된다.

UCI Wh의 paired-aux old anchor는 headroom2.075681을 갖지만, oracle loss167.713856도 ridge161.225179보다 높다. aligned oracle168.292945도 같다. UCI log-MSE에서도 old oracle0.292500, aligned oracle0.294463이 ridge0.285649보다 높다. 이 고정 paired 후보군 안에서 selector와 gate를 완벽하게 고치는 것만으로 강한ridge를 이길 수 없다는 실제 진단이다. 전체 신경망이나 미래 후보까지 모두 불가능하다는 주장은 아니다.

다음 개발은 UCI의 base 목표와 시간 안정성, native loss 학습을 별도 요인으로 검증하는 쪽이 우선이다. 이번 source를 수정하지 않고 제안으로 남긴다.

## 3. Signal offline: OOF로 분할 손실을 줄이는 실험

prior/event contract는 meta labels를 보기 전에 고정했다. 기존 full640-label global/history와 320history+320meta split mixture를 보존했다. 새2fold OOF는 selection640개를 parity로 나눠 각 held-out320개에 대해 나머지320개로 만든 global/history 예측을 제공한다. 같은15-point simplex grid를 pooled OOF log loss로 고른다.

그 weight를 전체640개로 재학습한 tree에 적용하는 refit과 두fold tree를 평균하는 ensemble을 모두 시험했다. 모든 labels가 배포 전에 이미 주어진 iid historical batch 설정이다. 과거 시점의 온라인 예측으로 오인하면 안 된다. OOF weight를 full-data tree에 적용할 때 train-size가 달라지는 문제도 남으므로 독립 위험 certificate를 주장하지 않는다.

independent-reserve contract의 평균 final log loss는 다음과 같다. independent DGP는 event1과 event2가 Y 조건부로 독립이라는 뜻이다. null DGP가 target과 무관한 정보의 별도 대조군이다.

{md(oo)}

dependent에서는 refit1.159489가 split1.162632보다 낮지만 기존 full-history1.159178보다 약0.000311 높다. independent에서는 refit1.112161, full-history1.113211로 평균은 개선됐으나 구간 [−0.003854,0.001754]가 0을 포함한다. null에서 refit은 full-history보다 약0.002054낮았지만 가장 단순한 independence1.314955 대비 refit1.315127은 여전히 조금 높다.

3DGP×3contract의 사전 9개 비교는 전부 Holm 보정 뒤 미확정이다. OOF가 분할 손실을 줄일 가능성은 보이지만 기존의 좋은 history를 대체할 근거는 부족하다. full-label history, 공통 contract, 전체 tree 혼합을 유지하고, 더 많은 후보를 추가하기보다 fold 배분과 refit 안정성을 추가 분석하는 정도가 적절하다.

## 4. Signal sentinel: 현재 labels로 후보를 만들고 별도로 확인

### 정보 계약

과거 balanced law labels와 known historical prior p0를 제공한다. current labels는 자연분포의 iid (E,Y) 쌍이다. current unlabeled event stream, current-label stream, test stream은 별도로 만든다. current-label stream은 parity로 fit와audit을 영구 분리한다. 후보를 만들 때 audit의 event도 읽지 않는다. 같은 총 labels를 모두 쓰는 supervised_all이 강한 대조군이고, 그 baseline은 certified 후보에 들어가지 않는다.

6개 후보는 spectral, supervised-fit joint, 그 joint와 baseline joint의 .25/.5/.75 convex mixtures, historical conditional law에 current-fit label prior를 대입한 후보다. raw probabilities는양의 smoothing을 사용한다. 후보는 audit 접근 전에 고정하며 각 후보의 paired log-loss difference 범위는 가능한 36개 outcome 전체에서 계산한다. audit에서 관측한 최솟값·최댓값으로 범위를 대체하지 않는다.

### 위험 상한의 범위

후보 c의 paired difference를 d_c(E,Y)=log(q0/qc), audit 평균을 mean, sample variance를 s², 사전 전체 범위를 b라고 한다. n≥2일 때 구현한 상한은 다음이다.

```text
U_c = mean + sqrt(2*s²*log(2/delta')/n)
      + 7*b*log(2/delta')/[3*(n-1)]
delta' = .05 / (6 candidates * planned checks)
```

Maurer–Pontil2009 Theorem4를 유한 범위에 재조정한 것이다.[1] 후보와 audit의 독립성 아래 고정 current joint의 위험에 대해 사전 후보와 예정 check 전체에 union bound를 적용한다. static에서는 5개 label budgets, timeline에서는 9개 check times를 한 family로 둔다. 모든 operator·예산·seed·세계 전체를 합친 하나의 95% 보증은 아니다.

가장 작은 상한이 −1e−6보다 작을 때만 보정하고 아니면 baseline으로 돌아간다. n<2이면 baseline과 selected_upper 0을 기록한다. 이 0은 선택한 baseline의 실제 차이가 0이라는 뜻이며 제안 후보의 위험을 검증했다는 뜻이 아니다. 그때 proposal bounds는 비어 있고 all-candidate coverage는 NA다.

이 방법의 정당성은 old conditional law가 계속 맞아야 한다는 가정에 의존하지 않는다. 대신 audit와 향후 예측이 동일한 고정 current joint에서 iid라는 가정이 필요하다. audit 창 안의 추가 shift, outcome에 따른 label 선택, dependent samples에 그대로 적용할 수 없다. baseline 대비 확인이지 supervised_all보다 좋다는 보증도 아니다. Learn then Test와 finite-family risk control은 기존 연구 영역이다.[2]

## 5. Static 정보량 패널 결과

strong operator, 과거 class당 2048개로 총 8192 labels, current unlabeled events 2048개에서 다음 결과를 얻었다. 모든 손실은 평가 전용 true joint의 기대 log loss다. 독립 4096개 test 샘플의 손실도 원시 CSV에 있다.

{md(ss)}

law-shift에서 labels 512개는 baseline 2.410267을 EB 1.385711로 낮췄다. 평균 차이 −1.024556, 기술적 구간 [−1.073012,−0.976100]이며 사전 Holm을 통과했다. 그러나 같은 512개를 모두 학습하는 supervised_all 1.297696보다 EB는 0.088015 높고, 이 악화도 Holm을 통과했다. labels 2048에서도 EB 1.321610은 baseline보다 낮지만 supervised_all 1.280706보다 높다.

prior-shift에서는 labels 512까지 EB가 baseline을 유지했다. labels 2048에서 EB는 8/8 spectral을 채택하여 0.527009에서 0.478090으로 약 9.28% 개선했다. 이는 spectral과 동일한 출력을 채택한 결과이며 새로운 prior estimator가 더 좋아졌다는 증거는 아니다. 같은 labels의 supervised_all 0.453676과 label-prior-only 0.450065는 더 낮았다. certified gate가 더 넓은 범위와 분산을 가진 유용한 후보를 채택하는 데 정보가 더 필요함을 보여준다.

stable에서는 EB가 항상 기존 baseline을 유지했다. current-label supervised 모델의 작은 표본 재학습 손실을 피하는 장점이 있었다. 다만 current labels 획득 비용은 이미 지출됐으므로 baseline과 같은 예측 위험을 무료로 얻었다고 표현하지 않는다.

weak operator도 과거 8192 labels·events 2048·current labels 2048에서는 다음처럼 current target 정보를 이용할 수 있었다.

{md(ww)}

weak operator의 event만으로 prior를 역산하기 어려웠던 병목은 current target labels를 추가하면 일부 완화된다. 이 개선은 동일한 unlabeled 정보를 더 공격적으로 역산한 결과가 아니다. 새로운 current target 정보의 비용을 지불한 결과다.

### 식별과 위험인증은 다른 단계다

진단용 검사는 current prior의 CP 구간과 알려진 p0의 불일치, 과거/current conditional-law CP 구간의 분리를 본다. 과거와 현재 cell, 두 검사 종류, 예정 check에 union bound를 적용했다. 이 검사는 policy 결정에 사용하지 않으며 비기각은 안정성 증거가 아니다.

strong law-shift에서는 current 32 labels로 7/8에서 law 변화를 검출했고 128 labels에서는 8/8 검출했다. EB 채택은 32/128에서 0/8, 512에서 8/8이었다. prior-shift도 128 labels에서 8/8 검출했지만 EB 채택은 2048 labels에서 나타났다. 변화를 구분할 정보와 작은 위험 개선을 보증할 정보는 같지 않다.

### 관측된 위험 진단

{md(pd.DataFrame(harm))}

static EB는 1440개 진단행 중 238회, timeline EB는 1728개 진단행 중 98회 보정을 채택했고 관측된 expected-risk 악화 채택은 0이었다. 평가 가능한 audit family 1152/1344행에서 기록된 모든 후보 상한의 truth 미포함은 0이었다. 이는 관측 진단이며 실제 실패 확률 0의 추정이 아니다. 같은 seed와 nested budget, 반복된 무label baseline을 공유하므로 이 행들을 독립 시행으로 간주해 binomial 신뢰구간을 만들지 않는다.

## 6. label 도착 시점과 식별 비용

timeline은 t=0에 새 current cohort가 시작하는 고정분포 episode다. unknown shift 시점을 oracle로 찾아 재시작하는 실험이 아니다. 새 cohort의 분포가 historical reference와 다를 수 있지만 learner에게 world 이름을 주지 않는다. rate 1/8 sentinels per origin, target delay 4/24, 독립 event rate 8과 delay 4를 사전에 정했다. 각 check에는 도착한 prefix만 공급했다.

새 cohort 내 분포가 고정되어 있으므로 누적 complete events를 사용한다. v5의 20-origin pending window와 동일한 정보 조건이라고 주장하지 않는다. 원래 v5에서 같은 context의 pending이 약 5개로 막히던 문제를 단순히 stream을 길게 돌려 해결했다고 표현하지 않는다.

strong·rate 8·t64에서는 다음 결과다. early4에서 current labels 488개, ordinary24에서 328개가 도착했고 양쪽의 총 요청 수는 520개다.

{md(tt)}

law-shift의 EB는 early 1.406594, ordinary 1.505096으로 차이 −0.098502, 기술적 구간 [−0.160946,−0.036058], 사전 Holm p0.022074였다. 같은 wall-clock 시점에 더 많은 현재 labels를 받는 이득이다. 같은 label 수가 주어졌을 때 일찍 받았다는 이유만으로 추정 성능이 달라진 것은 아니다. 양쪽 모두 같은 labels를 모두 학습한 supervised_all보다 EB 손실이 높았다.

첫 검출·첫 채택 시점은 다음과 같다. count0/NA는 t128까지 해당 사건이 없었다는 뜻이다. 이를 무한시간까지 없다는 증거로 바꾸지 않는다.

{md(ident,3)}

strong·rate 8·law-shift의 첫 EB 채택 평균은 early t32, ordinary t56이다. 첫 law 변화 검출은 early8, ordinary32였다. 반면 strong prior-shift는 변화를 검출했어도 t128까지 EB 채택이 없었다. 조기 labels가 모든 종류의 작은 위험 개선을 바로 인증하지는 못했다.

## 7. 정보 비용을 포함한 판정

가격은 실제 통화가 아닌 log-loss에 대응하는 가상 정규화 단위다. 새 forecast batch 1024개를 가정하고 current label request 1unit, expedite surcharge 1unit을 사용했다. 과거 reference는 이미 있는 모델이라는 incremental 관점에서 비용 목적에서 제외했으며 과거 labels 수량은 CSV에 별도로 보존했다. balanced strata를 실제로 모으는 비용과 p0 추정 비용까지 포함한 운영 원가 모델은 아니다.

unit price 0.1일 때 strong static 결과는 다음과 같다.

{md(statics)}

law-shift에서는 EB의 labels512 objective 1.435711이 labels2048 objective 1.521610보다 낮다. 추가 1536 labels가 줄이는 위험은 약 0.0641인데 가정한 추가 비용은 0.15다. prior-shift의 labels2048 EB는 순수 위험은 낮아도 objective 0.678090으로 baseline 0.527009보다 높다. stable에서는 위험이 같은 채로 label 비용만 추가된다.

timeline strong law-shift t64에서 early의 추가 요청 비용은 surcharge 520units다. unit price 0.1에서는 추가 목적값 0.050781보다 위험 감소 0.098502가 커서 early−ordinary objective가 약 −0.047721다. unit price 1에서는 추가 비용 0.507812가 위험 감소보다 커진다. 비용 효율은 가격과 forecast batch 규모에 의존하며 현재 가정의 숫자를 실제 금액으로 변환하지 않는다.

각 timepoint의 요청 수는 누적이다. 여러 timepoint objective를 그대로 더하면 같은 labels를 중복 청구한다. 원시 비용표는 offered/current-used/requested/early-requested/historical-required를 구분한다. supervised_fit의 policy는 fit 절반만 필요하지만 실험은 모든 arm에 같은 총 budget을 제공한다. supervised_all과 label_prior_all의 실제 학습량은 current_labels_used다. fit_labels 필드는 공통 parity-fit 분할 크기를 기록한 것이므로 전체 학습량으로 오인하면 안 된다.

## 8. 사전 primary 통계

사전 family별 Holm 결과는 아래와 같다. improved/worsened는 해당 seed 대조에서 조정된 p가 .05 미만이라는 표시다. 실제 가구 모집단의 일반화나 새 실서비스의 효과를 뜻하지 않는다.

{md(counts)}

Market6, offline9, static12, timeline9의 family를 최종 seed 전에 PROTOCOL.md와 primary_analysis.py에 고정했다. paired-t는 8seed 평균에 대한 기술적 모형이며 혼합분포와 기권의 많은 ties에서 정규성 근사를 쓰는 한계가 있다. 원래 95% 구간은 Holm 동시 구간이 아니다. EB의 조건부 risk bound와 paired-t 유의성 분석은 별개다.

전체 36개 사전 대조는 primary_comparisons.csv에 있다. 넓은 예산표의 유리한 행만 골라 새 primary로 승격하지 않았다. 결과를 보고 후보·gamma·label budgets·시점·가격을 바꾸지 않았다.

## 9. 선행연구와 기여의 범위

| 선행연구 | 기존에 알려진 원리 | v6의 위치 |
| --- | --- | --- |
| Maurer–Pontil2009 [1] | variance-sensitive finite-sample bound | frozen finite候補의paired log-loss risk audit에적용 |
| Learn then Test [2] | 독립calibration과multiple-testing risk control | 현재target labels와도착일정·비용을갖춘energy pilot |
| ForkMerge [3] | target validation으로auxiliary branches평가·결합 | 같은고정후보군의선택·gate상한진단과anchorfactorial |
| Super learner [4] | V-fold prediction으로mixture weights선택 | 공통prior/event contract를보존한whole-tree OOF/refit |
| BBSE [5] | conditional law안정성하의prior shift추정 | law변화와동일event세계에current labels를추가한비교 |
| Calibration-Aware Online Adaptation2026 [6] | online prior추정과finite calibration오차 | conditional-law misspecification을현재audit로점검하는제한적pilot |

새 concentration inequality, 새 stacking 원리, 임의 drift에서의 무조건 안전성을 주장하지 않는다. 기여 후보는 현재 정보·출력 정합성·발행 시점·같은 label 비용을 명시한 문제 정의와 실행 가능한 검증 구조다. 실험적으로는 강한 supervised 대조군을 이기지 못한 경우와 안정 조건에서 보호한 경우를 동시에 보여준다.

[1] https://www.cs.mcgill.ca/~colt2009/papers/012.pdf

[2] https://arxiv.org/abs/2110.01052

[3] https://proceedings.neurips.cc/paper_files/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html

[4] https://pubmed.ncbi.nlm.nih.gov/17910531/ DOI10.2202/1544-6115.1309

[5] https://proceedings.mlr.press/v80/lipton18a.html

[6] https://proceedings.mlr.press/v337/jeong26a.html

## 10. 검증과 남은 범위

16개 검사가 통과했다. 여기에는 native oracle 전역해, MSE 해, test-label 비간섭, OOF 분리·공통 contract, audit 이후의 후보 불변성, pre-audit 전체 range, future-label prefix 비간섭, same-event 무label 불가능성, agnostic witness, 상한 산식, joint/tree 정합성이 포함된다. sentinel/timeline의 최대 coherence 오차는3.33e−16이다. offline의 최대 local coherence 오차는9.95e−12, root-leaf 오차는1.34e−11로 별도 확인했다.

최종 seed 실행 전에 잠근 26개 파일 hash가 변하지 않았고 별도 process 재현에서{repro['csv_files']}개 CSV가 모두 byte-identical이었다. 이 검증은 동일 실험 재현이며 독립적인 추가 성능 실험이 아니다. source/config/프로토콜은 결과 후 변경하지 않았다. 최초 검사와 debug도 실패 없이 통과했다.

이번 범위에 포함하지 않은 내용은 Market의 native-loss 학습, 실제 다중 가구 외부 검증, adaptive sentinel 구매 정책, audit 내 추가 shift, outcome-dependent label 도착, 완전한 v5 진행형 stream에 새 sentinel을 통합한 end-to-end replay다. timeline은 고정 current cohort의 일정 접근 pilot이다. 다음 작업은 이 한계를 명시한 채로 수행해야 한다.
'''
    text=text.replace('frozen finite候補','frozen finite 후보')
    (ROOT/'METHODS_RESULTS.md').write_text(text)
    return len(text.encode())

if __name__=='__main__':print(main())
