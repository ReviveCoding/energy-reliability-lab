"""Derived reporting only; never changes frozen experiment inputs or results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE/'results'


def table(frame):
    def item(x):
        if isinstance(x, (float, np.floating)):
            return '' if not np.isfinite(x) else f'{x:.8g}'
        return str(x).replace('|', '/')
    columns = [str(x) for x in frame.columns]
    return '\n'.join(['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']+
                     ['| '+' | '.join(item(x) for x in row)+' |' for row in frame.itertuples(index=False, name=None)])


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def main():
    cfg = json.loads((HERE/'protocol.json').read_text())
    summary = json.loads((P/'summary.json').read_text())
    verify = json.loads((HERE/'reproduction.json').read_text())
    event_recheck = json.loads((HERE/'CERTIFICATE_EVENT_RECHECK.json').read_text())
    read = lambda name: pd.read_csv(P/(name+'.csv'), float_precision='round_trip')
    d, cert, primary, macro, cellwise = [read(n) for n in
        ('per_seed','certificate_per_seed','primary_comparisons','macro_per_seed','cellwise_primary_contrasts')]
    cell = d.groupby(['mechanism','cell','method']).response_mae_kwh.mean().unstack()
    means = macro.groupby('method')[['response_mae_kwh','mean_observed_pairs']].mean()
    certificates = cert.groupby('method').agg(
        audits=('seed','size'), accepted=('accepted','sum'), menu_harm=('harmful_adoption','sum'),
        margin_failure=('margin_failure_adoption','sum'),
        simultaneous_event_failure=('family_confidence_event_contains_truth',lambda a:int((~a).sum())))
    accepted = d[d.accepted.eq(True)].copy()
    accepted['continuous_mse_harm'] = accepted.delta_reference_mse_kwh2 > 1e-12
    accepted['continuous_mae_harm'] = accepted.delta_reference_mae_kwh > 1e-12
    harm = accepted.groupby('method')[['continuous_mse_harm','continuous_mae_harm']].sum()
    certificate_summary = certificates.join(harm).fillna(0).reset_index()
    union = accepted[accepted.continuous_mse_harm | accepted.continuous_mae_harm]
    event_by_seed = cert.groupby('seed').family_confidence_event_contains_truth.agg(lambda a:int((~a).sum()))

    def comparison(a, b):
        av = macro[macro.method == a].set_index('seed').response_mae_kwh
        bv = macro[macro.method == b].set_index('seed').response_mae_kwh
        delta = av-bv
        return {'candidate':a,'reference':b,'candidate_mae_kwh':float(av.mean()),
                'reference_mae_kwh':float(bv.mean()),'mean_difference_kwh':float(delta.mean()),
                'relative_change_percent':float(100*(av.mean()/bv.mean()-1)),
                'wins':int((delta < -1e-12).sum()),'losses':int((delta > 1e-12).sum()),
                'ties':int((abs(delta) <= 1e-12).sum())}
    decomposition = [comparison(a,b) for a,b in [
        ('common_k1_alpha4_uniform','common_k1_uniform'),
        ('common_k2_alpha4_uniform','common_k2_uniform'),
        ('common_k2_alpha4_uniform','common_k1_alpha4_uniform'),
        ('common_k4_uniform','common_k1_alpha4_uniform'),
        ('common_k4_uniform','common_k1_uniform')]]
    strong_comparisons = [comparison(a,b) for a,b in [
        ('target36_audit36_frozenref','family4_fit36_audit36_frozenref'),
        ('target36_audit36_uniform','target36_audit36_frozenref'),
        ('target48_audit24_uniform','target36_audit36_frozenref'),
        ('target60_audit12_uniform','target36_audit36_frozenref')]]
    lower = int(((primary.p_holm_4<.05)&(primary.mean_difference<0)).sum())
    worse = int(((primary.p_holm_4<.05)&(primary.mean_difference>0)).sum())
    findings = {'version':'physical-v8','core_per_seed_rows':len(d),'seeds':cfg['seeds'],
        'methods':27,'cells_per_seed':12,'primary_family':'physical_macro_4',
        'primary_count':len(primary),'t_holm_improved':lower,'t_holm_worse':worse,
        't_holm_unresolved':len(primary)-lower-worse,'primary':primary.to_dict('records'),
        'practical_threshold_fraction':.01,
        'candidate_count_decomposition_exploratory':decomposition,
        'strong_control_comparisons_exploratory':strong_comparisons,
        'audit_rows':len(cert),'adoptions':int(cert.accepted.sum()),
        'finite_menu_harmful_adoptions':int(cert.harmful_adoption.sum()),
        'finite_menu_margin_failure_adoptions':int(cert.margin_failure_adoption.sum()),
        'simultaneous_event_failures':int((~cert.family_confidence_event_contains_truth).sum()),
        'event_failure_counts_by_seed':event_by_seed.to_dict(),
        'continuous_mse_harm_rows':int(accepted.continuous_mse_harm.sum()),
        'continuous_mae_harm_rows':int(accepted.continuous_mae_harm.sum()),
        'continuous_either_harm_rows':len(union),
        'continuous_either_harm_unique_seed_cells':len(union[['seed','mechanism','cell']].drop_duplicates()),
        'confidence_margin_failure_rows':cert[cert.margin_failure_adoption].to_dict('records'),
        'certificate_event_recheck':event_recheck,
        'retained_deployable_baseline':'target36_audit36_frozenref',
        'retained_baseline_actual_pairs':72,
        'retained_baseline_continuous_mae_kwh':float(means.loc['target36_audit36_frozenref','response_mae_kwh']),
        'uniform_frontier_does_not_establish_improvement':True,
        'same_audit_candidate_experiment_has_unused_source_cost':True,
        'reproduction':{k:v for k,v in verify.items() if k not in ('files','lock_checks')},
        'limitations':['synthetic simulated physical system','known independent Gaussian noise',
                      'finite12pointmenu certificate only','no MAE or population certificate',
                      'macro equally weights an artificial12celldesign','16seed independence, cells correlated withinseed',
                      't test normal-approximation assumptions; sign sensitivity does not test mean equivalence',
                      'unresolved is not equivalence or noninferiority','source transfer effect not fed as oracle flag to learner']}
    (HERE/'KEY_FINDINGS.json').write_text(json.dumps(clean(findings),ensure_ascii=False,indent=2)+'\n')

    sections = [r'''# PhysicalTwin v8 개선 설계·적용·재확인

## 1. 결론

개선 후보를 구현하고 사전 고정한16개 새로운 seed로 확인했으나, 네 가지 primary 비교에서 통계적으로 확정된 성능 개선은 없었다. 검증 관측을 더 줄여 학습에 쓰는60/12는 평균 MAE가 나빠졌다. 후보를 늘려 얻는 이득은 다중검정 보수성에 따른 손실과 상당 부분 상쇄됐다.

따라서 기존의 타깃 학습36·contrast 검증36·frozen 복귀 규칙을 유지한다. 새로운 균등 할당을 기존 좋은 할당의 대체재로 채택하지 않는다. 이번 적용의 성과는 어떤 복잡도를 추가해야 하는지에 대한 구분을 명확하게 하고, 비용을 낮추려는 개선이 실제로 유효한지 반증 가능한 실험으로 확인한 데 있다.

성능 개선을 확인하지 못했다는 사실과 구현 검증 성공은 서로 다른 판단이다. 구현과 수치 결과는 독립 프로세스에서 재현됐으며, 물리 제약·자료 분리·비용·동일 관측 비교의 불변식은 통과했다.

## 2. 이전 결과에서 개선이 필요했던 부분

v7은 무료 원래 물리 모델로 돌아가는 경로와 독립 타깃 검증을 마련했다. 이 부분과 gray4·gray7 basis, anchor, 효율 제약은 보존했다. 수정이 필요한 부분은 세 가지였다.

- 타깃 학습과 검증 사이의 예산 배분이36/36에 고정돼 있어 검증의 기회비용을 분리하기 어려웠다.
- 네 후보 검증은 후보 수뿐 아니라 source 자료와 관측 할당까지 바꿔, 성능 차이를 후보 확장에만 돌릴 수 없었다.
- 144쌍을 쓰는 source 결합 방법이72쌍의 타깃 전용 대조보다 실질적으로 나은지 분명하지 않았다.

검증 기준을 바꾸어 무료 frozen 복귀가 가능해졌을 때의 개선은 유해한 수정을 거절하는 효과다. 그 감소율을 새로운 학습 모델의 성능으로 표현하지 않는다. 이번에도 frozen은 비용0인 독립 대조로 남겼다.

## 3. 사전에 설계하고 적용한 변경

### 3.1 타깃72쌍의 학습·검증 배분

| 방법 | source 학습 | target 학습 | target 검증 | 실제 합계 | 메뉴점당 반복 |
|---|---:|---:|---:|---:|---:|
| target36_audit36_uniform | 0 | 36 | 36 | 72 | 3 |
| target48_audit24_uniform | 0 | 48 | 24 | 72 | 2 |
| target60_audit12_uniform | 0 | 60 | 12 | 72 | 1 |
| target72_gray7 | 0 | 72 | 0 | 72 | 검증 없음 |
| 기존 target36_audit36_frozenref | 0 | 36 | 36 | 72 | contrast에 따라 사전 배분 |

새 frontier의 검증은 모두 동일한12점 메뉴에서 균등 배분한다. 따라서 한 점당 반복수가3·2·1로 분명하다. 후보 방향에 따라 할당도 바뀌는 효과를 이번 배분 비교에 섞지 않기 위한 설계다. 기존 contrast 할당의 성능상 이점을 제거한 것이 아니라, 별도 강한 대조로 그대로 유지했다.

### 3.2 같은 자료와 관측에서 후보 수만 변경

모든 공통 후보 실험은 source72·targetfit36·audit36을 구매하고, 같은 검증점에서 같은 세 반복 관측을 사용한다.

| 후보군 | 사전 고정 후보 | 후보별 alpha |
|---|---|---:|
| K1 | target36 gray7 | 0.025 |
| K2 | K1와 target36 gray4 | 0.025/2 |
| K4 | K2와 pooled72+36 gray7·gray4 | 0.025/4 |

K1·K2의 source72는 실제 구매했지만 모델에서 쓰지 않는 진단 비용이다. 원시표의 diagnostic_unused_source=true가 이를 드러낸다. 이144쌍 진단을72쌍의 배포 방법으로 잘못 표시하지 않는다. 배포용 target36 방법은 실제로72쌍만 사용한다.

K1·K2에 대해서는 후보별 alpha를0.025/4로 고정한 추가 진단도 구현했다. 이로써 같은 후보의 다중검정 penalty와, 같은 critical value에서 후보를 더 제공한 효과를 구분한다. 이 보조 비교를 primary 가설로 추가하지 않았다.

### 3.3 자료와 물리 모델

3개 시뮬레이터 mechanism은 no_order·weak_order·strong_order이고, 각 mechanism에서 matched·temperature_only·degradation_only·temperature_and_degradation 네 조건을 평가한다. 학습기는 SOC·온도·명령·잡음 있는 응답을 받으며 mechanism 강도나 열화 flag를 받지 않는다.

source144, target72, audit 메뉴12점, 평가1,024쌍은 서로 다른 RNG stream을 쓴다. 각 seed 내부에서는 여러 방법에 공통 prefix와 관측잡음을 제공한다. 같은 자료의 재사용은 paired 비교의 분산을 줄이지만 조건·방법 행을 독립 표본으로 만들지 않는다.

pair마다 물리 rollout 두 번을 계산한다. 비용 상한144쌍은 사용량과 구분한다. frozen은0, 타깃 전용은72, source72+target72와 source를 사용하는 후보군은144쌍이다. 후보 네 개를 같은 audit36으로 검사했다고144개의 audit 관측을 청구하지 않는다.

## 4. 검증 수학과 적용 범위

고정 메뉴점의 가중치를 (w_i), frozen 예측을 (r_i), 후보 방향을 (d_{ik}=f_{ik}-r_i), 참 평균 응답을 (mu_i)라 두자. 반복 관측의 평균은 다음을 따른다.

\[
\bar Y_i\sim N(\mu_i,\sigma^2/n_i),\qquad \sigma=0.04\;\mathrm{kWh}.
\]

후보별로 다음을 계산한다.

\[
S_k=\sum_i w_i d_{ik}^2,\quad
\widehat G_k=\sum_i w_i d_{ik}(\bar Y_i-r_i),\quad
V_k=\sum_i w_i^2d_{ik}^2\sigma^2/n_i.
\]

혼합계수 (lambda\in[0,1])의 실제 고정 메뉴 MSE 차이는 (S_k\lambda^2-2G_k\lambda)다. 후보별 단측 상한은 다음과 같다.

\[
U_k(\lambda)=S_k\lambda^2-2\widehat G_k\lambda
+2z_{1-\alpha/M}\sqrt{V_k}\lambda,
\]

여기서 (alpha=0.025), (M\ge K)이다. 보통 (M=K), 고정 critical value 진단은 (M=4)다. 채택 후보와 계수는 다음과 같이 계산한다.

\[
\widehat\lambda_k=\operatorname{clip}_{[0,1]}
\left(\frac{\widehat G_k-z_{1-\alpha/M}\sqrt{V_k}}{S_k}\right).
\]

방향이0이면 계수를0으로 처리한다. 모든 후보의 (U_k(\widehat\lambda_k)) 중 최소값을 선택하고, 그 값이 (-10^{-5}\;\mathrm{kWh}^2)보다 작을 때만 수정한다. 거절하면 frozen 계수를 정확하게 복구한다.

각 후보의 Gaussian moment 사건을 합집합 부등식으로 묶으면, 고정된 한 방법에서 모든 후보와 모든 양의 혼합계수의 상한이 동시에 유효한 사건의 확률은 적어도 (1-\alpha)다. 이 사건 위에서는 검증 결과로 후보와 계수를 선택해도 선택된 모델의 메뉴 MSE 차이가 상한보다 크지 않다. 후보·자료 할당을 audit 결과로 다시 학습하면 이 논리가 유지되지 않으므로 그런 경로를 만들지 않았다.

이는 새 일반 정리가 아니다. 기존의 Gaussian 선형 contrast와 동시 선택 논리를 이번 비용 설계에 맞게 적용했다. LTT의 학습·검증 분리와 다중가설 위험 제어 원칙은 선행 방법론이며, 본 실험의 더 강한 Gaussian 가정을 LTT의 분포무관 보장으로 표현하지 않는다.[1]

고정 메뉴 MSE와 독립 연속 입력 평가의 MSE·MAE는 별개다. 가중치가 고정인12점 메뉴에서의 보장이 전체 SOC·온도·명령 분포나 실제 장비의 안전을 보장하지 않는다. 특히 source와 고온 target은 온도 support가 겹치지 않고, degradation은 조건부 응답 법칙도 바꾼다. 공변량 이동만을 다루는 중요도 가중 위험 제어를 그대로 적용할 수 있는 조건이 아니다.[2]

## 5. 실험과 통계

최종 실행 전 코드·protocol·읽기 전용 dependency8개의 hash를 고정했다. 최종16seed는 debug9918103과 분리했다. 27방법×12조건×16seed로 독립 평가5,184행을 얻었다. 각 seed의12조건을 같은 비중으로 평균한 macro MAE가 primary 지표다. 이 가중치는 실제 장비 분포의 빈도가 아니라 사전에 설계한 시뮬레이션 조건의 가중치다.

사전 비교는48/24 대36/36,60/12 대36/36,K2 대K1,K4 대K1 네 개다. 양측 paired t 검정의 p값을 네 비교 안에서 Holm 보정한다. 정확한 양측 sign 검정도 동일한 네 비교 안에서 별도로 Holm 보정해 민감도를 제시한다. sign 검정은 평균 차이의 t 검정과 같은 귀무가설을 검정하지 않으며, 어느 쪽이든 유의하면 성공으로 취급하지 않는다.[4]

점별95% paired 신뢰구간은 다중성 보정 구간이 아니다. 평균 MAE1% 감소를 실질적 차이의 설명 기준으로 사전에 정했지만, 이 기준을 만족한 점추정만으로 안정된 개선이라고 결론내리지 않는다. 조건별48비교와 그 밖의 비교는 탐색 분석으로 표시한다.

## 6. 사전 primary 결과
''']
    sections.append(table(primary[['contrast_id','candidate_mean','reference_mean','relative_change_percent',
                                   'ci_low','ci_high','p_holm_4','p_sign_holm_4','wins','losses']]))
    sections.append('''MAE와 차이 구간의 단위는 kWh이고 상대 변화율은 %다. wins는 MAE가 더 작은 seed 수다.

48/24는 평균0.738% 감소했지만16seed 중6개만 개선됐다. K2는 평균1.857% 감소했으나 개선 seed는7개였으며, 다중성 보정 후 유의하지 않았다. 둘 다 평균 감소를 일관된 개선으로 확대할 수 없다. 60/12는 평균5.961% 악화했고12개seed에서 나빴다. 보정 p값0.0817은 유의 수준0.05를 통과하지 않았으므로 확정된 악화라고 표시하지 않지만, 검증 표본을12개까지 줄이는 선택을 지지하는 결과도 아니다.

네 비교 모두 미해결로 분류한다. 이는 동등성이나 비열등성이 입증됐다는 뜻이 아니다.

## 7. 기존 강한 대조와 비용
''')
    chosen = ['frozen_base','target72_gray7','target36_audit36_frozenref','family4_fit36_audit36_frozenref',
              'target36_audit36_uniform','target48_audit24_uniform','target60_audit12_uniform',
              'common_k1_uniform','common_k2_uniform','common_k4_uniform']
    sections.append(table(means.loc[chosen].reset_index()))
    sections.append('''기존 contrast36/36의 macro MAE는0.028496 kWh,144쌍을 쓰는 기존 family4는0.028231 kWh다. 타깃 전용은 관측 비용을50% 줄이면서 점추정 MAE가0.939% 높다. 이 차이는 비용·오차 교환을 보여 주며, 비열등성 보장은 아니다.

새48/24와60/12의 균등 검증은 기존 contrast36/36보다 각각2.589%,9.512% 높다. 기존 contrast 할당은 동일36/36 균등 할당보다12개 조건 모두에서 평균 MAE가 낮다. 따라서 공정한 후보 수 실험을 위해 사용한 균등 할당을 운영 개선으로 추천할 이유가 없다.

target72_gray7의 평균 MAE가 가장 낮지만 독립 검증 관측을 전혀 구매하지 않는다. 평균 정확도와 검증 보장을 같은 목적함수로 간주하지 않으며, 이 대조가 모든 위험 기준에서 우월하다고 주장하지 않는다.

## 8. 조건별 결과와 실패 방향
''')
    selected = ['target36_audit36_frozenref','target36_audit36_uniform','target48_audit24_uniform',
                'target60_audit12_uniform','target72_gray7','family4_fit36_audit36_frozenref']
    sections.append(table(cell[selected].reset_index()))
    sections.append('''모든 값은 seed16개의 평균 MAE(kWh)다. target48/24는 열화만 있는 조건에서 더 많은 학습 자료가 도움이 되는 방향을 보였지만, 고온과 열화가 동시에 있는 조건에서는 악화됐다. macro 평균 하나로 이 이질성을 숨기지 않는다.

source72+target72를 함께 학습한 gray7과 target72 전용을 비교하면, 세 mechanism의 열화 두 조건인6개 cell에서는 타깃 전용이 더 낮은 MAE를 보였고, matched·temperature_only인6개 cell에서는 pooling이 더 낮았다. 새seed에서도 source의 도움 여부가 조건에 따라 뒤바뀐다. 이 결과를 이용해 simulator 열화 flag를 배포 선택기에 넣지 않았다.

## 9. 후보 확장과 다중검정 비용의 분해
''')
    sections.append(table(pd.DataFrame(decomposition)))
    sections.append('''다음 분해는 사전에 추가한 진단 arms의 탐색 요약이다. K1에서 후보를 유지한 채 alpha를0.025에서0.025/4로 낮추면 macro MAE가3.636% 높아지고16seed 모두 나빠졌다. 더 보수적인 상한이 혼합계수를 줄이기 때문이다. K2에서도 같은 방향이 나타났다.

반대로 alpha/4를 고정하면 K1에서 K4로 후보를 늘릴 때 평균 MAE가3.456% 낮아진다. 후보 확장 자체에는 유용한 선택 기회가 있지만, 자연스러운 alpha/K 보정을 포함한 K4와 K1의 전체 차이는+0.055%로 상쇄된다. 따라서 "후보를 더 넣으면 좋다" 또는 "후보 확장은 쓸모없다"라는 단정 대신 이 두 효과를 분리해서 다뤄야 한다.

K4에서 선택된 후보가 source를 포함했는지 분석할 수 있지만, 같은 audit 결과로 후보군을 사후 축소한 뒤 원래의 alpha를 다시 사용하지 않는다. 그런 규칙을 만들려면 다음 프로토콜과 새로운 관측에서 평가해야 한다.

## 10. certificate와 연속 평가의 재확인
''')
    sections.append(table(certificate_summary))
    sections.append(f'''2,496건의 방법별 certificate 중2,167건이 수정안을 채택했다. 고정 메뉴에서 reference보다 MSE가 높아지는 채택은0건이다. 다만 사전 실질 margin을 충족하지 못한 채택은1건이었다. seed18653·no_order·temperature_only의 기존 source72_targetaudit72_gray4ref 방법이며, 실제 MSE 차이는 약−0.000007 kWh²로 이득은 있었지만 요구한−0.00001 kWh²에 못 미쳤다. 이 행의 동시 confidence 사건은 실패로 기록돼 있다.

전체 동시사건 실패는{findings['simultaneous_event_failures']}건이다. 이 중 seed18433과18769에{int(event_by_seed.loc[18433]+event_by_seed.loc[18769])}건이 모인다. 여러 방법·조건이 공통 잡음을 사용하므로 이2496행은 독립 Bernoulli 표본이 아니다. 관측된 실패 비율을 nominal alpha의 정확한 경험적 보장으로 제시하지 않는다. 이론은 고정한 한 방법의 조건부 사건을 다루고, 모든 방법·조건·seed에 대한 전역 보장을 주장하지 않는다.

재검토에서는2496행 각각이 한 방법의 후보 K개 moment 사건을 모두 결합한 사건인지 다시 확인했다. 후보별4032행이나 메뉴점별29952행을 잘못 센 것이 아니었다. 원래 RNG stream과 시뮬레이터를 다시 계산하여 모든 관측 평균과 event flag가 정확하게 일치함을 확인했다. 평균 재구성의 최대 오차는0이다. sigma0.04는 pair 응답에 한 번 더한 잡음의 표준편차이며, 두 rollout 각각에 더한 잡음의 표준편차가 아니다. 따라서 평균 관측의 분산은0.04²/n이다. 원생성기의13,824개 잡음값 표본 표준편차는0.040155 kWh였다.

추가로 최종 학습 방향을 그대로 둔24개 조건부 설계에서 새 Gaussian 잡음20만 회를 생성해 moment 정규화를 확인했다. 별도 RNG seed771810399를 썼으며 모델·후보·할당을 조정하지 않았다. K1의 조건부 실패율 추정은0.02439∼0.02571(평균0.024925), K4는0.007255∼0.021465였다. K1의 Monte Carlo 표준오차는 약0.00035이며, 이 진단은 알려진 Gaussian 분산의 구현 오류를 찾기 위한 확인이다. 추가 predictive 성능 실험이나 이론 보장의 증명이 아니다.

상한이 실제 차이를 덮지 못했더라도 실제 차이가 여전히 충분히 음수이면 채택의 손해는 발생하지 않는다. 따라서 bound 사건 실패142건과 실제 메뉴 MSE 해악0건은 양립한다. 이론적 유효성은 고정 후보·할당·알려진 Gaussian 잡음이라는 조건에서 도출되며, 관측된 해악0건에서 추론하지 않는다.

seed별 사건 실패 분율은 다음과 같다. 분율의 분모156은 한 seed의13개검증방법×12조건이며 서로 독립이 아니다.

{table(pd.DataFrame(event_recheck['per_seed']))}

독립1,024쌍 연속 입력 평가에서는 채택된 모델 중 MSE가 reference보다 높은 방법행{findings['continuous_mse_harm_rows']}건, MAE가 높은 방법행{findings['continuous_mae_harm_rows']}건이 관찰됐다. 합집합은{len(union)}방법행이고 고유 seed×mechanism×cell로는{findings['continuous_either_harm_unique_seed_cells']}개다. MSE와 MAE 실패를 같은 사건으로 합치지 않았다. 공통 K1과 저비용 target36의 동일 예측도 서로 다른 방법행으로 기록되므로 합계는 독립 실패횟수가 아니다.

이는 메뉴 보장과 연속 분포 성능의 범위가 다르다는 점을 실제 결과로 보여 준다. 기존 contrast36/36은 이번 표본에서 연속 MSE·MAE 악화가 모두0건이지만, 그 관측으로 population 보장을 새로 주장하지 않는다.

## 11. 구현 검증과 재현

불변식22개가 사전·최종 검사 모두 통과했다. 확인한 내용은 무료 frozen의 정확한 표현과 복귀, anchor·효율 제약, 학습과 검증 분리, 알려진 Gaussian 평균분산, 모든 후보를 덮는 alpha 분모, 동일 K실험의 audit·첫 후보 일치, 실제 물리 비용이다.

최종 실행은{verify['final_elapsed_seconds']:.3f}초, 별도 프로세스 재현은{verify['reproduction_elapsed_seconds']:.3f}초가 걸렸다.14개 CSV와 models.json이 모두 byte 단위로 동일했다. 이 시간은 전체 suite의 벽시계 시간이며 개별 알고리즘 속도의 비교가 아니다.22개 검사는 성능 차이를 증명하는 통계 표본이 아니고, 재현16seed도 최초16seed와 동일하여 표본 수를32로 늘리지 않는다.

runtime은 Python3.12.14·NumPy2.3.5·SciPy1.17.0·pandas2.2.3이며 CPU 한 스레드로 실행했다. constrained gray fit의 SLSQP 구조는 기존 구현을 유지했다.[3] v1∼v7의 실험 파일은 수정하지 않았다. 이번 Physical 구현에서는 실패한 사전 코드나 결과에 대한 수정이 발생하지 않았다. 추가 certificate 재검토 내용을 넣기 전의 최초 보고서와 요약은 audit_archive/before_certificate_event_recheck_expansion에 보존했고, 원래 v7 코드와 결과도 비교 원본으로 남겼다.

## 12. 다음 개선의 우선순위

1. 기존 contrast36/36을 운영상 기준으로 유지한다. 이번 균등 frontier에서 관찰한 성능을 근거로 좋은 할당을 교체하지 않는다.
2. 다음 실험에서 target-only K2를 실제 비용72로 구현하고 같은 contrast 기준과 비교할 수 있다. 이번 공통 K2는 의도적으로144를 구매한 진단이며 사후에 비용을72로 재표시하지 않는다.
3. source의 가치를 학습 자료만으로 추정하는 선택 규칙을 고려하되, 열화 flag를 보거나 검증 labels로 후보군을 재설계하지 않는다. 선택된 source 후보의 이득과 구매비용을 함께 평가해야 한다.
4. 더 넓은 검증 메뉴는 연속 분포 대표성을 높일 수 있지만 점당 반복을 줄인다. 알려진 잡음 가정과 메뉴 예산을 유지한 별도 프로토콜에서 이 교환을 검증해야 한다.
5. 실제 장비 또는 별도 시뮬레이터에서 잡음·응답 법칙을 확인하기 전까지 실제 운용 성능이나 분포무관 안전 보장으로 확대하지 않는다.

이 항목들은 완료한 결과와 구분된 후속 가설이다. 이번 최종seed를 보고 계수·후보·배분을 조정해 같은 결과에 다시 평가하지 않았다.

## 13. 참조와 근거 위치

- [1] Angelopoulos 외, Learn then Test. 학습·검증 분리와 다중가설 위험 제어의 선행 방법론. https://arxiv.org/abs/2110.01052
- [2] Almeida 외, High Probability Risk Control Under Covariate Shift,2025. 공변량 이동의 중요도 가중 위험 제어와 본 실험의 응답법칙 변화 범위를 구분하는 근거. https://proceedings.mlr.press/v266/almeida25a.html
- [3] SciPy SLSQP 공식 문서. 문서 현재판과 runtime1.17.0을 구분한다. https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html
- [4] SciPy binomtest 공식 문서. 정확한 양측 sign 민감도 분석 구현. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html

직접 결과의 근거는 results/per_seed.csv·primary_comparisons.csv·cellwise_primary_contrasts.csv·certificate_per_seed.csv·macro_per_seed.csv다. 비용과 관측 일치는 observation_costs.csv·menu_audit.csv·query_ledger.csv에서 확인할 수 있다. 재현 근거는 reproduction.json·FINAL_VERIFICATION.json, 사전 규칙은 protocol.json·protocol_lock.json이다. 동시사건과 분산의 독립 재검토는 CERTIFICATE_EVENT_RECHECK.json·certificate_event_recomputed.csv·audit_certificate_failures.py에 기록했다.
''')
    report = '\n\n'.join(sections).rstrip()+'\n'
    if '\u2014' in report or '*' in report:
        raise AssertionError('User-facing style check failed')
    (HERE/'METHODS_RESULTS.md').write_text(report)
    grains = {
        'per_seed':['seed','mechanism','cell','method'],
        'finite_menu_per_seed':['seed','mechanism','cell','method'],
        'certificate_per_seed':['seed','mechanism','cell','method'],
        'candidate_certificates':['seed','mechanism','cell','method','candidate_name'],
        'menu_audit':['seed','mechanism','cell','method','point_index'],
        'query_ledger':['seed','mechanism','data_id','point_index','replication'],
        'observation_costs':['seed','mechanism','cell','method','stage'],
        'data_split_audit':['seed','mechanism','cell','method'],
        'bank_hashes':['seed','data_id'],
        'aggregate':['suite','mechanism','cell','method','metric'],
        'paired':['suite','mechanism','cell','candidate','reference','metric'],
        'primary_comparisons':['contrast_id'],
        'cellwise_primary_contrasts':['contrast_id','mechanism','cell'],
        'macro_per_seed':['seed','method']}
    inventory = {'version':'physical-v8','core_results_table':'results/per_seed.csv',
        'independent_unit':'seed16; method/cell rows share data and are correlated',
        'tables':[{'path':'results/'+name+'.csv','rows':n,'grain':grains[name],
                  'role':'core performance' if name=='per_seed' else 'derived/diagnostic, not extra independent observations'}
                  for name,n in summary['row_counts'].items()],
        'units':{'response_mae_kwh':'kWh','response_mse_kwh2':'kWh^2','trajectory_mae_kwh':'kWh',
                 'menu_mse_kwh2':'kWh^2','upper':'kWh^2','radius':'kWh^2',
                 'n_observed_pairs':'physical pairs','n_physical_rollouts':'2 per physical pair',
                 'relative_change_percent':'percent','lambda':'dimensionless'},
        'primary_family':'4 macro contrasts tHolm4; signHolm4 sensitivity; cellwise48 exploratory',
        'certificate_scope':'per arm conditional known Gaussian fixed12point menu; alpha.025/certificate_tests; no global family across arms/cells/seeds',
        'cost_warning':'common K1/K2 actual144 including diagnostic_unused_source72; target-only actual72; frozen0',
        'missing_values':'Audit-related fields for non-audited methods are inapplicable, not zeros',
        'frozen_sources':'protocol_lock.json', 'numerical_reproduction':'reproduction.json',
        'post_run_diagnostic':{'path':'certificate_event_recomputed.csv','rows':2496,
            'grain':['seed','mechanism','cell','method'],
            'role':'recomputed same finite-menu family events, not additional experiments',
            'report':'CERTIFICATE_EVENT_RECHECK.json'}}
    (HERE/'result_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+'\n')
    review = f'''# PhysicalTwin v8 검토 기록

## 변경과 보존

v7의17개 방법·gray basis·물리 anchor·효율 제약·frozen 복귀·독립 검증 수학을 유지했다. 새 frontier3개·공통 후보 진단5개·미검증 학습 대조2개를 추가해 총27개 방법이 됐다. v1∼v7은 읽기 전용이다.

## 사전 검토

root의 검토를 반영해 frontier는 모두 균등12점 관측으로 고정했다. 후보 수 진단은 동일 관측과 비용을 맞추고 K1/K2의 unused source 비용을 명시했다. alpha4 보조 arms는 후보 확장과 보정 penalty를 분리한다. Primary는12조건 macro4대조이며16seed·tHolm4·signHolm4·1%설명 기준을 최종 실행 전에 고정했다.

## 실행

- 사전22개 불변식 통과, debug9918103은 final에서 제외.
- source·protocol·dependency8개 hash 고정 후16개 final seed 실행.
- 최종 결과를 보고 code·protocol·후보·배분을 바꾸지 않음.
- 새 프로세스 재현14 CSV·models.json 모두 byte 일치.
- 최종22개 불변식 및8개 locked file hash 일치.

## 해석 재검토

Primary4개는 모두 유의하지 않다. K2의−1.857% 평균만으로 개선을 주장하면16seed 중7개만 좋아진 점을 숨기므로 이를 교정해 명시했다. 이 해석 점검은 보고서 생성 전에 수행한 검토이며 초안 보고서를 이미 배포하거나 덮어쓴 것은 아니다.

고정 메뉴 위해0과 practical margin실패1을 구분했다. 동시사건 실패142건을 공개하고, 공유noise 때문에2496건을 독립 표본으로 보지 않는다. 연속평가 MSE10·MAE20·합집합21방법행을 구분했다. 같은 예측의 다른 방법행 중복이 있으므로 고유 seed×cell11개도 함께 기록했다.

좋은 기존 contrast36/36이 새균등36/36보다12/12조건에서 더 나아 기준을 유지한다. 같은조건의관측비용72와144를 혼동하지 않는다. 원래 v7 결과는 원본으로 남아 있으며, 이번 구현에서 실패한 코드수정이나 재실험 retuning은 없었다.

추가 독립 검토 요청에 따라 certificate2496행의 사건단위와 모든관측평균을 원생성기에서 재계산해 정확일치를 확인했다. sigma=.04는pair응답잡음으로분산정규화가맞았다. 조건부 Gaussian20만draw 진단은오직계산확인이며새predictive성능증거가아니다. 원래 보고서5개는 audit_archive/before_certificate_event_recheck_expansion에 보존하고, 이추가내용을현재보고서·KEY_FINDINGS에반영했다. 실험 source·protocol·최종결과는그대로다.

## 검증 상태

상태 passed. 최종 {verify['final_elapsed_seconds']:.3f}초, 독립재현 {verify['reproduction_elapsed_seconds']:.3f}초. 소프트웨어 재현을 새로운 성능표본으로 계산하지 않는다. 성능의 통계적 결론은4개 미해결이다.
'''
    (HERE/'REVIEW_LOG.md').write_text(review)
    print(json.dumps({'report_bytes':len(report.encode()),'primary_count':4,'core_rows':len(d),
                      'csv_reproduced':14,'status':'report generated'},ensure_ascii=False))


if __name__ == '__main__':
    main()
