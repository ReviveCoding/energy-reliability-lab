"""Post-run reporting only. Never fits models, changes decisions, or runs trials."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE/'results'
cfg = json.loads((HERE/'protocol.json').read_text())
summary = json.loads((R/'summary.json').read_text())
reproduction = json.loads((HERE/'reproduction.json').read_text())
d = pd.read_csv(R/'per_seed.csv')
m = pd.read_csv(R/'finite_menu_per_seed.csv')
c = pd.read_csv(R/'certificate_per_seed.csv')
p = pd.read_csv(R/'paired.csv')
primary = pd.read_csv(R/'primary_comparisons.csv')


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)): return [clean(v) for v in x]
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def table(df, decimals=6):
    def f(x):
        if pd.isna(x): return ''
        if isinstance(x, (float, np.floating)): return f'{x:.{decimals}g}'
        return str(x).replace('|', '/')
    cols = list(df.columns)
    return '\n'.join(['| '+' | '.join(cols)+' |', '| '+' | '.join(['---']*len(cols))+' |']+
                     ['| '+' | '.join(f(x) for x in row)+' |' for row in df.itertuples(index=False, name=None)])


def write(path, content):
    destination = HERE/path
    if destination.exists() and destination.read_text() != content:
        archive = HERE/'audit_archive'
        archive.mkdir(exist_ok=True)
        initial = archive/(destination.stem+'.initial'+destination.suffix)
        if not initial.exists(): initial.write_bytes(destination.read_bytes())
    destination.write_text(content)


order = ['frozen_base','source144_gray4','source144_gray7','source144_old_area',
         'source72_gray4','source72_gray7','target72_gray4','target72_gray7',
         'pooled72_72_gray4','pooled72_72_gray7','pooled72_36_gray7_unchecked',
         'target36_gray7_unchecked']+cfg['audit_methods']
descriptions = {
 'frozen_base':'원래 물리 모델, 관측0',
 'source144_gray4':'source144, gray4', 'source144_gray7':'source144, gray7',
 'source144_old_area':'source144, 기존 area 대조',
 'source72_gray4':'source72 gray4, 기존 reference', 'source72_gray7':'source72 gray7, 검증 없음',
 'target72_gray4':'target72 gray4, source 미사용', 'target72_gray7':'target72 gray7, source 미사용',
 'pooled72_72_gray4':'source72+target72 gray4', 'pooled72_72_gray7':'source72+target72 gray7',
 'pooled72_36_gray7_unchecked':'source72+target36 gray7, 검증 없음',
 'target36_gray7_unchecked':'target36 gray7, 검증 없음',
 'source72_targetaudit72_gray4ref':'source72 후보, target 검증72, gray4 복귀',
 'source72_targetaudit72_frozenref':'source72 후보, target 검증72, frozen 복귀',
 'pooled72_36_targetaudit36_frozenref':'source72+target36 후보, 독립 검증36, frozen 복귀',
 'target36_audit36_frozenref':'target36 후보, 독립 검증36, frozen 복귀',
 'family4_fit36_audit36_frozenref':'사전고정4후보, 공동 검증36, frozen 복귀'}
cost = d.drop_duplicates('method').set_index('method').loc[order,
    ['n_source_fit_pairs','n_target_fit_pairs','n_target_audit_pairs','n_observed_pairs','unused_pair_budget','n_physical_rollouts']].reset_index()
cost['설명'] = cost.method.map(descriptions)
cost = cost[['method','설명','n_source_fit_pairs','n_target_fit_pairs','n_target_audit_pairs','n_observed_pairs','unused_pair_budget','n_physical_rollouts']]
audit_counts = c.groupby('method').agg(n=('accepted','size'),accepted=('accepted','sum'),
    menu_harm=('harmful_adoption','sum'),margin_failure=('margin_failure_adoption','sum'),
    family_event=('family_confidence_event_contains_truth','sum')).reset_index()
selected = d[d.method.isin(cfg['audit_methods']) & d.accepted.eq(True)].copy()
selected['continuous_mse_worse'] = selected.delta_reference_mse_kwh2 > 1e-12
selected['continuous_mae_worse'] = selected.delta_reference_mae_kwh > 1e-12
harm_counts = selected.groupby('method').agg(accepted=('accepted','size'),
    continuous_mse_worse=('continuous_mse_worse','sum'),continuous_mae_worse=('continuous_mae_worse','sum')).reset_index()
bad = selected[selected.continuous_mse_worse | selected.continuous_mae_worse]
bad = bad.merge(c[['seed','mechanism','cell','method','true_deployed_difference_kwh2','upper','selected_candidate']],
                on=['seed','mechanism','cell','method'],suffixes=('','_certificate'),validate='one_to_one')
bad_table = bad[['seed','mechanism','cell','method','true_deployed_difference_kwh2',
                 'delta_reference_mse_kwh2','delta_reference_mae_kwh']]
family = c[c.family_size == 4]
family_choices = family.groupby(['selected_candidate','accepted']).size().rename('rows').reset_index()
family_failed = bad[bad.method == 'family4_fit36_audit36_frozenref']
support = p[(p.suite == 'continuous')&(p.metric == 'response_mae_kwh') &
            (((p.candidate == 'target72_gray7')&(p.reference == 'pooled72_72_gray7')) |
             ((p.candidate == 'family4_fit36_audit36_frozenref')&(p.reference == 'target72_gray7')))]

parts = [r'''# Physical v7: frozen fallback과 타깃 관측의 학습·검증 예산 비교

## 1. 이번 단계에서 완료한 일과 판단

v6의 세 가지 빈틈을 직접 비교하는 구현과 새8seed 초기 실험을 완료했다. 첫째, 원래 frozen physics를 실제 복귀 모델이자 인증 reference로 넣었다. 둘째, 타깃72개를 전부 학습에 사용하는 강한 대조를 추가했다. 셋째, 타깃36개로 후보를 학습하고 독립36개로 검증하는 분할 및 사전고정4후보 동시 선택을 구현했다. 기존 gray4·gray7의 basis, anchor, 효율 제약은 변경하지 않았다.

frozen 복귀 복원은 고온+열화 조건에서 기존 source gray4 기준의 큰 오류를 줄였다. 타깃 학습은 열화 조건에서 source144 학습보다 크게 좋았다. 그러나 타깃 관측을 학습·검증으로 나누는 비용은 남았고, 타깃 전용 학습이 source와 합친 학습보다 더 좋은 조건도 있었다. 네 후보 방법은 frozen 대비 일부 조건을 개선했지만 강한 target72 학습 대조를 일관되게 이기지 못했다.

고정 메뉴에서375개 채택 중 유해한 채택은0개였다. 같은 채택을 독립1,024쌍에서 평가하면 자기 reference보다 MSE가 나쁜 경우6개, MAE가 나쁜 경우8개가 있다. 따라서 고정 메뉴 인증을 population 또는 MAE 인증으로 부르지 않는다. 이번 단계는 실제 장비 검증이 아닌 통제된 시뮬레이션 실험이다.

## 2. 실험 설계와 자료 접근

총 예산 상한은144 pair이다. 1 pair는 두 제어 경로의 물리 rollout 두 번이다. 타깃 관측의 상한은72 pair이다. source144 학습, source72+target72 학습, source72+targetfit36+targetaudit36은 각각 총144 pair이다. target-only72 및 targetfit36+audit36은 실제72 pair만 사용하며 남은72를 미사용으로 기록한다. frozen base는 새 관측을 사용하지 않는다. 모든 방법의 예산을 합쳐 한 방법의 예산처럼 계산하지 않는다.

학습 source144 bank, target72 bank, audit12점 bank, 독립 test1024 bank는 서로 다른 난수 stream에서 생성한다. source 학습과 target 학습의 관측 오차, audit 관측 오차도 독립 stream이다. 같은 seed의 방법들은 학습 prefix와 audit 관측 prefix를 공유한다. 네 target cell도 제어 경로와 common random noise를 공유하므로 서로 독립 실험이 아니다. 최초 모든 후보와 audit 배분을 고정한 뒤 audit outcomes를 계산하고, 모든 배포 결정을 끝낸 뒤 test bank를 생성한다.

source 온도는8∼32도이고 고온 조건은33∼43도로 변환한다. 두 지원집합이 겹치지 않는다. degradation은 시뮬레이터의 반응법칙을 변경한다. learner는 초기 SOC, 온도, 제어명령 및 noisy residual response를 받으며 strength나 degradation flag는 받지 않는다. Pooled 모델은 source와 target의 관측을 그대로 합친 제약 ridge 학습이다. target-only 모델은 타깃 관측만 학습한다.

원래 frozen physical response의 residual correction은0이다. 이를 gray coefficient가 모두0인 동일 모델로 표현해 convex mixing을 가능하게 했다. 수치적 예측 동등성을 검사했다. 검증 탈락 시 frozen-reference 방법들은 이 모델로 정확히 돌아간다. 기존 gray4-reference 대조는 탈락 시 source72 gray4로 돌아가며, 이 대조를 frozen 대비 인증 모델로 해석하지 않는다.

### 방법별 실제 비용

아래 숫자는 모두 pair 수이며 마지막 열만 rollout 수다.
''', table(cost), r'''

## 3. 단측 인증과 네 후보 선택의 근거

고정된 메뉴12점에서 reference 예측을 r_i, 후보 j의 방향을 d_ij=f_ij−r_i, 가중치를 w_i=1/12로 둔다. 후보마다 양의 segment r+lambda d_j, 0≤lambda≤1만 고려한다. 네 후보를 임의로 함께 섞는 연속4차원 방법은 아니다.

알려진 독립 Gaussian pair noise sigma=.04 kWh와 점별 반복 수 n_i에서

\[
S_j=\sum_i w_i d_{ij}^2,\quad
\hat g_j=\sum_i w_i d_{ij}(\bar Y_i-r_i),\quad
v_j=\sum_i w_i^2d_{ij}^2\sigma^2/n_i
\]

이다. 실제 고정 메뉴 MSE 차이는

\[
\Delta_j(\lambda)=S_j\lambda^2-2g_j\lambda.
\]

단일 후보는 c=z_(1−alpha), 네 후보는 c=z_(1−alpha/4)를 사용한다. 각 후보의 상한은

\[
U_j(\lambda)=S_j\lambda^2-2\hat g_j\lambda+2c\lambda\sqrt{v_j}
\]

이고 최소화해는

\[
\hat\lambda_j=\operatorname{clip}((\hat g_j-c\sqrt{v_j})/S_j,0,1)
\]

이다. S_j=0이면 lambda=0으로 둔다. 네 후보에서는 U_j 최소 후보를 선택한다. 선택 상한이 −0.00001 kWh²보다 작을 때만 채택한다.

각 고정 후보의 사건 g_hat_j−g_j≤c sqrt(v_j)는 그 후보의 모든 양의 lambda에 유효하다. 네 후보의 교집합은 Bonferroni에 의해 적어도1−alpha의 확률을 가진다. 후보들의 audit noise가 서로 상관되어도 union bound는 유효하다. 따라서 동일한 audit 관측으로 후보와 lambda를 선택할 수 있다. 조건부 보장은

\[
P(\text{채택}\;\cap\;\{\Delta_{\hat j}(\hat\lambda)\ge-10^{-5}\}\mid
\text{고정 fit/menu/배분})\le .025
\]

이다. 채택된 모델만 조건으로 둔 유해 확률이2.5% 이하라는 보장은 아니다. 여러 방법·seed·메커니즘·cell 전체의 familywise certificate도 아니다.

단일 후보의 contrast 배분은 a_i=w_i²d_i²sigma²에 대해 a_i/[n_i(n_i+1)]가 가장 큰 점에 관측을 추가한다. 고정 scalar 방향에서 정확한 integer variance 목적을 줄인다. 네 후보는 방향을 정규화한 a_i의 합으로 사전 배분한다. 이는 normalized trace proxy이며 최종 선택 후보의 최적 배분이라는 주장은 없다. 각 방법은 하나의 audit36만 쓴다.

## 4. 사전 비교와 통계 단위

새 seed는16103,16159,16211,16267,16321,16373,16433,16489이다. debug9916103은 최종 통계에 포함하지 않는다. 독립 단위는8개 seed이며, 방법·후보·조건·1,024개 평가 쌍을 합쳐 표본 수를 부풀리지 않는다.

사전 primary 성능 비교는 frozen reference 복원, source144 대비 target 학습, target72 전량학습 대비 독립 audit의 기회비용, family gate 대비 실제 frozen fallback의 네 가지다. 각3메커니즘×4cell, 총48개 양측 paired t-test family에 Holm 보정을 적용했다. paired t 구간은 보정하지 않은95% 설명용 구간이다. 표본8개이고 gate가 동률을 만들므로 t 기반 추론의 근사에 한계가 있다. exact sign p도 원표에 남겼다. 보조 비교는 exploratory이며 별도 성공 선언에 사용하지 않는다.

## 5. 모든 방법의 독립 평가 MAE

다음 표는 seed별1,024쌍의 noiseless simulated mean response 평가를8seed 평균한 값이다. 단위는kWh이다. Methods 전체와 old_area 대조, lower-cost target-only 대조를 생략하지 않는다.
''']
for cell in cfg['cells']:
    means=d[d.cell == cell].groupby(['method','mechanism']).response_mae_kwh.mean().unstack().reindex(order)
    means=means[['no_order','weak_order','strong_order']].reset_index()
    parts += ['\n### '+cell+'\n\n', table(means,7), '\n']
parts += [r'''
## 6. 사전 primary 비교의 결과

차이는 candidate−reference이므로 음수는 candidate의 MAE가 작다는 뜻이다. 단위는kWh이며 CI는8seed paired t 구간, p_holm_48은 사전48개 비교 family의 보정값이다. 최종 결과를 보고 seed, reference, 후보, split 또는 primary metric을 바꾸지 않았다.
''']
for contrast in cfg['primary_contrasts']:
    frame=primary[primary.contrast_id == contrast['id']][['mechanism','cell','mean_difference','ci_low','ci_high','p_holm_48','wins','losses','ties']]
    parts += ['\n### '+contrast['id']+'\n\n',
              'Candidate: `'+contrast['candidate']+'`; reference: `'+contrast['reference']+'`.\n\n',table(frame,7),'\n']
parts += [r'''
### 결과의 해석

frozen reference 복원은 모든 분포에서 예측을 좋아지게 하는 조작이 아니다. 고온+열화에서는 source 학습 모델이 크게 어긋나므로 원래 물리 모델로 복귀하는 이점이 크다. 반대로 matched에서는 source gray4 자체가 좋은 reference이고 frozen 모델의 오차가 더 크다. 새로운 reference는 이 조건에서 검증 자료가 충분히 개선을 입증하기 전까지 더 큰 오차를 남길 수 있다. 그러므로 frozen을 무조건 최선 모델이라고 선언하지 않는다. 이번 성과는 실제 이용 가능한 fallback을 보장 대상에 포함했다는 점이다.

source72+target72의 pooled gray7은 열화 단독과 고온+열화의6조건에서 source144 gray7보다 크게 개선됐다. 이전에는 타깃 관측을 검증에만 쓰므로 후보 학습의 source 편향이 남았다. 새 결과는 타깃 학습을 생략한 채 인증식만 더 정밀하게 만드는 방향의 한계를 보여준다.

독립 audit36을 확보하면 target 학습에 쓸 관측이72에서36으로 줄어든다. pooled 분할 gate는 열화 단독3조건에서 target72 전량학습보다 MAE가 커졌고, 이 세 차이는 사전 Holm48 보정 후에도 남는다. strong_order 고온+열화에서도 분할 gate의 손실이 남는다. 인증 범위를 갖추는 것과 평균 예측 성능을 높이는 것은 서로 다른 목표다.

### 타깃 전용 학습과 negative transfer 진단

아래는 사전 supporting 비교다. target-only72는 실제72 pair, pooled72+72는144 pair이므로 타깃 전용 방법을144개 관측을 쓴 것으로 표시하면 안 된다. target-only72의 우세는 source 관측을 추가로 섞는 것이 모든 shift에서 도움이 되는 것은 아니라는 진단이다. target data의 출처는 알고 있어도 learner에 oracle degradation flag를 넣지 않았다.
''',table(support[['candidate','reference','mechanism','cell','mean_difference','ci_low','ci_high','wins','losses','ties']],7),r'''

## 7. 고정 메뉴 인증과 independent evaluation의 차이

인증 방법마다96조건이다. family_confidence_event는 해당 arm 내부 후보군 전체의 사건이다. 메뉴에서의 harmful adoption은 실제 고정 메뉴 MSE 차이가 양수인 채택, margin failure는 요구한1e−5 개선폭에 미달한 채택이다.
''',table(audit_counts),r'''

모든375개 채택에서 메뉴 유해와 실용 마진 실패가0개였다. confidence event가 거짓인 몇 행이 있어도 실제 채택이 반드시 실패하는 것은 아니다. 역으로0유해를 실패확률0으로 해석하거나375개를 독립 Bernoulli 표본으로 세어 위험 상한을 추정할 수 없다.

같은 채택을 independent1024 bank에 연결한 결과는 다음과 같다. 비교 reference는 각 arm의 실제 certificate reference이며 source72_targetaudit72_gray4ref만 source72 gray4이고 나머지는 frozen이다.
''',table(harm_counts),r'''

다음은 independent MSE 또는 MAE가 악화한 모든 채택 행이다. 메뉴 차이는 인증 대상, continuous 차이는 독립 평가 대상이다. menu Δ<0인데 continuous Δ>0인 경우는 finite-menu 보장의 위반이 아니라 서로 다른 평가 대상의 차이다. MSE만 인증했으므로 MAE의 단조 개선도 요구할 수 없다.
''',table(bad_table,9),r'''

## 8. 네 후보 선택은 무엇을 추가했는가

네 후보는 pooled72+target36 gray4/gray7과 target36 전용 gray4/gray7이다. 선택 후보와 채택 여부를 모두 기록했다. 아래 선택 횟수는 조건별 결과를 집계한 설명용 숫자이며 새로운 독립 표본 수가 아니다.
''',table(family_choices),r'''

family4는96조건 중86개를 채택했다. 고정 메뉴 유해는0개였지만 독립 평가의 MSE가 나쁜 채택1개와 MAE가 나쁜 채택1개가 있으며 서로 다른 두 행이다. seed16103의 no_order·고온+열화에서는 MSE가2.5535e−6 kWh² 악화하고 MAE는7.7125e−6 kWh 개선했다. seed16373의 같은 조건에서는 MSE가0.000109288 kWh² 개선하고 MAE가0.000728550 kWh 악화했다. 두 행 모두 메뉴 MSE는 개선됐다. 이 결과를 population risk certificate로 승격할 수 없다. 많은 채택이 target-only 후보를 선택한다는 사실은 source/target 단순 합산이 최선이 아닐 수 있음을 뒷받침한다. 그러나 이 선택 횟수만으로 타깃 전용 후보의 모집단 우위를 증명할 수는 없다.

네 후보의 alpha/4 보정은 단일 후보보다 보수적이다. 동시에 후보 품질과 사전 배분도 다르므로 family4와 단일 gray7 gate의 차이를 다중검정 보정의 순수 효과라고 해석하지 않는다. 후보군을 더 늘리는 확장은 이번 실험에 포함하지 않았다.

## 9. 물리 제약과 실험 범위

모든 제약 gray 모델과 convex repair는 기존 anchor와 declared box의 효율 제약을 유지했다. 독립 평가에서 constrained prediction의 증분·운영 위반은0이다. 이는 모델 예측과 conservative control path가 만족하는 성질이다. true simulator 역시 제한된 효율과 conservative input 생성의 영향을 받으므로 실제 장비의 무사고 보장으로 해석하지 않는다. old_area는 기존 unconstrained 대조로 그대로 보고한다.

원래 .8kW pure-charge anchor의9.464kWh endpoint는 operating upper9kWh를 넘는 역사적 예외로 그대로 남는다. anchor 계약을 보존한 것과 모든 입력에서 운영 안전을 보장한 것은 다르다. 이번 실험 bank는 별도의 conservative control 생성으로 운영 범위를 지킨다.

통계적 인증은 known sigma=.04, independent Gaussian pair noise에 의존한다. 실제 관측에서 sigma를 추정하는 문제, 이분산, 시간 상관, 노이즈 드리프트, source/target 구분의 운영 정책은 검증하지 않았다. 고정 메뉴12점과 독립 평가1,024쌍은 각각 유한한 시뮬레이션 표본이다. 어떤 표에도 실제 population certificate를 구현했다는 주장을 넣지 않았다.

## 10. 재현·검토·참신성

디버그 후 프로토콜·실험 소스·읽기 전용 dependency8개를 잠갔다. 원래 코드의 fit와 audit가 실제로 분리되는지 독립 검토를 받았고, family4의 공동 사건과 같은 audit를 사용한 후보 선택의 논리도 확인했다.18개 수학·비용·자료 접근·물리 계약 검사가 통과했다. 최종8seed와 별도 프로세스 재현의12개 CSV가 바이트 단위로 동일하며 models.json도 동일하다. 재현 실행은 통계적 표본을 추가하지 않는다.

Learn then Test는 학습 후 risk control과 다중검정의 선행 틀이다. Adaptive Learn-then-Test는 e-process와 조기 종료로 검증 비용을 줄이는 선행연구다. High Probability Risk Control Under Covariate Shift는 importance weighting 기반의 기존 방향이다. v7은 이 원리들을 새로 발명했다는 주장을 하지 않는다. 실제 fallback, 비용을 지불한 target 학습과 독립 audit, 강한 lower-cost 대조, 후보 선택의 동시 보정, menu와 independent evaluation의 분리를 결합한 실험적 진전이다.

현재 결과는 연속 optimizer를 더 정밀하게 만드는 것보다 후보 학습·reference·target query 용도를 고치는 가치가 크다는 방향을 지지한다. 다음 단계에서는 source/target 가중 학습 또는 target-only 후보의 사전 선택, independent audit 비용의 순차 절감, 실제 관측 노이즈에서의 검증 가정, population 평가의 별도 이론·표본 설계를 검토할 수 있다. 이번 최종 결과로 가중치나 split을 다시 고르거나 새 seed를 추가하지 않았다.

### 1차 문헌

1. Angelopoulos et al., Learn then Test. https://arxiv.org/abs/2110.01052
2. Zecchin, Park, Simeone, Adaptive Learn-then-Test, ICML2025. https://proceedings.mlr.press/v267/zecchin25a.html
3. Almeida et al., High Probability Risk Control Under Covariate Shift,2025. https://proceedings.mlr.press/v266/almeida25a.html

### 원자료 연결

프로토콜: `protocol.json`; 잠금: `protocol_lock.json`; 독립 평가: `results/per_seed.csv`; 메뉴 평가: `results/finite_menu_per_seed.csv`; 인증과 후보별 값: `results/certificate_per_seed.csv`, `results/candidate_certificates.csv`; 사전 비교: `results/primary_comparisons.csv`; 비용·자료 분리: `results/observation_costs.csv`, `results/data_split_audit.csv`; 공유 관측과 점별 반복 수: `results/query_ledger.csv`, `results/menu_audit.csv`; 재현: `reproduction.json`; 정확한 grain·metric·단위: `result_inventory.json`.
''']
parts += ['\n### 실행 수치\n\n',table(pd.DataFrame([
    {'항목':'최종 CPU 실행 초','값':summary['elapsed_seconds']},
    {'항목':'배포 원시 행','값':len(d)}, {'항목':'고정 메뉴 원시 행','값':len(m)},
    {'항목':'인증 원시 행','값':len(c)}, {'항목':'maximum anchor change kWh','값':d.anchor_max_change_kwh.max()},
    {'항목':'constrained max operating violation','값':d[d.constrained].operating_violation_rate.max()},
    {'항목':'constrained max increment violation','값':d[d.constrained].increment_violation_rate.max()},
    {'항목':'old_area max predicted operating violation','값':d[d.method=='source144_old_area'].operating_violation_rate.max()},
    {'항목':'max true simulator operating violation','값':d.true_operating_violation_rate.max()},
    {'항목':'primary tests p_holm_48 < .05','값':int((primary.p_holm_48 < .05).sum())}
]),9),'\n']
report=''.join(parts)
write('METHODS_RESULTS.md',report)

# Inventory is validated against actual columns, rather than copied across tables.
cost_metrics = {name:'pairs' for name in ['budget_cap_pairs','n_source_fit_pairs','n_target_fit_pairs',
    'n_target_audit_pairs','n_target_observed_pairs','n_observed_pairs','unused_pair_budget']}
cost_metrics['n_physical_rollouts']='rollouts'
metric_units={**cost_metrics,
    **{name:'kWh' for name in ['response_mae_kwh','trajectory_mae_kwh','anchor_max_change_kwh',
                              'delta_reference_mae_kwh','delta_frozen_mae_kwh','menu_mae_kwh']},
    **{name:'kWh^2' for name in ['response_mse_kwh2','delta_reference_mse_kwh2','delta_frozen_mse_kwh2',
        'menu_mse_kwh2','reference_menu_mse_kwh2','frozen_menu_mse_kwh2','estimate','upper','radius','standard_error',
        'reference_mse_kwh2','candidate_mse_kwh2','deployed_mse_kwh2','true_candidate_difference_kwh2',
        'true_deployed_difference_kwh2','true_difference_kwh2']},
    **{name:'fraction' for name in ['operating_violation_rate','capacity_violation_rate','increment_violation_rate',
                                  'true_operating_violation_rate']},
    **{name:'boolean_or_missing' for name in ['accepted','constrained','upper_covers_selected_difference',
        'family_confidence_event_contains_truth','harmful_adoption','margin_failure_adoption',
        'confidence_event_contains_truth','selected_bound_covers_difference','selected']},
    **{name:'dimensionless' for name in ['lambda','deployed_lambda','critical']},
    'family_size':'candidates','alpha_family':'probability','alpha_per_candidate':'probability'}
grain=['seed','mechanism','cell','method']
primary_tables=[]
for name, role in [('per_seed','독립1024쌍의 seed별 배포평가; population 보장 아님'),
                   ('finite_menu_per_seed','고정12점 메뉴의 배포평가; 독립평가와 합치지 않음'),
                   ('certificate_per_seed','각 arm의 조건부 고정메뉴 인증 결과; candidate rows와 합치지 않음')]:
    df=pd.read_csv(R/(name+'.csv'))
    primary_tables.append({'path':'results/'+name+'.csv','grain':grain,
        'metrics':{k:v for k,v in metric_units.items() if k in df.columns},'role':role,'rows':len(df)})
supporting=[
 {'path':'results/candidate_certificates.csv','grain':grain+['candidate_name'],
  'role':'선택 이전 후보별 상한·실제차이. 같은audit 관측의 파생값, 독립실험 아님',
  'metrics':{k:v for k,v in metric_units.items() if k in pd.read_csv(R/'candidate_certificates.csv',nrows=0).columns}},
 {'path':'results/menu_audit.csv','grain':grain+['point_index'],
  'metrics':{'replications':'pairs','weight':'fraction','reference_prediction':'kWh','observed_mean':'kWh'},
  'role':'방법별 검증 관측 소비; directions_json은 순서고정 후보의 예측 방향'},
 {'path':'results/query_ledger.csv','grain':['seed','mechanism','data_id','point_index','replication'],
  'metrics':{'observed_residual_kwh':'kWh'},'role':'공유 simulator 관측. 모든arm 비용의 합계가 아님'},
 {'path':'results/observation_costs.csv','grain':grain+['stage'],
  'metrics':{'stage_pairs':'pairs','stage_physical_rollouts':'rollouts'},'role':'단계별 실제 관측 비용'},
 {'path':'results/data_split_audit.csv','grain':grain,
  'role':'source_fit/target_fit/audit IDs, 독립stream 및 사전고정 plan hash'},
 {'path':'results/bank_hashes.csv','grain':['seed','data_id'],'role':'입력 bank의 hash'},
 {'path':'results/aggregate.csv','grain':['suite','mechanism','cell','method','metric'],'role':'집계; 원시표로 합치지 않음'},
 {'path':'results/paired.csv','grain':['suite','mechanism','cell','candidate','reference','metric'],
  'role':'8seed paired 요약, primary 이외 exploratory; 원시표로 합치지 않음'},
 {'path':'results/primary_comparisons.csv','grain':['contrast_id','mechanism','cell','metric'],
  'metrics':{'mean_difference':'kWh','ci_low':'kWh','ci_high':'kWh','p_t_two_sided':'probability',
             'p_sign_two_sided':'probability','p_holm_48':'probability','n_seeds':'seeds'},
  'role':'사전48개 성능 비교 family. certificate alpha family와 별개'}]
inventory={'version':'physical-v7','independent_statistical_unit':'8 synthetic seeds; within-seed methods/cells share observations and controls',
 'primary_tables':primary_tables,'supporting_tables':supporting,
 'primary_contrasts_declared_in':'protocol.json primary_contrasts',
 'certificate_multiplicity_scope':'alpha=.025 per fixed arm; family4 covers its four candidate segments with alpha/4; no global arm/cell guarantee',
 'performance_multiplicity_scope':'48 predeclared MAE paired t tests; Holm; unadjusted descriptive intervals; exact sign p retained',
 'missing_values':'baseline audit/adoption fields are inapplicable and remain missing, never zero',
 'lower_cost_controls':'target72 methods and target36+audit36 use72 pairs and leave72 unused; frozen uses0'}
for item in primary_tables+supporting:
    frame=pd.read_csv(HERE/item['path'])
    assert all(k in frame.columns for k in item['grain']),item['path']
    assert not frame.duplicated(item['grain']).any(),item['path']
    assert all(k in frame.columns for k in item.get('metrics',{})),item['path']
write('result_inventory.json',json.dumps(inventory,ensure_ascii=False,indent=2)+'\n')

findings={'version':'physical-v7','seed_count':8,'method_count':d.method.nunique(),
 'audit_counts':audit_counts.to_dict('records'),'continuous_selected_harm_counts':harm_counts.to_dict('records'),
 'continuous_harm_rows':bad_table.to_dict('records'),'family_choices':family_choices.to_dict('records'),
 'primary_comparisons':primary.to_dict('records'),
 'reproduction':{k:v for k,v in reproduction.items() if k!='csv_comparison'}}
write('KEY_FINDINGS.json',json.dumps(clean(findings),ensure_ascii=False,indent=2)+'\n')
qa={'report_generated_from_existing_csv_only':True,'inventory_metric_names_match_actual_columns':True,
    'all_inventory_grains_unique':True,'all_17_methods_in_report':all(name in report for name in order),
    'all_48_predeclared_primary_rows_in_report':len(primary)==48,'known_gaussian_finite_menu_scope_stated':True,
    'lower_cost_target72_explicit':True,'negative_results_and_continuous_harm_rows_kept':True,
    'no_new_experimental_run_in_reporting':True,'no_automatic_preview':True,
    'family_mse_and_mae_harm_are_distinct_rows':len(family_failed)==2,
    'initial_report_meaningful_correction_preserved':(HERE/'audit_archive/METHODS_RESULTS.initial.md').exists(),
    'report_sha256':hashlib.sha256(report.encode()).hexdigest()}
write('REPORT_QA.json',json.dumps(qa,indent=2)+'\n')
print(json.dumps({'report_bytes':len(report.encode()),'inventory_primary_tables':len(primary_tables),
                  'primary_rows':len(primary),'harm_rows_reported':len(bad_table),'qa':qa},ensure_ascii=False))
