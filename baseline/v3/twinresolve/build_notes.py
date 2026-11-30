from pathlib import Path
import json
import pandas as pd
HERE=Path(__file__).resolve().parent
p=HERE/'results'
f=pd.read_csv(p/'per_seed.csv')
a=f.groupby(['track','scenario','method']).mean(numeric_only=True)
paired=pd.read_csv(p/'paired_comparisons.csv')
s=json.loads((p/'summary.json').read_text())

def table(frame):
 def fmt(v):
  return f'{v:.6g}' if isinstance(v,(float,int)) else str(v).replace('|',' / ')
 return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |',
                   '| '+' | '.join(['---']*len(frame.columns))+' |']+
                  ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])

def delta(track,scenario,candidate,control):
 q=paired[(paired.track==track)&(paired.scenario==scenario)&(paired.candidate==candidate)&(paired.control==control)&(paired.metric=='mean_interval_score')].iloc[0]
 return f"{q.mean_difference:.6f}, paired t 95% interval [{q.t95_lower:.6f}, {q.t95_upper:.6f}], {int(q.wins)}/{int(q.n)} seeds에서 점수 감소"

parts=[r'''# TwinResolve v3: 확정 가능한 오차와 최종 점수에 맞춘 지연 정보 처리

## 판단

확정 가능한 하한 이탈을 즉시 0으로 처리하는 수정은 채택할 근거가 생겼다. 그러나 Gaussian 분포를 비음수 영역으로 조건화하는 선택은 분포 모형이 적절한지에 따라 달랐다. 최종 구간 점수로 전문가를 결합하면 일부 기준선보다 개선되지만, UCI에서는 고정 support 기준선보다 계속 나빴다. 따라서 v3 전체를 새 기본 정책으로 일괄 승격하지 않는다.

이 판단은 `results/per_seed.csv`, `aggregate.csv`, `paired_comparisons.csv`와 첫 seed의 immutable issuance·weight·partial-resolution 기록에 근거한다. 아래 수치는 저장된 CSV에서 직접 생성했다. 모든 조건·arm을 유지했으며, 결과를 본 뒤 계수나 후보를 바꾸지 않았다.

## 구현한 범위

| 구분 | 구현 내용 | 분리한 비교 |
|---|---|---|
| 정확한 부분 확정 | 발행 하한이 알려진 지지집합 하한과 같으면 하한 이탈 기여를 발행 즉시 0으로 교체 | 기존 support projection, known-zero만, truncated Gaussian만, 둘 다 |
| 분포 일치 | stage별 Gaussian risk를 알려진 지지집합으로 조건화 | 확정 가능한 event와 분포 가정을 구별 |
| 목적에 맞는 결합 | 각 전문가가 자기 발행 구간에 대해 받은 최종 interval score로 가중치 갱신 | 균등, maturity 대기, 원분포 예상 score 교체, support 조건부 예상 score 교체 |
| 누적 기여 관리 | 이전 전체 기여를 빼고 새 기여를 더함 | duplicate·old delivery·final drain 검증 |
| 검증 범위 | 새 signed 합성 stream, 새 nonnegative lognormal stream, 기존 UCI holdout | 정보가 있는 release, 지속 bias, 중간 bias, 무정보 release |

각 결합 정책은 고정 구간, shared wait, shared replacement, tail replacement, tail both, tail both half-gain의 6개 전문가를 사용한다. 이 6개는 각자 독립적인 피드백 상태와 발행 구간을 유지한다. 다른 전문가의 이탈 label을 빌리지 않는다. known-only와 truncated-only는 별도 ablation이며 결합 후보 수를 늘리는 데 사용하지 않는다.

## 알고리즘

### 1. 확정된 사건의 즉시 반영

하한 이탈은 엄격한 부등식 \(e_i^L=1\{Y_i<L_i\}\)이다. \(Y_i\ge a_i\), \(L_i=a_i\)라면 최종 값을 기다리지 않고 \(e_i^L=0\)임을 안다. 발행 당시 저장한 기본 기여 \(h_i^L=\alpha/2\)를 0으로 교체한다. 이후 risk revision에서도 이 좌표는 0으로 고정된다. 상한 좌표는 계속 갱신한다.

\[
Z_t=\sum_{i\le t}(h_{i,t}-\alpha_{\mathrm{tail}}),\qquad
Z\leftarrow Z+h_i^{\mathrm{new}}-h_i^{\mathrm{old}}.
\]

발행 직후에도 이 등식이 유지되므로 known-zero를 단순히 초기값 0으로 덮어쓰지 않는다. ledger에 \(-\alpha/2\)를 반영한다. 마지막 관측이 도착하면 \(h_i=e_i\)가 되며, 아직 미확정된 항을 더하면 기존 finite-horizon accounting identity가 유지된다. 이 대수적 등식만으로 coverage를 보장하지 않는다.

Signed synthetic residual에는 알려진 지지집합을 적용하지 않는다. 이 음성 대조에서 known-only, truncated-only, both는 원래 tail policy와 정확히 같아야 하며 실제로 일치했다.

### 2. 지지집합에 조건화한 분포

UCI의 실제 에너지 하한 0은 정규화 잔차 좌표에서 \(a_i=-c_i/s\)이다. Gaussian surrogate \(F\)를 쓸 때

\[
F_+(x)=\frac{F(x)-F(a_i)}{1-F(a_i)},\quad x\ge a_i
\]

를 사용한다. 꼬리 영역은 log survival probability와 Mills ratio로 계산해 분모가 작을 때의 수치 불안정을 줄였다. 단순히 실제 에너지 좌표 0을 잔차 좌표 0으로 혼동하지 않는다.

지지집합 정보는 정확하더라도 Gaussian surrogate 자체가 참분포라는 뜻은 아니다. 특히 새 nonnegative stream은 lognormal이므로 의도적으로 misspecification이 남아 있다. 조건화 후의 risk가 모든 상황에서 더 정확하다고 가정하지 않는다.

### 3. 최종 interval score를 예상하고 교체

최종 loss는

\[
S_\alpha(L,U;Y)=U-L+\frac{2}{\alpha}\{(L-Y)_++(Y-U)_+\}
\]

이다. 중간 release에서는 해당 stage의 회귀 Gaussian 또는 truncated Gaussian 아래에서 이 값의 기대값을 계산한다. 이는 fitted one-release surrogate 아래의 정확한 적분이며, 모든 과거 정보를 조건으로 한 실제 기대값이라고 주장하지 않는다. 위험 확률만 쓸 때 빠지는 이탈 크기를 hinge 기대값으로 반영한다.

각 전문가 \(k\)에 대해

\[
C_{k,t}=\sum_{i\in\mathrm{matured}}S_\alpha(L_{ik},U_{ik};Y_i)
 +\sum_{i\in\mathrm{pending}}\widehat S_{ik,t}
\]

를 유지한다. 첫 release 전 pending 기여는 0이다. 새 release와 최종 관측마다 이전 예상 score 전체를 빼고 새 값을 넣는다. learning rate나 weight를 저장된 loss에 곱하지 않는다.

\[
w_{k,t}\propto\exp\left[-\frac{1}{\sqrt{1+n_{\mathrm{matured}}}}
\frac{C_{k,t}-\min_j C_{j,t}}{s_{\mathrm{hist}}}\right].
\]

\(s_{\mathrm{hist}}\)는 과거 calibration 구간의 고정 interval score 평균이다. learning rate와 스케줄은 실험 전에 고정했다. 최종 구간은 \(L_t=\sum_kw_{k,t}L_{k,t}\), \(U_t=\sum_kw_{k,t}U_{k,t}\)다. 같은 가중치를 양 끝에 사용하므로 순서와 support는 유지된다.

Convex interval score의 Jensen 부등식은 성립하지만, coverage는 자동으로 유지되지 않는다. \(Y=0,1,2\)의 확률이 0.2,0.6,0.2일 때 \([0,1]\)과 \([1,2]\)는 각각 80%를 포함한다. 평균 구간 \([0.5,1.5]\)는 60%만 포함한다. 이 반례를 테스트에 포함했다.

## 고정된 실험

8 seeds, 3 tracks, 4 conditions, 12 methods로 1,152개의 method-condition-seed 행을 얻었다. signed 합성은 seed마다 test 1,600개, 새 nonnegative 합성은 1,000개, UCI는 980개이다. release lag는 2/8/24, 목표 coverage는 80%이다. 모든 release는 시뮬레이션했다. UCI는 이미 검토한 한 가구의 동일 holdout이며, 8 seeds는 독립 가구가 아니라 release noise의 변화다.

무정보 release는 과거 calibration 잔차에서 독립적으로 뽑은 값을 사용한다. 따라서 새로운 목표에 관한 정보가 없지만 그 분포 자체는 학습할 수 있다. 이 조건에서 얻은 조그만 weight 개선을 미래 신호의 정보량 효과로 해석하지 않는다.

stage 3만 실제 target에 접근하며 그 뒤 risk model을 갱신한다. stage 1과 2는 제공된 release만 사용한다. altered target 실험에서 해당 target의 maturity 이전 발행 구간과 가중치는 변하지 않았다.

## 결과
''']
for track in f.track.unique():
 tab=f[f.track==track].groupby(['method','scenario']).mean(numeric_only=True)['mean_interval_score'].unstack().reset_index()
 parts.extend([f'\n### {track}\n\n단위: {s["units"][track]}. 낮은 점수가 좋다.\n\n',table(tab),'\n'])
uci='uci_energy_with_simulated_releases'
parts.append('\n### 주요 paired 비교\n\n')
for track,scenario,cand,ctrl in [
 (uci,'learned_risk','tail_known_support','tail_replace_support'),
 (uci,'learned_risk','tail_both_support','tail_replace_support'),
 (uci,'uninformative_releases','tail_truncated_support','tail_replace_support'),
 (uci,'learned_risk','mix_revision_support','mix_matured'),
 (uci,'learned_risk','mix_revision_support','fixed_support'),
 ('synthetic_nonnegative','learned_risk','tail_both_support','tail_replace_support'),
 ('synthetic_nonnegative','biased_risk','mix_revision_support','mix_matured')]:
 parts.append(f'\n- {track}, {scenario}, {cand} − {ctrl}: {delta(track,scenario,cand,ctrl)}.\n')
parts.append(r'''

위 interval은 seed 간 paired t 요약이며 동시 검정이나 실제 배치의 위험 보장이 아니다. UCI의 learned condition에서 tail-both의 평균 coverage는 약 79.69%, fixed-support는 약 81.73%이다. 점수뿐 아니라 폭과 양쪽 이탈률을 함께 봐야 한다.

해석은 다음과 같다. known-zero는 논리적으로 확정된 사실을 사용하는 작은 수정이며 UCI 네 조건 모두 평균 score를 낮췄다. 그러나 support-truncated Gaussian은 무정보 UCI 조건에서 8 seeds 모두 손해를 보였다. 두 기법을 묶는 것이 언제나 이득이라는 주장은 기각한다. 예상 최종 score의 revision 교체는 matured-only 결합보다 UCI에서 소폭 낫지만, 고정 기준선을 넘지 못하므로 결합 정책 자체를 실사용 기본값으로 추천할 근거는 없다.

## 계산 비용과 제한

단일 tail policy에 비해 결합은 6개 전문가 상태·발행 기록과 pending loss vector를 유지해야 한다. 동일한 외생 target과 release를 공유해 추가 label 비용은 없지만 계산·메모리 비용은 증가한다. 비용 감소를 증명한 실험은 아니다. 각 실험은 비교를 위해 8개 policy와 4개 mixture를 함께 실행한다. 전체 런타임은 results/summary.json에 기록한다.

고정 lag 외의 가변 지연, outcome-dependent delay, 지지집합 오류, 상한이 알려진 경우, 학습된 score-hint trust, projected action-state controller, 새 가구 실측 검증은 구현하지 않았다. Ledger clipping은 기존 등식을 깨뜨리므로 사용하지 않았다. 주어진 실험을 보고 새 hyperparameter나 후보 선택 규칙을 추가하지 않았다.

## 선행연구와 기여 범위

[AgACI, Zaffran et al., ICML 2022](https://proceedings.mlr.press/v162/zaffran22a.html)는 적응형 구간 전문가 결합을 이미 제안한다. [Online Learning with Optimism and Delay, Flaspohler et al., ICML 2021](https://proceedings.mlr.press/v139/flaspohler21a.html)는 지연 feedback과 optimistic hints를 연결한다. 따라서 전문가 결합이나 조기 정보 이용 자체를 새 발명으로 표현하지 않는다.

[Impatient Bandits, Zhang et al., JMLR 2026](https://www.jmlr.org/beta/papers/v27/25-0030.html)는 progressive feedback으로 최종 reward를 추정한다. 여기서는 bandit regret 결과를 가져오지 않는다. [Task-based End-to-end Model Learning, Donti et al., NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3fc2c60b5782f641f76bcefc39fb2392-Abstract.html)의 downstream objective 정렬 원칙도 선행한다.

[COMA, Gasparin and Ramdas, UAI 2026](https://proceedings.mlr.press/v337/gasparin26a.html)는 가중 투표로 set을 결합하고 추가 오차·가중치 가정 아래 coverage를 논한다. 본 endpoint average와 다른 알고리즘이므로 그 보장을 주장하지 않는다. [Online Conformal Prediction via Online Optimization, Areces et al., ICML 2025](https://proceedings.mlr.press/v267/areces25a.html)의 이론 역시 여기로 이전하지 않는다.

후속 연구 후보는 immutable decision, 확정된 좌표, 수정 가능한 예상 최종 score를 같은 기여 교체 규칙으로 처리하는 구조이다. 현재 증거는 이 구조의 구현 정확성과 제한된 성능 변화까지이다. 기존 논문보다 최초라는 주장, 일반 coverage 또는 regret theorem, 실제 배치 우월성은 확인하지 못했다.

## 검증 및 재실행

`python -m unittest discover -s v3/twinresolve -p 'test_*.py' -v`로 8개 과학적 불변식 검사를 실행한다. `python v3/twinresolve/run.py --output <새 디렉터리>`는 고정된 전체 실험을 실행한다. 전체 통합 재실행 명령은 v3/README.md에 있다. 초기 설계와 수정 기록은 REVIEW_LOG.md에 남겼다.
''')
parts.append('\n검증 최대 오차:\n\n'+table(pd.DataFrame([{'check':k,'value':v} for k,v in s['checks'].items()]))+'\n')
(HERE/'METHODS_RESULTS.md').write_text(''.join(parts))
print({'report_bytes':(HERE/'METHODS_RESULTS.md').stat().st_size,'rows':len(f)})
