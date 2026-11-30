"""Render a plain Markdown handoff from verified tables; no experiments."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[4];ART=ROOT/'artifacts/v15/twin'
s=json.loads((ART/'FINAL_SUMMARY.json').read_text());r=json.loads((ART/'final/independent_verification.json').read_text())
metric=pd.read_csv(ART/'FINAL_METHOD_METRICS.csv').set_index(['track','method'])
site=pd.read_csv(ART/'FINAL_SITE_METRICS.csv').set_index(['condition','method'])
phase=pd.read_csv(ART/'FINAL_PHASE_METRICS.csv').set_index(['track','phase','method'])
selected=s['selected_method']
lines=['# TwinResolve-Interval v15 최종 인계', '',
'## 결과와 결정', '',
'상·하단을 따로 선택하는 지연 피드백 정책의 구현과 평가를 완료했다. 선택된 정책은 `tail_separate`이며, 개발 12개, 선택 12개, 최종 24개 seed를 분리했다. 최종 평가는 소스와 설정을 고정한 뒤 한 번만 실행했다. 기존 기본값 `latent_direct`를 유지한다. 통제 실험의 개선 폭이 고정된 0.5% 기준에 미달했기 때문이다.', '',
'| 최종 트랙 | 선택 정책 점수 | Direct 점수 | 상대 변화 | 차이의 점별 95% CI | Holm p | 승/무/패 |',
'|---|---:|---:|---:|---|---:|---|']
for x in s['primary_comparisons']:
 lines.append(f"| {x['track']} | {x['candidate_mean']:.10f} | {x['reference_mean']:.10f} | {100*x['relative_change']:.7f}% | [{x['pointwise_ci_low']:.10f}, {x['pointwise_ci_high']:.10f}] | {x['holm_p']:.8g} | {x['wins']}/{x['ties']}/{x['losses']} |")
lines += ['', '점수가 낮을수록 좋다. 통제 트랙과 외부 트랙의 절대 단위는 다르므로 하나의 절대 성능 수치로 합치지 않는다. 각 트랙에서 조건과 시나리오를 먼저 평균한 seed가 독립 단위이다. 외부 p 값과 CI는 고정된 두 가구에서 모의 release randomness에 조건부인 추론이며, 가구 모집단의 불확실성을 나타내지 않는다.', '',
'두 primary 비교의 Holm 검정은 통과했다. 통제 트랙의 0.5% 동시 실용적 상한은 '
+f"{s['primary_comparisons'][0]['practical_simultaneous_upper']:.10f}로 양수여서 통과하지 못했다. 외부 트랙의 해당 상한은 {s['primary_comparisons'][1]['practical_simultaneous_upper']:.10f}이다. 점별 CI와 다중비교 보정 실용적 상한은 서로 다른 통계량이다.", '',
'## 구현한 개선', '',
'기존 direct 예측기와 settled-global endpoint 예측을 그대로 사용하고, 원래 발행된 두 endpoint 사이의 연속 경로에서 하단과 상단의 보정 비중을 각각 선택한다. 각 endpoint의 direct 비중은 적어도 0.5이다. 24시간 전에 발행된 유효 target만 mature feedback으로 추가하며, 최근 48개와 144개 관측에서 해당 tail penalty가 direct보다 커지지 않는 비중을 허용한다. 두 창의 endpoint score 이득이 고정된 margin을 넘지 않으면 해당 endpoint를 direct로 돌린다. 교차하는 endpoint는 direct 방향으로 함께 축소해 순서를 복구한다.', '',
'`tail_outward`는 하단을 내리고 상단을 올리는 방향만 허용하는 진단 변형이다. 이 변형은 어느 target에서도 두 tail penalty를 direct보다 늘리지 않는 포함 관계를 갖지만, 폭 증가 때문에 총점이 나빠질 수 있다. 선택된 `tail_separate`의 과거 표본 제약은 미래 tail 위험을 보장하지 않는다. `tail_lower_only`도 함께 저장했다. 세 후보 모두 개발 전에 고정했으며, 최종 점수가 더 좋게 보이는 다른 후보로 교체하지 않았다.', '',
'기존 v14의 15개 방법을 모두 남겨 총 18개 방법을 평가했다. `ew_eta0p1`이 고정된 v14 선택 정책이다. 원래 v13 소스가 없으므로 정확한 v13 재현은 NOT VERIFIED이다.', '',
'## Tail과 폭의 교환 관계', '',
'| 트랙 | 항목 | Direct | 선택 정책 | 상대 변화 |', '|---|---|---:|---:|---:|']
for track in ['controlled','external']:
 for col in ['mean_width','lower_tail_penalty','upper_tail_penalty']:
  a=float(metric.loc[(track,selected),col]);b=float(metric.loc[(track,'latent_direct'),col])
  lines.append(f'| {track} | {col} | {b:.10f} | {a:.10f} | {100*(a/b-1):.7f}% |')
old=next(x for x in s['mechanism_comparisons'] if x['name']=='selected_vs_v14_external')
ew_upper=float(metric.loc[('external','ew_eta0p1'),'upper_tail_penalty']);direct_upper=float(metric.loc[('external','latent_direct'),'upper_tail_penalty'])
lines += ['',f"동일한 새 외부 데이터에서 v14 EW의 점수는 {old['reference_mean']:.10f}이고, v15 선택 정책은 그보다 {100*old['relative_change']:.7f}% 높다. 이 불리한 차이는 24개 seed 모두에서 나타났고, 별도 8개 mechanism 비교군의 Holm p는 {old['holm_p']:.8g}이다. 반면 v14 EW의 upper-tail penalty는 direct 대비 {100*(ew_upper/direct_upper-1):.7f}% 증가했고 v15는 감소했다. 따라서 v15의 결과는 v14 대비 보편적인 총점 우위가 아니라, 측정된 tail 손실과 폭·점수 사이의 교환 관계다.", '',
'## 새 외부 가구별 결과', '',
'| 가구 | Direct 점수 | 선택 정책 점수 | 점수 변화 | Upper-tail 변화 | Direct coverage | 선택 coverage |', '|---|---:|---:|---:|---:|---:|---:|']
for household in ['DE_KN_residential3','DE_KN_residential4']:
 a=site.loc[(household,selected)];b=site.loc[(household,'latent_direct')]
 lines.append(f"| {household} | {b.mean_interval_score:.9f} | {a.mean_interval_score:.9f} | {100*(a.mean_interval_score/b.mean_interval_score-1):.6f}% | {100*(a.upper_tail_penalty/b.upper_tail_penalty-1):.6f}% | {100*b.coverage:.5f}% | {100*a.coverage:.5f}% |")
coverage=float(metric.loc[('external',selected),'coverage'])
lines += ['',f"외부 평균 coverage는 {100*coverage:.5f}%로, 명목 80%에 미달한다. 평균 coverage 개선을 calibration 보장으로 해석하지 않는다. residential3의 상단 tail은 소폭 증가하므로 모든 가구에서 두 tail이 개선됐다고 주장하지 않는다. 정해진 primary tail gate는 트랙별 macro 기준이고 두 트랙 모두 통과했다.", '',
'## 시간 구간과 데이터 보존', '',
'공통 성능 비검토 eligibility 계약으로 residential3과 residential4를 선택했다. base HGB는 2016-06-05 이전 데이터로 적합했고, 개발·선택은 2016H2, 최종은 2017H1이다. 같은 두 가구를 Market도 사용하므로 별도 네 가구로 세지 않는다. 과거 가구 데이터를 사용한 시간 holdout이며 zero-shot 가구 예측이 아니다.', '',
'최종 달력은 가구당 4344시간이다. 유효 target은 residential3에서 4344개, residential4에서 4288개이며, 후반부는 두 가구 모두 2172개이다. v14의 후반 관측 부재 문제를 제거했다. 첫 120시간의 유효 target 수는 각각 120개와 103개다. 결측 target을 채우거나 시간을 압축하지 않았다. 누적 meter 차분의 양 끝점이 원측정이어야 하며 보간·음수 reset 구간은 제외했다.', '',
'| 트랙 | 구간 | Direct 점수 | 선택 정책 점수 | 변화 |', '|---|---|---:|---:|---:|']
for track in ['controlled','external']:
 for label in ['first120','later','first_half','second_half']:
  a=phase.loc[(track,label,selected),'mean_interval_score'];b=phase.loc[(track,label,'latent_direct'),'mean_interval_score']
  lines.append(f'| {track} | {label} | {b:.9f} | {a:.9f} | {100*(a/b-1):.6f}% |')
lines += ['', '처음 120시간은 구현상 direct와 정확히 같다. 등록된 first120/later 위해 기준은 통과했다. first_half/second_half는 추가 진단이며 primary 비교를 대체하지 않는다. release-bias shift 시점은 전체 달력 중간인 2017-04-01 12:00 UTC이다. target은 실제 meter 관측이지만 2·8·24시간 provisional/final release 이력은 모의 생성이다.', '',
'## 독립 검증과 수치 상태', '',
f"19개 runtime 계약 테스트와 3개 독립 verifier 결측 증거 테스트를 통과했다. 최종 {r['streams_checked']}개 stream, {r['original_metric_rows_recomputed']}개 method 행, {r['unique_matured_updates_checked']:,}개 방법별 maturity ledger update를 독립 코드로 다시 계산했다. update 수는 여러 알고리즘이 같은 outcome을 재사용한 장부 검사 수이며 독립 표본 수가 아니다. 독립 n은 24이다.", '',
'13개 locked source와 7개 prepared-development 파일의 SHA256이 일치한다. 기존 baseline 762개와 이 worktree에 존재하는 이전 버전 파일 1121개는 변경되지 않았다. 별도의 독립 source CSV 재구성이 모든 target·결측 mask·원시간·native +1시간 availability를 검증했으며 model 재학습이나 실험 재실행은 하지 않았다.', '',
'최종 offset 적합 38,112개와 latent 적합 120개는 모두 성공 상태로 종료했다. 개발·선택의 19개 offset 비성공 종료는 지우지 않았다. 이들은 모두 residential4 common-offset의 status 2, iteration 0이고 직전 coefficient가 그대로 유지됐으며, 기록된 objective는 유한하고 zero-offset보다 낮았다. 이 상태가 성능에 미친 정확한 영향은 별도 연구 없이는 식별되지 않는다. 성공 종료도 전역 최적성의 증명은 아니다.', '',
f"최종 전체 실행시간은 {s['final_seconds']:.3f}초다. 이는 모든 seed·방법·자료 저장을 포함한 연구 실행시간으로 배포 서비스 latency가 아니다.", '',
'## 파일, 재현과 남은 한계', '',
'- Branch: `v15/twin`',
'- Scientific commit: `'+s['scientific_commit']+'`',
'- Source lock SHA256: `'+s['source_lock_sha256']+'`',
'- Primary evidence: `artifacts/v15/twin/final/independent_verification.json`, `comparisons.csv`, `harm_checks.csv`',
'- Complete machine-readable interpretation: `artifacts/v15/twin/FINAL_SUMMARY.json`',
'- All methods, households and phases: `FINAL_METHOD_METRICS.csv`, `FINAL_SITE_METRICS.csv`, `FINAL_PHASE_METRICS.csv`, `FINAL_COMPONENT_DECOMPOSITION.csv`',
'- Numerical exits: `FINAL_OPTIMIZER_DIAGNOSTIC.json`, `FINAL_OPTIMIZER_FAILURE_ROWS.csv`',
'- Raw arrays and receipts: `artifacts/v15/twin/{development,selection,final}/checkpoints/`',
'- Pre-final inventory: `READINESS_MANIFEST.json`; final inventory: `ARTIFACT_MANIFEST.json`', '',
'아래 검증 도구는 원시 실험을 다시 실행하지 않지만 파생 비교표, 검증 JSON, 로그를 기록한다. 전달한 아카이브와 manifest를 보존하려면 별도 복사본에서 실행한다.', '',
'```bash', 'python -B v15/twin/verify.py final',
'python -B artifacts/v15/twin/independent_checks/reconstruct_external.py',
'python -B artifacts/v15/twin/independent_checks/audit_optimizer.py', '```', '',
'완전 재실행은 README의 명령을 별도 새 복사본에서 수행하며 기존 final을 덮어쓰지 않는다. 재현 실행은 새로운 통계 표본으로 세지 않는다. 새 실용적 threshold나 다른 후보를 현재 final을 보고 선택하지 않았다. 생산 배포, 비용 절감, 실제 publication-history 검증, 보편적 coverage 또는 regret 보장은 주장하지 않는다.', '']
(ROOT/'v15/twin/FINAL_HANDOFF.md').write_text('\n'.join(lines))
claims=['# TwinResolve-Interval v15 claims', '', '## Accepted', '']+['- '+x for x in s['accepted_claims']]
claims += ['', '## Rejected', '']+['- '+x for x in s['rejected_claims']]
claims += ['', '## NOT VERIFIED', '']+['- '+x for x in s['not_verified_claims']]
claims += ['', 'Every statement is scoped by FINAL_HANDOFF.md and artifacts/v15/twin/final/independent_verification.json. No prior claim or result was overwritten.', '']
(ROOT/'v15/twin/CLAIMS_FINAL.md').write_text('\n'.join(claims))
print('Wrote final handoff and claims without opening a preview.')
