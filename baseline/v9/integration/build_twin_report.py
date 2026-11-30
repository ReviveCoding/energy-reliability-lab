"""Generate a complete TwinResolve narrative from frozen final result files."""
from pathlib import Path
import json
import pandas as pd
from build_deliverables import mdtable

V9=Path(__file__).resolve().parents[1]
P=V9/'twinresolve'


def main():
    verification=json.loads((P/'VERIFICATION.json').read_text())
    primary=pd.read_csv(P/'results/primary_comparisons.csv')
    d=pd.read_csv(P/'results/per_seed.csv',keep_default_na=False)
    descriptive=pd.read_csv(P/'review/descriptive_condition_comparisons.csv')
    info=pd.read_csv(P/'review/oracle_expected_risk_decomposition.csv')
    macro=pd.read_csv(P/'review/method_macro.csv')
    phases=pd.read_csv(P/'review/phase_descriptive.csv')
    summary=json.loads((P/'results/summary.json').read_text())
    repro=json.loads((P/'reproduction/summary.json').read_text())
    diagnostics=json.loads((P/'review/DIAGNOSTIC_SUMMARY.json').read_text())
    late=pd.read_csv(P/'review/cold_start_sensitivity.csv')
    decision=(P/'review/DECISION_KO.md').read_text()
    pc=primary.rename(columns={'scope':'범위','candidate':'후보','reference':'비교','candidate_mean':'후보평균',
        'reference_mean':'비교평균','relative_change_percent':'변화율%','p_t_holm':'t_Holm','p_sign_holm':'sign_Holm','wins':'개선seed','losses':'악화seed'})
    main_table=mdtable(pc,['범위','후보','비교','후보평균','비교평균','변화율%','t_Holm','sign_Holm','개선seed','악화seed'],7)
    c=descriptive[(descriptive.candidate.isin(['plugin_adaptive_bias_score','plugin_local_score']))&descriptive.reference.eq('gradient_gaussian')]
    condition_table=mdtable(c,['track','condition','scenario','candidate','candidate_mean','reference_mean','relative_change_percent','wins','losses'],7)
    info_table=mdtable(info.groupby(['condition','scenario'])[[
        'future_information_gain_within_shared_hull','remaining_hull_restriction_gap','gaussian_to_oracle_hull_gap']].mean().reset_index(),digits=7)
    keep=['fixed_support','gradient_gaussian','gradient_matured','gradient_endpoint','gradient_arrival',
          'dormplus_none','dormplus_recent','plugin_prior_score','plugin_conditional_score',
          'plugin_adaptive_bias_score','plugin_local_score','plugin_quantile_unrestricted',
          'oracle_prior_score','oracle_conditional_score','oracle_quantile_unrestricted']
    macro_table=mdtable(macro[macro.method.isin(keep)],digits=7)
    bias=phases[(phases.scenario=='release_bias_shift')&phases.method.isin([
        'gradient_gaussian','plugin_conditional_score','plugin_adaptive_bias_score','plugin_local_score'])]
    bias_table=mdtable(bias[['track','condition','phase','method','mean_interval_score','coverage']],digits=7)
    text=r'''# TwinResolve v9: 미래 위험, 정보가치와 행동공간의 분리

작성일: 2026-11-26. 최종 source·protocol 버전9.0.2.

## 1. 결론과 적용 결정

@@DECISION@@

16개 새 seed의 통제 실험과 실제 Tetouan target에 시뮬레이션한 지연 release를 결합한 외부 실험을 완료했다. 동일 source lock을 확인한 별도 프로세스로 전부 다시 실행했다. 전체 성능3,936행, phase7,872행, 분포 적합192행, 정보가치480행을 기록했다. 사전 주대조는8개이며 세 family로 구분했다.

## 2. 문제를 바꾼 이유와 유지한 기준선

앞선 비교는 과거 target의 provisional release로 과거 손실 gradient나 tail 확률을 보정하는 데 집중했다. 이 보정이 실제 미래 발행 interval의 손실을 낮추려면 과거 정보가 미래 target의 분포에 전달되는 경로가 필요하다. v9는 그 경로를 지속성 있는 잠재 상태로 명시하고, 미래 조건부 분포 아래의 실제 기대 interval score를 직접 최소화한다.

원래 v8 expert6개와 이들의 발행 과정은 그대로 재사용한다. 새 필터와 최적화기는 같은 시점의 expert endpoint hull 안에서 interval을 선택한다. 원래 fixed, matured, Gaussian, endpoint, arrival 혼합과 past-tail oracle도 비교군으로 유지했다. 최종 예측을 본 뒤 후보 bank를 더 넓히지 않았다.

추가한 DORM+는 Flaspohler 등의 논문 식을 q=2로 직접 재구현한 지연 최종 피드백 대조다.[1] 무힌트 방식과 최근 성숙 regret를 남은 지연 길이만큼 반복하는 힌트를 함께 기록했다. 저자 코드를 실행한 재현은 아니며, 원 논문의 모든 regret 보장이 전체 재귀 expert 시스템에 자동으로 적용된다고 주장하지 않는다.

## 3. 지속성 양성 대조와 IID 음성 대조

잠재 상태와 outcome은 다음과 같다.

\[
z_t=\rho z_{t-1}+\eta_t,\qquad Y_t=z_t+\epsilon_t,
\]

\[
\operatorname{Var}(z_t)=0.75,\qquad
\operatorname{Var}(\eta_t)=0.75(1-\rho^2),\qquad
\operatorname{Var}(\epsilon_t)=0.25.
\]

rho는0,0.8,0.95다. 모든 조건의 marginal target은 N(0,1)이며, 같은 seed에서 기초 난수를 공유한다. rho0은 과거 target 관측이 미래 Y의 분포를 바꾸지 않는 음성 대조다. 나머지 두 조건은 과거 관측이 잠재 상태를 통해 미래 예측에 도움이 될 수 있는 양성 대조다.

Calibration600개와 test1000개를 사용한다. 두 release 시나리오는 독립 잡음만 있는 경우와 test 절반부터 provisional bias가0.8 증가하는 경우다. 각 과거 target은 lag2에 첫 provisional, lag8에 두 번째 provisional, lag24에 final로 도착한다. 기본 bias는0.15·0.03, 잡음 표준편차는0.65·0.2다.

Controlled 실험의 초기조건으로 calibration 전체 final을 test 시작 전에 제공한다. 생성 상태는 calibration에서 test로 이어지므로 이것은 완전히 관측된 초기 calibration을 가진 통제 실험이다. 처음부터 연속 운영의24-step target 지연을 재현한 warm-up이라고 해석하지 않는다. 모든 방법은 같은 초기정보를 받는다.

Final seed는31103+137i, i=0,...,15다. Debug seed9995103은 추론에 포함하지 않는다. 같은 seed의 rho·release 조건은 독립 반복으로 계산하지 않고 주대조 전에 seed 안에서 평균한다.

## 4. 반복 release를 처리하는 상태 필터

필터 상태는 현재 잠재 상태와 과거24개 target을 함께 보관한다.

\[
S_t=(z_t,Y_{t-1},\ldots,Y_{t-24}).
\]

두 provisional release는 같은 과거 Y 성분에 대한 서로 다른 측정이다. 이 구조로 이미 사용한 release와의 공분산을 유지한다. 이를 서로 독립인 새로운 target 표본처럼 반복해 세지 않는다. Final은 측정 잡음 분산0으로 해당 과거 Y의 남은 불확실성을 제거한다.

| 분포 추정기 | 파라미터와 정보 | 배포 가능성 |
|---|---|---|
| plugin_prior | calibration Gaussian MLE, 성숙 final만 사용 | 계약 아래 가능 |
| plugin_conditional | 같은 MLE, 도착한 provisional과 final; calibration bias 고정 | 계약 아래 가능 |
| plugin_adaptive_bias | 같은 MLE, 이미 final이 도착한 release 잔차로 bias 갱신 | 계약 아래 가능 |
| oracle_prior | 실제 DGP 파라미터, 성숙 final만 사용 | 평가 전용 |
| oracle_conditional | 실제 DGP 파라미터와 bias 일정, 도착한 provisional·final | 평가 전용 |

MLE는 calibration에서 rho∈[0,.995]와 양의 latent innovation·outcome noise를 적합한다. 평균은 calibration 평균으로 고정한다. L-BFGS-B 최대100회이며 수치적으로 초기값보다 목적값이 나쁘면 초기값을 사용한다. Bias 적응은 최근128개 성숙 잔차와 prior 질량64를 사용한다. 테스트에서 미래 target을 알고 bias를 추정하지 않는다. 동일 시점에 final로 새로 알게 된 잔차는 다음 갱신부터 반영되는 보수적 순서다.

여기서 새 `oracle_prior_score`·`oracle_conditional_score`는 미래 AR(1) 상태의 조건부 분포를 사용한다. 보존된 `gradient_prior_oracle`·`gradient_conditional_oracle`는 marginal N(0,1)의 과거 target tail 기준선이다. 이들 이름에 oracle이 들어가더라도 AR(1)의 전체 정보 이력을 조건화한 같은 미래 oracle로 묶지 않는다.

## 5. 실제 기대 score와 같은 action class

명목 coverage는1−alpha=.8이다. 사용한 interval score는 폭과 양쪽 초과를 함께 평가한다.[2]

\[
IS_\alpha(l,u;y)=(u-l)+\frac{2}{\alpha}(l-y)\mathbf1\{y<l\}
+\frac{2}{\alpha}(y-u)\mathbf1\{y>u\}.
\]

조건부 CDF를 F라 하면 기대 score의 endpoint gradient는 다음과 같다.

\[
\nabla_{(l,u)}\mathbb E[IS_\alpha]
=\left(-1+\frac{2F(l)}{\alpha},\ 1-\frac{2(1-F(u))}{\alpha}\right).
\]

각 시점의 여섯 expert endpoint를2차원 점으로 보고 convex hull을 만든다. 비제약 최적 quantile이 hull 안에 있으면 그대로 사용한다. 밖에 있으면 hull 경계 선분마다 convex 목적의 도함수 부호 또는 근을 사용해 최소점을 구한다. 모든 최종 실행에서 KKT 위반 진단이1e−7보다 작은지 확인한다.

`plugin_local_score`는 원래 Gaussian 혼합에서 plug-in 최적 endpoint 쪽으로0.2만큼 이동한다. 두 점이 같은 hull에 있어 local 방식도 같은 action class에 남는다. 부호를 버린 제곱 오차나 이동 크기만을 줄이는 목적이 아니라, 어느 방향으로 움직일 때 기대 실제 score가 줄어드는지 사용한다. 발행 후 실제 미래 loss로 전체 controller를 역전파하는 end-to-end 학습은 아니다.

`plugin_quantile_unrestricted`와 `oracle_quantile_unrestricted`는 expert hull을 벗어날 수 있다. 행동공간 제한이 얼마나 남았는지 보여 주는 평가용 진단이며, 같은 action class의 primary 성능 주장에 넣지 않았다. Plug-in unrestricted는 실제 배포 자체가 가능할 수 있어도 여기서는 별도 설계 변경으로 취급했다.

## 6. 미래 supervision의 성숙 시점

과거 target i의 정보 단계가 영향을 줄 수 있는 발행 시점과 마지막 발행 target의 성숙 시점을 구분했다.

| 정보 단계 | 첫 영향 발행 | 마지막 영향 발행 | 해당 마지막 target의 final 성숙 |
|---|---|---|---|
| 초기 단계 | i+1 | i+1 | i+25 |
| 첫 provisional 이후 | i+2 | i+7 | i+31 |
| 두 번째 provisional 이후 | i+8 | i+23 | i+47 |

과거 Y_i가 i+24에 확정되었다고 해서 그 정보가 영향을 준 모든 미래 발행 loss도 i+24에 관측되는 것은 아니다. 새 방법은 위 실제 미래 score를 학습 label로 미리 쓰지 않고, 도착 정보에 근거한 plug-in 위험을 계산한다. `causal_timing.csv`는 이 구분을 기록한다. 전체 재귀 gradient 학습을 주장하지 않는 이유도 여기에 있다.

## 7. 새 외부 target와 누출 정정

UCI Tetouan의 실제52,416행을 사용한다.[3] 세 zone 각각 다음6개10분 power 평균을 target으로 만들고,1시간 간격으로 예측한다. Target 단위는 공식 출처에서 지정되지 않은 source power 단위다. Power를 에너지로 적분하거나 Wh로 부르지 않는다.

Base HGB는 앞50%의 자료에서만 학습한다. max_iter100, max_leaf_nodes15, learning_rate.08, l2_regularization1, random_state0을 고정했다. Test는70% 이후 처음600 hourly origins다. Test24 origins 전에 끝나는 calibration600개로 base residual bias·scale과 새 상태공간 파라미터를 정한다.

외부 필터는 calibration 종료 뒤24번 무관측 상태 전이를 한 다음 test 시계를 시작한다. Purge 구간의 target·release를 나중에 별도 주입하지 않아 첫24개 test origins에는 사용할 수 있었을 일부 과거 정보도 빠진 cold start가 존재한다. 미래 정보를 더 쓴 오류와는 반대 방향의 제한이며 모든 비교에서 명시한 초기화 계약을 유지한다.

Raw power 특성에서도 target final maturity를 적용했다. 원시 row i의 hourly origin에서 t−24 target의 마지막 원자료는 i−139이며, end-exclusive cutoff는 i−138이다. 모든 power lag·rolling은 이 cutoff 이전만 사용한다. 달력과 직전10분 기상은 즉시 관측 가능한 별도 외생 입력으로 명시했다. 이 정정 전 source와 debug는 보존했다.

실제 target가 있다고 provisional release까지 실제 관측인 것은 아니다. 모든 release 잡음과 halfway bias shift는 시뮬레이션이다. 세 zone은 상관된 반복 조건이며 seed 안에서 평균한다.16 seed는 같은 고정 target에 대해 release 난수를 바꾼 것이므로16개 독립 실제 시계열에 대한 추론이 아니다.

## 8. 사전 주대조8개

@@PRIMARY@@

Persistent positive control은 rho.8·.95의 두 release 조건을 같은 비중으로 평균한다. Controlled macro는 rho0을 포함한6조건이며, external macro는3zone×2release의6조건이다. 각 seed에서 평균한 뒤 paired 검정을 한다.

Family는 oracle_2, deployable_controlled_3, deployable_external_3로 사전 분리했다. Paired t와 exact sign에 각각 family 내부 Holm을 적용한다. 원시 CSV의95% 구간은 pointwise다. 전체8개를 하나로 묶은 보정이나 프로젝트 전체 오류율을 주장하지 않는다.0.5% 실질 개선은 사전 평균 기준이며, 그 flag 자체가 최소 개선량의 신뢰보장은 아니다.

## 9. 강한 기준선과 coverage·폭

@@MACRO@@

Controlled는 표준화 target score, external은 source power score다. 두 숫자를 직접 합치거나 서로 비교하지 않는다. Coverage와 평균 폭은 interval score와 함께 보되, 명목.8의 coverage가 모든 조건에서 보장된다는 주장을 하지 않는다. Width가 짧아졌다는 사실만으로 개선으로 판정하지 않는다.

## 10. 조건별 효과와 이질성

@@CONDITIONS@@

이 표는 primary macro를 분해한 탐색적 기록이다. 조건별 비교를 보고 사후 유리한 조건만 채택하거나 새 운영 규칙으로 바꾸지 않았다. 실제 score에서 plug-in full step과 local step의 방향이 달라질 수 있으며, 내부의 예측 기대위험 감소가 실현 성과와 같은지 이 표에서 확인한다.

## 11. 정보가치와 expert hull 제한

@@INFORMATION@@

표의 첫 열은 같은 공유 hull에서 final-only oracle와 provisional을 사용하는 oracle의 조건부 기대 score 차이다. 두 번째는 conditional oracle의 hull 제한과 비제약 quantile 사이의 차이, 세 번째는 원래 Gaussian 혼합과 conditional oracle의 차이다. 각 seed·조건에서 이 차이들이 수치 허용오차 안에서 음수가 아닌지 확인했다. rho0에서는 첫 차이가 정확히0이다.

이 분해는 같은 시점의 이미 생성된 expert bank에 조건부인 진단이다. Prior estimator가 early release를 무시해도 공유 bank 자체는 그 release의 정보를 담을 수 있다. 따라서 첫 열은 해당 상태 추정기의 추가 정보 효과이며, 모든 가능한 의사결정에 대한 Blackwell 정보가치 정리나 미래에 반드시 회수할 수 있는 개선량이 아니다.

## 12. Bias shift 전후

@@BIAS@@

Phase0은 test 전반, phase1은 bias가 증가한 후반이다. Calibration bias 고정 방식과 성숙한 잔차로 갱신하는 방식의 차이를 모두 보존한다. Bias를 적응하는 데는 final24-step 지연과128개 window가 있으므로 즉시 보정되는 모형이 아니다. Oracle는 알려진 bias 일정을 사용하므로 적응 속도의 현실적인 기준선으로 혼동하지 않는다.

### 12.1 초기정보의 영향을 줄인 후반부 진단

@@LATE@@

Bias shift가 없는 시나리오의 후반부만 별도로 계산했다. Controlled는 clock500 이후, external은300 이후이므로 처음 제공한 calibration과24-origin cold start 구간 자체를 직접 평가하지 않는다. 기존 실행에서 사후 분해한 민감도 분석이며, 별도의 독립 검증 표본이나 새로운 사전 주검정으로 취급하지 않는다. 이 결과를 보고 정책을 바꾸지 않았다.

## 13. 검증과 정정 이력

11개 테스트는 유한 Gaussian batch conditioning과 filter의 일치, 미래 target/release 비간섭, IID 음성 대조, 도착 시점 검사, score gradient·hull 최적화, signed 방향, local hull/descent, 미래 supervision 시점, DORM+ 지연·단위변환, calibration gap, raw power maturity를 확인한다.

별도 구현한 검증기는 runner의 통계 helper를 사용하지 않고8개 primary의 t·sign·Holm을 다시 계산한다. 실제10개 CSV 집합의 바이트,16개 seed×12개 조건의 grain,32개 완료 checkpoint와224개 checkpoint CSV hash, phase와 정보가치 합산, 시간 계약, 고정 source·dependency를 확인한다. 검증기의 gap 검사는 metadata·fit log·timestamp 범위이며 filter 전체를 다시 독립 구현한 것은 아니다. Filter의 수학적 conditioning은 별도 unit test와 읽기 전용 코드 검토로 확인했다.

본실험 시간은@@FINAL_SECONDS@@초, 별도 재현은@@REPRO_SECONDS@@초다. 같은 호스트를 공유한 전체 suite 시간으로, 개별 정책의 상대 계산속도나 실제 latency 성과를 의미하지 않는다.

@@FIT_NOTE@@

Optimizer success가 false인6행은 rho0의 seed31377·31925·32610을 두 release 시나리오에서 반복한 것이다. 모두100회 한도에 도달했고 초기 목적값보다 낮은 유한해를 기록했다. 이를 완전 수렴한 MLE라고 표기하지 않는다. 정확한 IID에서는 latent innovation과 outcome noise의 합만 관측 분산으로 식별되므로 분산 분해의 약한 식별성도 남는다. 최종 결과를 보고 최적화 한도나 초기값을 바꾸지 않았다.

`distribution_fits.csv`의 rho는 추정 rho다. 같은 이름의 조건 key를 fitlog가 덮어썼지만 성능표 per_seed의 rho는 실제 DGP rho로 남아 primary에는 영향이 없다. Review 사본은 estimated_rho와 condition에서 얻은 dgp_rho를 분리했다. 외부자료는 DGP rho가 알려져 있지 않아 비운 값으로 둔다.

최초 debug의 빈 numeric 열 집계 오류, source lock 생성 전 시작한 실패, 외부 gap 초기화 오류, raw power maturity 오류의 최초 source·log·부분 결과를 audit_archive에 보존했다. 후자의 두 정정은 최종 성능표 열람 전에 이루어졌고, 중단한 부분 결과는 최종 성과에 합치지 않았다. v9.0.2 잠금 후 final과 reproduction은 같은 소스·설정으로 실행했다. 기존 v1~v8은 수정하지 않았다.

## 14. 기여 범위와 남은 한계

이번 기여 후보는 과거 release 보정이 미래 의사결정으로 이어지는 경로를 명시하고, 정확한 oracle·실제 추정기·같은 expert hull·비제약 진단을 분리해 실패 위치를 평가한 것이다. Gaussian filtering, proper interval score, convex hull 최적화와 DORM+는 기존 도구다. 새로운 Kalman filtering 정리, 전체 동적 regret나 coverage 보장, 일반 최적 정보가치 정리를 제시하지 않는다.

현재 배포 가능한 추정기는 Gaussian latent AR(1)의 working model이다. 실제 잔차의 비선형성·비정상성·비정규성에 대한 일반적 강건성을 확보한 것이 아니다. 새로운 도시·시간구간, 실제 provisional release archive, 미래 supervision을 기다린 전체 recursive-controller 학습은 별도 연구로 남는다. 추가 실험 없이 이번 최종 데이터에 맞춰 구조나 threshold를 더 바꾸지 않았다.

## 참고문헌과 실행 근거

[1] Flaspohler et al. Online Learning with Optimism and Delay. ICML2021. [공식 논문](https://proceedings.mlr.press/v139/flaspohler21a.html). DORM+ 식은 공식 PDF에서 확인했다. q=2 자체 구현의 범위이며 저자 코드 실행은 아니다.

[2] Gneiting and Raftery. Strictly Proper Scoring Rules, Prediction, and Estimation. JASA2007. DOI10.1198/016214506000001437. [저자 원문](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf).

[3] Salam and El Hibaoui. Power Consumption of Tetouan City. UCI. DOI10.24432/C5B034. [공식 자료](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city).

자체 실행 근거: protocol.json, protocol_lock.json, results와 reproduction의 전체 CSV, VERIFICATION.json, review의 추가 진단, REVIEW_LOG.md, PEER_REVIEW.md. 재실행 명령은 통합 REPRODUCE.md에 있다.
'''
    replacements={'@@DECISION@@':decision,'@@PRIMARY@@':main_table,'@@MACRO@@':macro_table,
        '@@CONDITIONS@@':condition_table,'@@INFORMATION@@':info_table,'@@BIAS@@':bias_table,
        '@@LATE@@':mdtable(late,['track','condition','candidate','relative_change_percent','wins','losses'],7),
        '@@FINAL_SECONDS@@':f"{summary['elapsed_seconds']:.2f}",
        '@@REPRO_SECONDS@@':f"{repro['elapsed_seconds']:.2f}",
        '@@FIT_NOTE@@':f"분포 적합 실행{diagnostics['fit_execution_rows']}행 중 optimizer success 표시는{diagnostics['fit_success_execution_rows']}행이다. 같은 calibration이 여러 release 시나리오에서 반복되며 외부 calibration은 seed 간에도 같으므로 이 행 수를 독립 적합 자료 수로 해석하지 않는다."}
    for key,value in replacements.items():text=text.replace(key,value)
    assert '@@' not in text
    (P/'METHODS_RESULTS.md').write_text(text)
    print('Twin report bytes',len(text.encode()))


if __name__=='__main__':main()
