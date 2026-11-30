"""Build the v6 standalone Korean report and audit note without opening previews."""
from __future__ import annotations
import argparse, json, shutil, re
from pathlib import Path
import pandas as pd

HERE=Path(__file__).resolve().parent


def table(rows, cols):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(str(x[c]).replace('|','/') for c in cols)+' |' for x in rows])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();dest=args.output.resolve();dest.mkdir(parents=True,exist_ok=True)
    ver=json.loads((HERE/'VERIFICATION.json').read_text());exp=json.loads((HERE/'RESULT_EXPORT.json').read_text())
    assert ver['status']=='passed' and exp['primary_rows']==63624 and exp['metric_rows']==865200
    dev=pd.read_csv(HERE/'deviceguard/results/paired.csv',keep_default_na=False)
    dev=dev[dev.holm_family_member.astype(str).str.lower()=='true']
    families=[dict(분석군='DeviceGuard',주비교=len(dev),이득=int(((pd.to_numeric(dev.holm_p)<.05)&(dev.difference<0)).sum()),손해=int(((pd.to_numeric(dev.holm_p)<.05)&(dev.difference>0)).sum()),미확정=int((pd.to_numeric(dev.holm_p)>=.05).sum()))]
    ms=pd.read_csv(HERE/'market_signal/results/primary_comparisons.csv',keep_default_na=False)
    for name,g in ms.groupby('family',sort=False):
        families.append(dict(분석군={'market':'MarketForge','offline':'Signal offline','sentinel':'Signal static','timeline':'Signal timeline'}[name],주비교=len(g),이득=int(((g.p_holm<.05)&(g.difference<0)).sum()),손해=int(((g.p_holm<.05)&(g.difference>0)).sum()),미확정=int((g.p_holm>=.05).sum())))
    tw=pd.read_csv(HERE/'twinresolve/results/paired_comparisons.csv');tw=tw[tw.primary_family]
    families.append(dict(분석군='TwinResolve',주비교=len(tw),이득=int(((tw.p_holm_primary_30<.05)&(tw.mean_difference<0)).sum()),손해=int(((tw.p_holm_primary_30<.05)&(tw.mean_difference>0)).sum()),미확정=int((tw.p_holm_primary_30>=.05).sum())))
    (HERE/'PRIMARY_FAMILIES.json').write_text(json.dumps(families,ensure_ascii=False,indent=2)+'\n')
    report='''# 에너지 알고리즘·방법론 v6 구현 및 초기 실험 결과

기준일: 2026-11-24. 대상은 DeviceGuard, MarketForge-QTR, SignalForge-QX, Physical, TwinResolve의 에너지 방법론 설계다. 이전 분석에서 남긴 구조·정보·비용·통계 문제를 구체적인 알고리즘 대조로 구현하고, 새로운 seed의 초기 실험과 별도 프로세스 재현을 완료했다.

## 1. 이번 결과의 의미

가장 분명한 진전은 정보가 부족했던 문제를 실제 관측과 비용으로 검증한 것이다. SignalForge에서는 현재 라벨을 확보해 과거 조건부 법칙이 달라진 상황에 대응할 수 있었다. Physical에서는 목표 환경의 검증 관측으로 원천 판정을 그대로 옮길 때의 실패를 줄였다. 두 방법 모두 같은 전체 자원을 쓰는 강한 기준법과의 비교가 남아 있어 일반적인 성능 우위로 승격하지 않았다.

DeviceGuard의 유료 target sentinel은 일부 조건의 오차를 줄였지만 총비용까지 회수하는 데 실패한 경우가 많았다. MarketForge에서는 현재 paired 후보군의 낙관적인 test oracle조차 UCI의 단순 ridge를 넘지 못했다. TwinResolve는 공통 구간의 hint 오차를 개선해도 최종 interval score의 Gaussian 대비 개선을 확인하지 못했다. 추가 복잡도가 유용한 조건과 현재 설계의 병목을 확인한 초기 결과다.

| 프로젝트 | 구현한 핵심 변화 | 초기 판단 |
| --- | --- | --- |
| DeviceGuard | 같은 예측기에서 순위 정보만 교체한 oracle 2×2, 독립 source/target sentinel, 관측·label 총비용 | 기존 sensitivity 유지. 순위와 observation update의 오류를 분리할 근거를 얻음 |
| MarketForge-QTR | anchor 정렬×aux/noaux/shuffled continuation, 후보·selector·gate의 hindsight 분해 | UCI의 현 paired 후보군은 강한 ridge보다 부족. Selector 정교화만으로 해결되지 않음 |
| SignalForge-QX | 고정 contract의 OOF 전체-tree 혼합, 독립 current-label fit/audit, empirical Bernstein gate와 도착 지연 | 실제 current law shift에 대응. 같은 라벨 수의 단순 supervised보다 손실이 큰 경우도 명확 |
| Physical | 양의 한 방향 단측 상한, 고정 예산 분할, 두 방향 연속 탐색, target 메뉴 재검증 | 상한과 이전 실패를 개선. 전체 예산으로 학습한 gray7까지 이긴 결과는 아님 |
| TwinResolve | 정합적인 Gaussian 기반 두-tail 보정, 같은 bank에서 Brier/gradient geometry 비교 | Gaussian 대비 확실한 score 개선 없음. 새 손실을 기존 기준법의 대체로 채택하지 않음 |

v1~v5의 코드·데이터·결과1,031개 파일은 사전 snapshot과 byte 단위로 같다. 이번 변경은 v6에 추가했다. 좋은 기준법과 제약을 유지하고, 최종 seed 결과를 본 뒤 학습률·임계값·분할·비용을 바꿔 성과를 만들지 않았다. 이 잠금은 내부 재현 기록이며 외부 등록 연구와 같지는 않다. 근거는 v6/PARENT_SNAPSHOT.json, 각 protocol/source lock, v6/VERIFICATION.json이다.

## 2. 바로 확인할 핵심 수치

다음은 해석을 위한 대표 조건이다. 전체 사전 조건과 대조는 뒤의 프로젝트별 상세 부록에 모두 있다. 손실은 낮을수록 좋다. 서로 다른 단위를 프로젝트 간 순위로 합산하지 않는다.

| 비교 조건 | 후보 | 기준법 | 결과와 의미 |
| --- | --- | --- | --- |
| Device, post-sentinel shift·시간 이질성·64가구·총cap.5·가격.02, 전체 목적 | target LCB .678820 | no-query .634101 | +7.052%, paired-t 기술CI 차이[.026409,.063029], Holm p=.031996. Pilot 이후 변화에 무해성을 제공하지 못함 |
| Device, 같은 shift·시간 이질성, oracle 진단 MSE | 참 response·channel 순위 | fitted 순위 | −.009737%. 별도 true-centered-innovation 진단은 −11.525446%. 배포가능한 전역 최적 oracle이 아님 |
| Market, UCI Wh-MAE | old paired-aux test oracle167.713856 | ridge161.225179 | 현재 고정 후보군 안의 낙관적 선택도 ridge보다 나쁨. 미래 일반화의 상한은 아님 |
| Signal static, strong·과거2048/class·events2048·current512·law shift, expected log loss | sentinel EB1.385711 | mature2.410267, supervised_all1.297696 | 현재 정보로 큰 손실을 줄였지만 같은 라벨을 전부 학습한 기준법이 더 좋음 |
| Signal timeline, strong·rate8·t64·law shift, expected log loss | delay4 EB1.406594 | delay24 EB1.505096 | 차이−.098502, Holm p=.022074. 도착 라벨488대328, 요청520은 같지만 비용1040대520 |
| Physical, B144·fit.5·strong_order·matched, kWh MAE | 단측 contrast .022329 | all-fit gray4 .024079, gray7 .021228 | gray4보다−7.27%, gray7보다+5.19%. 두 비교의 기술CI는 각각0 아래와 위 |
| Physical, 목표 유한 메뉴 | target 재검증152채택·유해0 | source 판정 이전의 유해9 | 같은 총144쌍. 각 행은 공유 자료가 있어 독립152회 실험이 아님 |
| Twin, UCI independent·eta1, Wh interval score | geometry1242.159559 | Gaussian1242.157207, fixed1236.348766 | Gaussian 대비차이+.002351, 기술CI[−.017825,.022528]. Fixed보다+.469996% |
| Twin, UCI stage2·eta1 공통 reference | geometry gradient MSE .008498 | Gaussian .010907 | Hint 오차는 줄었지만 정책 score 개선은 확인되지 않음 |

Device의 전체 목적은 표준화 MSE에 명시한 가격×총지출/평가 case 수를 더한 합성 비용 지표다. Signal의 label 가격 역시 실제 통화가 아닌 가정한 loss-equivalent 단위다. Physical의 kWh 값은 합성 물리 teacher의 응답 오차다. UCI의 Wh는 실제 target 단위를 사용하지만 release는 모의 생성했다.

## 3. 통계적으로 확인한 범위

독립 반복 단위는 각 실험의 paired seed8개다. 같은 seed의 조건·방법·예산·시간은 자료를 공유한다. 후속 재현은 같은 난수의 프로그램 결과를 확인하므로 표본 수를16으로 늘리지 않는다. UCI는 이전부터 사용한 한 가구 holdout이므로, 새seed8개가 새건물8채나 외부 시험8개를 뜻하지 않는다.

아래는 각 사전 family 내부에서 paired-t p값에 Holm 보정을 적용한 집계다. 여러 family를 모두 묶은 전체 실험의 familywise 보장을 주장하지 않는다. 작은 seed 수에서 paired-t의 근사, 반복 사용한 데이터, 특정 DGP라는 범위는 남는다. 미확정은 동등성 또는 효과 없음의 증명이 아니다. 이득·손해의 개수는 독립된 새로운 발견 수가 아니다.

'''
    report+=table(families,['분석군','주비교','이득','손해','미확정'])
    report+='''

Physical은 사전 고정한 분할·방법·예산의 기술적 paired-t 구간을 제공한다. 다중비교 보정된 승자 선언을 하지 않으며, 가장 좋은 분할을 시험 결과로 선택해 재배포하지 않았다. Physical의 known-Gaussian 메뉴 위험 상한은 이 실험 간 평균 차이 검정과 별도의 주장이다. α=.025는 각 고정 certificate의 무조건적 오류 확률 수준이며, 채택된 결과 중 오류 비율2.5%나 전체 grid의 동시 보장을 뜻하지 않는다.

원천 Physical 실험1,944행 중311채택에서 유해채택12개가 있었고 모두 같은 seed12211 및 confidence-event 실패에 집중됐다. 목표 재검증의 유해0을 미래에도 오류가 없는 것으로 해석하지 않는다. Signal 역시 current joint가 고정된 새 deployment cohort와 분리된 fit/audit 표본이라는 조건 아래 유효성을 해석한다. Drift가 계속 섞이는 일반적인 change-point 검출기로 실증한 것은 아니다.

## 4. 자원과 정보의 비교 조건

Device의 target sentinel은16/64가구에서 실제 query와 target label을 확보한다. 같은 배포 cap 표와 같은 총비용 cap 표를 모두 남겼다. 총비용 cap에서는 선행 관측·label 비용을 먼저 차감한다. 이미 알려진 source label과 새 target label의 비용을 구분했고 중복 label을 두 번 청구하지 않았다. 공공 full calibration은 첫 batch에 큰 비용을 요구하므로 비용을 숨겨 target sentinel과 같게 취급하지 않았다. Target sentinel에 별도 DP mechanism을 적용하지 않았으며 기존 training-household DP를 전체 새 pipeline의 privacy 보장으로 확대하지 않는다.

Market의 warmup은 같은 seed에서 공유하고 old/aligned anchor마다 aux/noaux/shuffled continuation을 실제로 수행했다. noaux도 구현상 auxiliary initializer에 접근한 비용을 기록했다. Wh 목적의 최종 선택·보정과 neural 학습 목적은 다르다. 이번에 native Wh-loss 학습까지 구현한 것은 아니다.

Signal의 supervised_all은 gate에 쓴 라벨까지 모두 학습하는 강한 정보량 기준이다. Gate는 일부를 독립 audit에 써서 위험 평가를 얻는 대신 학습 표본을 줄인다. 조기 label은 같은 시점에 더 많은 정보를 주지만 요청 단가가 늘어난다. Timeline의 조기 대 보통 지연 차이는 빠른 정보 획득의 가치이며 같은 도착 정보량에서 알고리즘만 비교한 결과가 아니다.

Physical의 target 검증72쌍은 기존 source 검증72쌍을 대체하며 총144쌍을 유지한다. 응답쌍 하나는 두 물리 경로이므로288rollout에 해당한다. 목표 열화 flag나 미래 평가 정답은 학습자에게 주지 않았다. 고정12점 메뉴의 제곱위험과 별도 연속 입력 은행의 MAE를 구분했다.

Twin의 Brier와 geometry는 같은 feature·가우시안 reference bank·성숙 label·fit 일정·iteration 상한을 사용한다. Geometry에는 실제 iteration 차이가 있어 동일 계산시간이라고 주장하지 않는다. Common-reference hint 진단과 각 실제 정책의 발행 성능을 별도로 평가했다.

## 5. 선행연구와 이번 구현의 위치

이 문서의 실험 수치는 제공한 CSV와 코드에서 계산했다. 외부 문헌은 관련 원리와 차별화 범위를 확인하는 근거다. 문헌의 성능 수치를 우리 결과처럼 합치거나, 이론의 가정이 다른 구현에 정리를 자동 이전하지 않았다.

| 관련 원리와 1차 출처 | 이미 알려진 내용 | 이번에 구현·검증한 구체적 차이 |
| --- | --- | --- |
| [Acquisition Conditioned Oracle, ICML2024](https://proceedings.mlr.press/v235/valancius24a.html) | 예측에 도움이 되는 feature를 비용과 함께 획득 | 같은 predictor에서 ranking 정보와 실제 observation update를 분리하고 유료 target sentinel의 총예산 효과를 측정. ACO 자체와 경쟁 실험을 한 것은 아님 |
| [ForkMerge, NeurIPS2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/60f9118a849e8e9a0c67e2a36ad80ebf-Abstract-Conference.html) | Target validation을 통한 auxiliary branch 평가·결합 | Anchor 선택과 continuation의 factorial, 현재 후보군의 hindsight headroom·selector gap·gate gap 분해 |
| [Super Learner, 2007](https://doi.org/10.2202/1544-6115.1309) | V-fold prediction으로 후보 결합 weight를 선택 | 동일 prior/event contract의 완성된 tree를 OOF로 혼합하고 full-data refit과 ensemble을 비교 |
| [BBSE, ICML2018](https://proceedings.mlr.press/v80/lipton18a.html), [Calibration-Aware Online Adaptation, UAI2026](https://proceedings.mlr.press/v337/jeong26a.html) | 조건부 법칙 안정성 아래 label prior 추정과 calibration 오차 고려 | 같은 event marginal의 다른 세계에 current labels를 추가해 식별·검증·비용을 분리 |
| [Maurer–Pontil, COLT2009](https://www.cs.mcgill.ca/~colt2009/papers/012.pdf), [Learn then Test](https://arxiv.org/abs/2110.01052) | 표본분산을 쓰는 위험 상한, 독립 calibration과 다중 선택 제어 | 분리된 current-label audit의 paired log-loss, 사전 후보·확인 시점의 유한 union bound. 물리 실험은 알려진 Gaussian 고정 메뉴의 별도 상한 |
| [High Probability Risk Control Under Covariate Shift, 2025](https://proceedings.mlr.press/v266/almeida25a.html) | Covariate shift에서 calibration loss 가중 | 응답 법칙이 변하는 물리 target을 실제로 재검증. Covariate 가중만으로 동일한 보장을 얻었다고 하지 않음 |
| [AgACI, ICML2022](https://proceedings.mlr.press/v162/zaffran22a.html), [Online Learning with Optimism and Delay, ICML2021](https://proceedings.mlr.press/v139/flaspohler21a.html) | Adaptive interval 전문가 결합과 지연 optimistic hint | 고정 발행 결정의 tail 확률 보정을 동일 bank에서 비교하고 centered gradient geometry를 학습 목적에 반영 |

현재 참신성 후보는 이런 구체적인 정보·목적함수·비용 결합과 반증 가능한 대조에 있다. 최초 이론이나 기존 방법 전반에 대한 성능 우위를 확인한 단계는 아니다. 수학적 항등식, 유한 메뉴 상한, probability coherence, 실제 heldout 성능을 서로 다른 검증 수준으로 다룬다. 상세 부록은 각 수식의 가정과 실제로 남겨 둔 범위를 명시한다.

## 6. 다음 개발의 우선순위

| 프로젝트 | 유지할 부분 | 이번 결과가 지지하는 다음 질문 | 후속 채택 기준 |
| --- | --- | --- | --- |
| Device | 기존 sensitivity·deadline·DP fit | 실제 관측 업데이트의 misspecification을 관측 가능한 정보로 줄일 수 있는가 | 새 표본에서 no-query와 sensitivity를 총비용으로 비교하고 sentinel 이후 shift까지 포함 |
| Market | 강한 ridge와 고정 OOF/gate 분리 | Base 표현·학습 목적·시간 안정성이 paired 후보의 정보 한계를 바꿀 수 있는가 | 현재 후보 선택만 바꾼 효과와 후보 자체를 바꾼 효과를 분리, 새 holdout에서 평가 |
| Signal | 확률 contract·fit/audit 분리·supervised 기준 | Audit에 쓰는 라벨과 조기 확보 비용을 줄여 안전성과 정확도의 비용을 낮출 수 있는가 | 같은 요청/도착/지출 조건에서 supervised_all과 비교, 계속 변하는 cohort에 맞는 별도 설계 |
| Physical | 강한 all-fit gray7·물리 제약·목표 재검증 | 미지 분산·상관 잡음·더 넓은 목표 입력에서도 유용한가 | 실제 또는 별도 teacher에서 같은 총예산 비교, 유한 메뉴와 모집단 위험 범위 구분 |
| Twin | Gaussian·fixed·uniform·동결 발행 원장 | 더 좋은 tail 정보가 현 전문가 풀에서 실제 정책 이득을 만들 여지가 있는가 | 평가전용 true-tail 통제와 새 실제 release 자료로 hint 개선과 score 개선을 분리 |

이 표는 다음 단계의 제안이다. 새 external dataset, 실제 배터리, native Wh-loss neural 학습, 일반적 drifting-cohort 보장, private selection과 sentinel의 결합, 새 regret 정리는 이번 완료 목록에 포함하지 않는다.

## 7. 산출물, 검증, 읽는 방법

'''
    report+=f'''프로젝트별69개 불변량 검사와 별도 실행49개CSV의 byte 일치를 확인했다. 이전1,031파일도 동일하다. 통합 결과는 주요 method-condition-seed 기록{exp['primary_rows']:,}행에서 지표{exp['metric_rows']:,}행을 추출했다. Device oracle 진단도 이 기록 수에 포함되며 배포가능 정책과 구분한다. 요약표·paired 표·query trace·재현파일을 새로운 관측으로 중복 합치지 않았다.

| 실행 단위 | 주요 원시 행 | 불변량 검사 | 재현한 CSV |
| --- | --- | --- | --- |
| DeviceGuard | 17,088 | 20 | 11 |
| MarketForge와 SignalForge | 29,592 | 16 | 19 |
| Physical | 14,904 | 18 | 9 |
| TwinResolve | 2,040 | 15 | 10 |
| 합계 | 63,624 | 69 | 49 |

통합 결과 파일은 energy_methods_v6_results.csv.gz다. 압축을 풀면 UTF-8 CSV이고 pandas.read_csv는 .gz를 직접 읽을 수 있다. 각 scalar 행에는 project, experiment, dataset, scenario, seed, method, metric, value, value_status, unit, condition_json, source_file, source_row가 있다. source_row는 header를 제외한 원본 CSV의1-based 데이터 행 번호다. {exp['missing_metric_cells']:,}개의 해당되지 않는 metric 칸은0으로 채우지 않고 제외했으며 비유한 값은0개다. 문자열 null은 실제 조건명이므로 결측으로 변환하면 안 된다.

코드 패키지의 v6/RESULT_EXPORT.json에는 source별 grain·행 수·SHA256이 있다. v6/VERIFICATION.json은 부모 불변·lock·테스트·재현을 연결한다. 각 프로젝트의 result_inventory.json은 통계 단위와 비용 단위를 상세히 정의한다. 보고서의 검증 범위는 실행한 CPU 환경과 고정 데이터에 해당하며, 다른 패키지 버전의 byte 재현이나 실제 배포 지연을 측정한 결과는 아니다.

현재 환경은 Python3.12.14, NumPy2.3.5, SciPy1.17.0, pandas2.2.3이며 원래 requirements.txt에 다른 의존성도 고정돼 있다. 각 프로세스의 BLAS thread를1로 설정했다. GPU나 원격 컴퓨터를 사용하지 않았다. 실행 로그의 시간은 공유 환경 관측값이다.

전체 폴더를 압축 해제한 뒤 energy_method_lab에서 다음 명령을 실행할 수 있다. 출력 경로는 존재하지 않는 새 경로를 지정한다.

```bash
python -B v6/run_all.py --output /tmp/energy_v6_replay
python -B v6/verify_artifacts.py --reproduction-root /tmp/energy_v6_replay --output /tmp/energy_v6_replay_verification.json
```

첫 명령은 각 suite의 검사와 잠금된 full run을 차례로 실행한다. 두 번째 명령은 새 실행과 포함된 결과CSV를 실제로 비교한다. 재실행 없이 verify_artifacts.py를 실행하면 포함된 hash와 저장된 재현 receipt를 점검하며 새 실험을 했다고 주장하지 않는다.

검토 중 결과 단위 metadata와 Market/Signal coherence 범위의 문장을 정정했다. 실험 코드·프로토콜·CSV·통계 결론은 바뀌지 않았다. 최초 Market/Signal 보고서는 energy_methods_v6_market_signal_initial_ko.md로 별도 제공하며, 다른 최초 metadata·개발 최적화 전 코드와 debug는 코드 패키지의 audit_archive에 있다. 변경 이유와 최초본 위치는 검토 기록에 정리했다.

아래 상세 부록은 각 프로젝트의 완성된 방법·실험·가정·전체 비교표를 함께 담는다. 이 문서만으로 주요 결론과 구현 경계를 읽을 수 있고 원시CSV로 숫자를 추적할 수 있다.
'''
    for label,folder in [('A. DeviceGuard','deviceguard'),('B. MarketForge와 SignalForge','market_signal'),('C. Physical','physical'),('D. TwinResolve','twinresolve')]:
        text=(HERE/folder/'METHODS_RESULTS.md').read_text()
        text=re.sub(r'^(#{1,5}) ',r'#\1 ',text,flags=re.MULTILINE)
        report+='\n\n## 상세 부록 '+label+'\n\n'+text
    (HERE/'REPORT_KO.md').write_text(report)
    shutil.copyfile(HERE/'REPORT_KO.md',dest/'energy_methods_v6_report_ko.md')
    initial=HERE/'market_signal/audit_archive/METHODS_RESULTS.md.initial'
    assert initial.exists()
    shutil.copyfile(initial,dest/'energy_methods_v6_market_signal_initial_ko.md')
    review='''# 에너지 방법론 v6 통합 검토 기록

## 완료 범위

이전 분석의 개선 후보를 다섯 프로젝트에 구현하고 fresh8seed 실험, 제외된 개발 seed, source/protocol 잠금, 비용·label 가용성 검사와 같은-seed 별도 프로세스 재현을 완료했다. v1~v5의1,031개파일은 초기 SHA256 snapshot과 같다. 전체69불변량 검사 및49CSV byte 재현을 확인했다. 통합 CSV는63,624주요 기록에서865,200metric행을 만들며43,416개의 해당되지 않는 칸을0으로 대체하지 않았다.

## 수정 전 버전과 수정 사항

| 대상 | 처음 작성한 내용 또는 구현 | 확인 뒤 변경 | 보존 위치 |
| --- | --- | --- | --- |
| Device 개발 실행 | optional greedy에서 모든 순위를 정렬 | 어차피 탈락하는 비양수 net value를 정렬 전에 제거해 실행시간 단축. 추가 invariant와11debugCSV byte일치 확인 뒤 최종 잠금 | v6/deviceguard/audit_archive |
| Physical inventory | 메뉴 결과에 배포 전용 metric 일부를 복사 | 실제 CSV schema에 맞는 메뉴 metric만 남김. 실험코드·CSV·수치 불변 | v6/physical/audit_archive |
| Twin inventory | score_scale을 UCI Wh 단위로 읽을 수 있는 twin_energy로 기재 | 실제 calibration residual 단위인 normalized_energy로 정정. 최종 score/width의Wh와 구분 | v6/twinresolve/audit_archive/result_inventory.initial.json 및 inventory_correction.json |
| Market/Signal 보고서 | 최대 coherence 오차3.33e−16을 전체처럼 표현 | sentinel/timeline의3.33e−16과 offline local9.9495e−12·root-leaf1.3429e−11을 분리. 실험수치·판정 불변 | energy_methods_v6_market_signal_initial_ko.md 및 v6/market_signal/audit_archive |

사용자가 최초본과 수정본을 비교할 수 있게 원문과 코드 개발기록을 보존했다. Root 통합 최종 보고서는 위 정정을 반영한 프로젝트 문서를 바탕으로 생성했다. 최종 seed 성능을 본 뒤 실험 hyperparameter를 조정하거나 새 run을 승자로 고르지 않았다.

## 독립 검토

Market/Signal의 empirical Bernstein 상한, 전체지원 range, parity fit/audit 분리, 지연 label prefix, 평가전용 truth, current-label 비용과36개 primary 검정의 p/Holm을 읽기 전용으로 다시 확인했다. 기록은 v6/verification/MARKET_SIGNAL_INDEPENDENT_REVIEW.md에 있다.

Twin의 geometry 식, Gaussian logit correction, 두-tail Brier, maturity와 frozen bank, primary30개 paired 통계를 raw에서 재계산했다. 차이는 수치 반올림 수준으로 일치했다. 기록은 v6/verification/TWIN_INDEPENDENT_REVIEW.md에 있다. 공통 reference gradient 오차 개선과 실제 정책 score를 구분했다.

## 결과를 과장하지 않기 위해 확인한 항목

독립 단위는8seed이며49CSV 재현이나 여러 조건의 수를 새 표본으로 더하지 않았다. UCI는 같은 한가구 holdout을 재사용했고 release는 모의다. Physical의 certificate는 알려진 Gaussian 잡음과 고정 유한 메뉴에 조건부이며 강한 전체학습 baseline을 별도로 유지했다. Signal의 EB는 stationary current cohort의 fit/audit 독립성이 필요하고 모든 시나리오를 하나의95%범위로 보장하지 않는다. Device의 target sentinel은 DP로 처리하지 않아 training-only privacy를 전체 pipeline에 확대하지 않았다.

주요 family는 최종 난수 실행 전에 정했고 Holm은 family별로 적용했다. Physical의 다수 paired 구간과 oracle 진단은 기술적·탐색적이다. 부정 결과, 유해채택, 비용을 포함하면 뒤집히는 결과를 모두 남겼다.

## 전달 검증

파일을 자동으로 열거나 미리보기·렌더링하지 않았다. 통합 source_row·grain·단위·literal null을 점검했으며 코드 패키지의 manifest·ZIP CRC·경로와 압축CSV hash를 확인한 최종 결과는 DELIVERY_QA.json에 기록한다. 생성 파일만으로도 방법·결과·검토와 실행 절차를 확인할 수 있다.
'''
    for folder in ['deviceguard','market_signal','physical','twinresolve']:
        review+='\n\n## '+folder+' 상세 검토\n\n'+re.sub(r'^(#{1,5}) ',r'#\1 ',(HERE/folder/'REVIEW_LOG.md').read_text(),flags=re.MULTILINE)
    (HERE/'REVIEW_LOG.md').write_text(review)
    shutil.copyfile(HERE/'REVIEW_LOG.md',dest/'energy_methods_v6_review_log_ko.md')
    print(json.dumps({'report_bytes':len(report.encode()),'review_bytes':len(review.encode()),'initial_market_report_provided':True,'families':families},ensure_ascii=False))


if __name__=='__main__':main()
