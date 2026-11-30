# v14 기준선 및 실행 환경 감사

감사일: 2026-11-30. 아래 기록은 처음 수행한 읽기 전용 조사와 기준선 smoke 검사, 후속 외부자료 출처 확인을 모은 것이다. 최종 성능 수치의 근거는 각 프로젝트의 잠금 후 평가 산출물이다.

## 1. 작업 위치와 Git 기준점

사용자의 기존 저장소는 `E:\Project11\energy-v14`이다. 조사 당시 `main`의 HEAD는 `3bd8ca485292fda1daab077e08d27c211c8ae285`였고 작업 트리는 깨끗했다. 외부 remote와 tag는 없었다. 기존 마지막 변경은 Windows의 표준 라이브러리 import 충돌을 피하면서 보존된 과학 코드를 실행하는 변경이었다.

동봉된 v14 전환 아카이브의 네 번째 저장 버전을 별도 계산 환경에 풀었다. 압축 크기는 11,954,169 bytes이고 추출 파일은 800개였다. 이 복사본의 로컬 Git 기준점 `e30d52e`는 기존 Windows Git 이력을 대체하지 않는 별도 snapshot이다. 이력을 전달할 때 두 기준점을 동일한 commit으로 주장하지 않는다.

| 프로젝트 | 브랜치 | Windows 작업 트리 | 새 소스 |
|---|---|---|---|
| DeviceGuard-Sense | v14/device | E:\Project11\energy-v14-worktrees\device | v14/device/ |
| MarketForge-QTR-Energy | v14/market | E:\Project11\energy-v14-worktrees\market | v14/market/ |
| SignalForge-QX-Acquire | v14/signal | E:\Project11\energy-v14-worktrees\signal | v14/signal/ |
| PhysicalTwin-Audit | v14/physical | E:\Project11\energy-v14-worktrees\physical | v14/physical/ |
| TwinResolve-Interval | v14/twin | E:\Project11\energy-v14-worktrees\twin | v14/twin/ |

다섯 Windows 브랜치는 모두 기존 `3bd8ca4`에서 생성했다. 계산 환경에도 대응하는 다섯 worktree를 만들었다. 공통 보고와 통합 검증은 `v14/integration`에서 수행한다. 원래 main과 역사 증거는 보존한다.

## 2. 정확한 소스와 증거 위치

| 프로젝트 | 실행 가능한 비교 기준선 | 필요한 상속 코드 |
|---|---|---|
| Device | baseline/v12/deviceguard/methods.py, protocol.json | v11, v10, v8, v6, v5 구현과 원래 생성기 |
| Market | baseline/v12/market/methods.py, baseline/v11/market/methods.py | 원래 feature builder, 학습 budget, residual/direct HGB |
| Signal | baseline/v12/signal/signal_v12.py, protocol.json | v11/v10/v9 후보, 독립 audit, 보존된 development 모델 |
| Physical | baseline/v12/physical/core.py, protocol.json | Gray4/Gray7 물리모델, IID/correlated audit |
| Twin | baseline/v12/twinresolve/methods.py, protocol.json | 원래 latent direct 및 common correction |

모든 보존 대상 파일의 byte digest와 상속 출처는 `config/frozen_files.json`에 있다. 포함된 개발 입력에는 UCI Appliances, Tetouan 개발 자료, Signal 역사 학습 trajectory가 있다. 이들은 새로운 외부 평가 모집단으로 재분류하지 않는다.

v13에는 실행 소스 대신 아래 여섯 증거 파일이 있다.

- evidence/v13/REPRODUCE_v13.md
- evidence/v13/energy_methods_v13_delivery_manifest.json
- evidence/v13/energy_methods_v13_execution_notes.md
- evidence/v13/energy_methods_v13_experiment_comparisons.csv
- evidence/v13/energy_methods_v13_experiment_verification.json
- evidence/v13/energy_methods_v13_targeted_experiments_report_ko.md

`config/source_archives.json`의 v12 전체 원본 ZIP 세 개는 각각 418,152,912, 415,187,413, 245,128,994 bytes이다. 현재 휴대용 작업 폴더는 전체 원시 결과 아카이브를 다시 포함하지 않는다. 동봉 파일의 digest 검증과 원본 ZIP 전체의 재검증은 구분한다.

v13 원본 ZIP은 499,332,561 bytes, SHA-256 `cfede5d7be4969421df491898d5601574a3d47685592e0fea08c8bceb54654d2`로 manifest에 명시되어 있으나 확보되지 않았다. 따라서 정확한 v13 소스 재실행, v13 원시 결과 재계산, 독립 재구현과 원본의 동등성은 NOT VERIFIED이다. 이 비교를 필요로 하지 않는 실제 v12 대비 v14 개발과 잠금 평가는 계속한다. 재구현 진단군에는 독립된 이름과 출처를 붙인다.

## 3. 먼저 실행한 검사와 환경

`python3 -B start.py --check`가 역사 파일 762개와 프로젝트 entry point 다섯 개를 확인했다. digest 불일치는 없었다. `python3 -B scripts/smoke.py`도 모두 통과했다.

| 프로젝트 | 기준선 smoke 결과 |
|---|---|
| Device | 계약 검사 10개 통과 |
| Market | native 계약 검사 4개와 v12 guard 검사 통과 |
| Signal | precheck 216개 통과 |
| Physical | precheck 6개 통과 |
| Twin | maturity, future-label, fallback 검사 통과 |

역사 검사 중 파일을 쓰는 스크립트는 `scripts/smoke.py`의 임시 복사본 경로를 사용했다. 원래 역사 출력에 새 결과를 기록하지 않았다.

| 항목 | 계산 환경 | Windows 기존 .venv |
|---|---|---|
| Python | 3.12.14 | 3.11.9 |
| numpy | 2.3.5 | 2.3.5 |
| scipy | 1.17.0 | 1.17.0 |
| pandas | 2.2.3 | 2.2.3 |
| scikit-learn | 1.8.0 | 1.8.0 |
| joblib | 1.5.3 | 1.5.3 |
| threadpoolctl | 3.6.0 | 3.6.0 |

실험은 Python 3.12.14, 고정된 여섯 패키지 버전, BLAS/OpenMP 단일 thread로 실행한다. Windows의 Python 버전 차이는 실제 출처에 남긴다. Windows에서 수행하는 이식성 검사나 재실행은 새 독립 seed 표본으로 계산하지 않는다. 프로젝트별 잠금은 실제 소스, 선택 설정, seed registry와 실행 의존성을 기록한다.

## 4. 유지할 기본값과 비교군

| 프로젝트 | 유지할 기본값 | 필수 강한 비교군과 주요 판정 |
|---|---|---|
| Device | v12 anchor-monitor-horizon | sensitivity, no-query, 고정 audit, 진단 oracle; J 0.5% 개선, 상태별 harm gate |
| Market | v11_input 및 검증된 원래 endpoint | legacy_full, raw residual, 동일 입력/용량 direct HGB; 새 외부 domain 필수 |
| Signal | v12 complete-plan | fixed-certified, fixed-supervised, no-query 및 원래 대조군; delay0/96 각각 J 0.01 개선 |
| Physical | v12 fixed Gray7 singleton | 같은 예산의 메뉴 audit, unchecked, baseline 및 원래 진단군; IID/correlated 각각 판정 |
| Twin | latent direct | v12 common correction, lower/upper experts; controlled와 새 external의 원 interval score |

어느 프로젝트도 다른 프로젝트의 성능으로 승격을 보충할 수 없다. 개발 결과가 좋지 않아도 기준을 낮추거나 최종 결과에 맞춰 후보군을 바꾸지 않는다.

## 5. 실험 명령과 결과 위치

위의 start 명령은 감사 당시 작업 환경의 진입점이다. 현재 배포본의 검증 절차는 `docs/REPRODUCIBILITY.md`를 따른다. 역사 소스에서 직접 실행하는 문서의 경로는 전체 원본 배포 구조를 전제로 할 수 있다. 필요한 경우 `python scripts/run_baseline.py PATH/TO/SCRIPT.py ...`를 임시 복사본에 사용한다.

새 프로젝트별 `v14/<project>/HANDOFF.md`에는 정확한 development, selection, lock, final, 독립 통계 명령을 기록한다. 새 원시 결과, query ledger, per-seed 표, model/source lock, 실행 영수증은 `artifacts/v14/<project>/`에만 쓴다. 최종 실행은 잠금 검증과 기존 final 거부 검사 이후 한 번 수행한다. 실패 시 흔적을 보존하며, 단순 재계산이나 이식성 검사는 n을 늘리지 않는다.

## 6. 정보 경계와 회계상 위험

- Device: 요청하지 않은 센서값이나 아직 도착하지 않은 target을 posterior에 넣지 않는다. target+추가 지연의 strict maturity, 구매 중복, label 중복, upfront audit와 monitor 비용, 마지막 의사결정 전에 쓸 수 있는 label을 확인한다. 원래 J에 없는 launch opportunity cost를 새 절감액으로 해석하지 않는다.
- Market: 실제 도착한 target만 Hedge를 갱신한다. state별 update를 global에 partial pooling하되 미래 MAE, test scaler, 무상 recent correction을 허용하지 않는다. direct HGB의 입력 수, tree/leaf 수와 upstream budget을 맞춘다.
- Signal: paid PrefixProvider 밖의 risk, scenario, future prefix를 runtime이 읽지 않는다. fitting/audit 분할과 원래 여덟 후보 및 다섯 look의 delta 배분을 유지한다. 대기 중에는 이미 인증한 snapshot만 서비스한다.
- Physical: 후보와 혼합 weight를 audit response를 보기 전에 잠근다. 실험용 잠재 mechanism/shift 이름을 배포 입력으로 사용하지 않는다. 같은 144쌍, nominal 2.5% 계약, 물리 anchor와 연속 영역 검사를 유지한다.
- Twin: issue, meter availability, release, score maturity, update를 따로 보존한다. endpoint 혼합 후에도 유효한 interval이어야 한다. clipping은 weight update에만 사용하고 원래 interval score와 두 tail penalty를 평가한다.

## 7. 새 외부자료 확인

새 자료는 Open Power System Data Household Data 2020-04-15 배포본이다. 출처는 `https://data.open-power-system-data.org/household_data/2020-04-15`, 라이선스는 CC-BY-4.0이다. metadata와 공식 processing notebook을 확인한 뒤 native hourly 누적 전력량을 한 시간 차분으로 변환한다. 누적량을 시간당 사용량으로 직접 읽지 않는다. missing, interpolated endpoint, 음수 reset을 제외하고 실제 UTC 간격을 보존한다. publisher의 resample-last 규칙에 따라 표시 hour의 가용 시각은 hour+1이다.

| 입력 | SHA-256 |
|---|---|
| datapackage.json | 93500241f4bb19f84f2668b100f53ec531e0c7dcbfa5d8759425c1375d588670 |
| household_data_60min_singleindex.csv | 15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60 |

성능을 보기 전에 2016 train, 2017 validation, 2018 test와 split별 유효 origin 1,000개 이상이라는 품질 기준을 기록했다. 이 기준을 통과한 모집단은 residential5와 residential6뿐이다. Market과 Twin이 이 두 가구를 공유하므로 프로젝트 간 외부 모집단 증거는 독립적이지 않다. 16개 random seed는 16개 가구를 뜻하지 않는다. Twin의 추가 24시간 release는 simulation contract이며 실제 공표 이력 검증이 아니다.

## 8. 필요한 공통 변경과 보호 범위

기준선 계산 코드를 고칠 공통 변경은 필요하지 않았다. 프로젝트별 격리 worktree, 고정 seed registry, 기존 hash verifier, 독립 결과 verifier와 전달용 manifest를 사용한다. import 충돌은 새 코드의 명시적 module loader 또는 기존 임시복사 wrapper로 해결한다.

`baseline/`, `evidence/`, `config/frozen_files.json`, `config/source_archives.json`, 역사 model/result/manifest와 seed registry는 수정하지 않는다. 공통 문서의 v14 설명은 기존 역사 진술 뒤에 추가한다. 최종 전달 시 역사 파일 digest 762개를 다시 확인하고, 다섯 프로젝트별 branch와 결과의 관계를 기록한다.
