# ENERGY SignalForge v11 재현

모든 명령은 이 디렉터리에서 실행한다. CPU만 사용하며 모든 수치 라이브러리 thread 수는1이다. v1–v10 의존 파일은 읽기만 한다. 기존 결과 디렉터리를 덮어쓰지 않는다.

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python3 -B verify_v11.py
python3 -B run_v11.py evaluate --output reproduction_all_new
```

전체16개 최종시드의 관측, audit, 정책 결정을 다시 생성한다. 개발에서 선택한 모형을 사용하며 재선택하지 않는다. 별도 출력의 CSV를 원래 results와 비교한다. UTC와 runtime은 수치 재현 대상이 아니다.

실제 수행한 독립 재생은 첫 최종시드83103에 대한 아래 명령이다.

```bash
python3 -B run_v11.py reproduce --output reproduction
python3 -B verify_v11.py final
```

이 경로는 첫 시드의 관측과 audit를 다시 생성한다. 저장된 observable path만으로 stopping을 재생하는 검증과 구분한다. 새 최종실험16시드 전체는 처음 실행에서 실제 생성했다.

개발 전체를 재실행하려면 기존 폴더 복사본에서 아래 명령을 실행한다. 실행은 선택된 모형의 새 lock을 쓰므로 원래 증거 폴더 안에서 기존 policy_lock을 바꾸지 않는다.

```bash
python3 -B run_v11.py development --output development
```

원래 개발은 v10의64개 개발시드 경로를 읽어 재사용하고 새32개 학습시드와 새16개 선택시드의 관측·audit를 생성했다. 재사용 파일 hash는 development/TRAINING_PROVENANCE.json에 있다. 최종 검증은 저장된 개발 사례에서 선택모형과 refit-v9를 다시 학습하여 모형 전체가 동일한지 확인한다.

## 산출물

- protocol.json: seed, primary 기준, 정보 계약, 비용 정의, 선택 절차.
- source_lock.json: 개발 전 code/protocol 및 이전 버전 의존 파일 hash.
- policy_lock.json: 최종 평가 전 선택 모형, 모든 비교 모형과 선택결과 hash.
- results/evaluation_raw_observations.json.gz: 실제 생성한 관측, 역사 정보, 평가 전용 합성 truth.
- results/evaluation_cases.json.gz: 관측 feature, 후보별 평가 위험과 인증 결과.
- results/evaluation_audit_rows.csv: 모든 후보·prefix의 인증 감사.
- results/policy_traces.json.gz: 실제 요청 prefix와 서비스에 사용한 동결 버전.
- results/policy_rows.csv: 각 seed·조건·지연·방법의 비용 및 위험.
- results/per_seed.csv: 조건을 seed 안에서 평균한 독립 비교 단위.
- results/primary_comparisons.csv: 사전 primary4, Holm, 실용 기준.
- results/action_regret_diagnostics.csv: 평가 전용 truth를 사용한 잘못된 중단/구매 진단.
- PRECHECK.json, VERIFICATION.json: 불변식 및 사후 검증.

report_v11.py는 결과를 읽어 보고서만 생성한다. 개발 전 scientific source lock에 포함된 정책·실험·검증 코드를 변경하지 않는다.
