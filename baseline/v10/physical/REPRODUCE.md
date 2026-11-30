# PhysicalTwin v10 재현

## 포함된 결과와 실행 범위

`results/`는 잠긴 최종 성능 16시드와 조건별 독립 보정 20,000회 결과다. `debug/`는 별도의 구현 검사 2시드이며 최종 추론에 합치지 않는다. 원래 실행 이후 별도 프로세스에서 최종 전체를 다시 생성하여 `RUN.json`을 제외한 11개 파일의 바이트 동일성을 확인했다. 구체적인 해시는 `VERIFICATION.json`에 있다.

배포 ZIP은 중복 용량을 줄이기 위해 재현 결과의 두 번째 복사본을 제외한다. 원본 결과, 재현 프로그램과 완료된 해시 비교 기록은 포함한다. 최종 결과를 읽어 재학습하거나 설정을 고르는 단계는 없다.

## 실행

압축을 해제한 `energy_method_lab/v10/physical`에서 다음 명령을 실행한다. 기존 `results/`는 보존하고 새 `reproduction/`을 생성한다. 해당 디렉터리가 이미 있으면 다른 위치에 보존한 뒤 실행해야 한다. 코드는 기존 결과 덮어쓰기를 거부한다.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 -B run.py --phase reproduce
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 -B verify.py --final
```

계약 검사만 실행할 때는 다음과 같다.

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B verify.py
```

잠금은 이미 존재하며 다시 만들지 않는다. `protocol_lock.json`에 고정한 Python, NumPy, pandas, SciPy 버전 및 의존 파일 hash가 일치해야 최종 재현을 시작한다. 다른 runtime에서의 결과는 별도 재현으로 취급해야 한다. 검증을 통과시키기 위해 잠금 파일을 바꾸면 원래의 바이트 재현을 검증한 것이 아니다.

## 의존성

v10 파일 외에는 `v4/physical`, `v5/physical`, `v8/physical`, `v9/physical`의 Python 원본과 그 import 경로가 필요하다. 번들에는 이전 Python 소스를 원래 상대경로로 포함한다. 실제 배터리 데이터나 외부 네트워크 입력은 필요 없다.

## 해석

재현 성공은 기록된 시뮬레이션과 계산의 재현을 뜻한다. 실제 배터리 측정에서의 성능, 고정 메뉴 밖의 손실 보장 또는 비정규 잡음의 인증을 뜻하지 않는다. 동시 사건의 확률적 실패가 일부 관측되는 것은 `passed` 검증과 구분한다. 결과 파일에는 실패와 가정 밖 harm을 그대로 남긴다.
