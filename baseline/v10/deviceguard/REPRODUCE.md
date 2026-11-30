# DeviceGuard ENERGY v10 재현

## 입력과 환경

Python3,NumPy,pandas,SciPy가 필요하다. CPU만 사용하며 각 프로세스의OPENBLAS_NUM_THREADS,OMP_NUM_THREADS,MKL_NUM_THREADS,NUMEXPR_NUM_THREADS를1로 설정한다. 외부 raw data나 별도 pretrained model은 필요하지 않는다. 고정 seed와 코드로 공공/훈련/감사/test cohort를 생성한다.

`DEPENDENCIES.json`의`runtime_python_files`에는v2/reference_v1.py,v3–v9 DeviceGuard methods.py가 있다. Source lock은energy_method_lab아래의v10이전 모든.py를 해시하므로,실행에 직접 쓰지 않는 해시대상도 경로를 유지한다. 원모델과원프로토콜을 수정하지 않는다. v10/protocol.json과PROTOCOL_LOCK.json을 포함해야 한다.

## 새로운 출력으로 전체 재현

프로젝트 루트에서 아직 존재하지 않는 v10/deviceguard 하위 경로를 지정한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
python -B v10/deviceguard/run.py --mode final --output /absolute/path/energy_method_lab/v10/deviceguard/new_reproduction
```

이 잠긴 runner는 모든과학소스·설정해시를 검사한다. `run.py --lock`을 다시 실행하거나 기존 lock을 덮어쓰지 않는다. 이미 제공한results/reproduction 디렉터리를 덮어쓰지 않는다.

현재 제공한 실제 재현은메모리를줄이는`resume_run.py`로16seed를 하나씩 실행하고,동일순서로rawCSV바이트를합쳤다. 빈출력디렉터리를 가진 별도 작업사본에서는다음과같이실행한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B v10/deviceguard/resume_run.py --replay
```

이 명령의기본목적지는`v10/deviceguard/reproduction`이므로기존검증산출물이있는제공본에는그대로실행하지않는다. 기존final의미완료checkpoint재개용은`resume_run.py`이며,완료된SUMMARY가있으면재개를거절한다. 과학소스는두실행방식에서같다.

## 불변식과 검증

```bash
python -B -m unittest discover -s v10/deviceguard -p test_methods.py -v
python -B -m unittest discover -s v10/deviceguard -p test_operational_adapter.py -v
python -B v10/deviceguard/verify_results.py
```

`verify_results.py`는제공된results와reproduction의11개CSV를바이트비교하고전체20primary를독립재계산한다. 감사label은가구/window/case로중복제거하여비용을다시계산한다. 모든선택의절대시각은실험에서검사하고저장trace도별도로확인한다.

완료final의중복checkpoint는`results/checkpoints_verified.zip`에있으며`CHECKPOINT_ARCHIVE.json`에각member해시가있다. 상위rawCSV는그대로있다. 재현의대형audit_queries.csv는공간절약을위해task-specific/tmp파일로연결될수있으며,배포패키지에서는그실제파일내용을포함해야한다.

## 비용과 해석

32가구감사의maximum768과실제중복제거비용을모두예산에포함한다. 대기기회비용은목적함수에없다. 재현은새독립표본이아니다. current audit와target batch사이의대표성,관측도착,합성counterfactual 상태계약을유지해야한다.

`DEVELOPMENT_REVIEW.md`는초기H8실패와H32개발선택을보존한다. `EXECUTION_FAILURES.json`은자원중단과import충돌을기록하며,이는`METHODS_RESULTS.md`의과학적승격기준미달과다른종류의기록이다.
