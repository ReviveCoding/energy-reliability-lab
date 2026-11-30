# 재현 안내

Python은 -B와 PYTHONDONTWRITEBYTECODE=1을 사용한다. BLAS/OpenMP thread는1로 고정한다. 모든 v1-v11 의존성과 v12 scientific source/model lock을 보존한다. 기존 결과 디렉터리에 덮어쓰는 실행은 거절한다.

```bash
cd /workspace/scratch/175692e40ad2/work/energy_method_lab/v12/signal
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python -B run_v12.py reproduce --output reproduction_check_001
python -B run_v12.py evaluate --output results_check_001
python -B verify_v12.py final
python -B review_v12.py
```

첫 두 명령은 원 관측·후보 fitting·원 인증을 seed에서 실제로 다시 생성한다. 저장된 case만 불러와 정책을 돌리는 명령이 아니다. reproduction은 첫 final seed 한 개, evaluate는 잠긴 final16seed 전부를 생성한다. 생성된 policy_rows.csv는 원 results의 대응 seed와 비교할 수 있다. verify_v12.py final은 전달된 원 results/reproduction을 대상으로 모든 값 회귀모델을 저장된 학습/calibration 자료에서 재학습하여 정확히 일치하는지도 검사한다.

최초 개발부터 전체를 재실행하려면 기존 산출물을 덮어쓰지 않는 별도의 전체 프로젝트 복사본에서 v12/signal의 소스와 protocol만 둔 상태로 다음 순서로 실행한다. 상대 의존성은 v1-v11 원본과 동일해야 한다.

```bash
python -B verify_v12.py
python -B run_v12.py freeze
python -B run_v12.py development --output development
python -B run_v12.py evaluate --output results
python -B run_v12.py reproduce --output reproduction
python -B verify_v12.py final
python -B review_v12.py
python -B report_v12.py
```

development는 재사용96seed에서 모델을 새로 학습하며 새32 calibration과 새16 selection 관측을 실제 생성한다. selection이 저장되고 model lock이 완성되기 전에는 final 실행이 허용되지 않는다. source_lock은 signal_v12.py, run_v12.py, verify_v12.py, protocol.json과 inherited source/model hashes를 고정한다. review_v12.py/report_v12.py는 정책 결정을 하지 않는 산술검증 및 보고 코드다.

표본수는 final16seed다. 각 seed의10조건 및 여러 정책을 독립 표본으로 세지 않는다. 실제 외부 관측자료 검증은 포함하지 않는다.
