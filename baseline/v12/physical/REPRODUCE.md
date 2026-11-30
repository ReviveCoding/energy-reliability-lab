# PhysicalTwin-Audit v12 재현

기존 결과는 덮어쓰지 않는다. 원본 v1-v11과 v12 scientific source의 hash는 protocol_lock.json에 있다. Python3.12와 RUN.json의 numpy/pandas/scipy 버전을 사용한다. CPU1, 모든 BLAS/OpenMP thread1이다.

빈 결과 경로를 가진 보존 작업 사본에서 실행한 순서:

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B v12/physical/verify.py --phase pre
python -B v12/physical/run.py --phase development
python -B v12/physical/run.py --phase lock
python -B v12/physical/run.py --phase final
python -B v12/physical/run.py --phase reproduce_first
python -B v12/physical/verify.py --phase final
python -B v12/physical/analysis/report.py
```

개발 선택은 다시 고르는 실험이 아니라 저장 SELECTED_PARAMETERS.json과 일치하는지 확인한다. 원래 final은16seed다. reproduction_first는1seed와 전체 새 calibration을 재현하며 n1통계 검정을 생성하지 않는다. 타깃·감사·계측장부는 정책별로 나눠 저장하고 공통난수 공유를 독립표본으로 추가하지 않는다.
