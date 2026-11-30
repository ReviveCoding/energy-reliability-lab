# MarketForge-QTR-Energy v12 재현

v1-v11와 원본 final 결과를 보존한 별도 작업 사본에서 실행한다. 과학 source/선택값 hash는 protocol_lock.json, 패키지 버전은 RUNTIME.json에 있다. 아래 순서는 최초 실행이며 기존 output을 덮어쓰지 않는다.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B v12/market/run.py --mode development
```

개발 선택을 저장값과 비교한 뒤 run.hashes()를 protocol_lock.json에 고정했다. 그 후 실행:

```bash
python -B v12/market/run.py --mode final
python -B v12/market/run.py --mode reproduce
python -B v12/market/verify.py
python -B v12/market/analysis/report.py
```

기존 디렉터리를 보존하며 추가로 재생할 때는 `--mode reproduce --out <새 경로>`를 쓴다. reproduce는 첫 최종 seed의 두 fold만 다시 학습한다. 과학 코드를 바꾸거나 final에서 strategy를 다시 선택하지 않는다. 새 target data가 아니라 같은 고정 가구의 계산 난수 반복임을 유지한다.
