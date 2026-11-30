# MarketForge v11 재현

energy_method_lab 디렉터리에서 Python3.12.14, NumPy2.3.5, SciPy1.17.0, pandas2.2.3, scikit-learn1.8.0을 사용한다. 각 실행은 CPU와 BLAS/OMP/MKL/NUMEXPR thread1만 사용한다.

사전 계약 검사는 `python3 -B v11/market/test_contracts.py`다. 첫 최종시드와 두 fold를 다시 실행하려면 `python3 -B v11/market/run.py --mode reproduce --workers 2`를 실행한다. reproduce 디렉터리가 이미 있다면 `--out`에 새 절대경로를 지정한다. 기존 결과를 덮어쓰지 않는다.

전체 최종 평가 재실행은 `python3 -B v11/market/run.py --mode final --workers 2 --out /absolute/new-market-results`다. 원래 source/protocol_lock과selected_parameters를 유지한다. 개발부터다시 선택하려면 원본 전체를 별도 사본에 두고 development를 새디렉터리에서 실행해야 하며, 결과에 따라현재선택파일을 바꾸어 같은 final을 다시 주장하지 않는다.

Market/Twin 원시 재계산은 `python3 -B v11/integration/verify_market_twin.py`다. 이 검사는각 프로젝트의 reproduce디렉터리도 확인하므로 해당재현을 먼저실행한다. 저장된실제실행 증거는 VERIFICATION.json과INDEPENDENT_REVIEW.json이다.
