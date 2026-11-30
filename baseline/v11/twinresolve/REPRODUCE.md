# TwinResolve v11 재현

energy_method_lab에서 Python3.12.14, NumPy2.3.5, SciPy1.17.0, pandas2.2.3, scikit-learn1.8.0을 사용한다. CPU thread1이며 원래v1–v10코드를 수정하지 않는다.

사전검사: `python3 -B v11/twinresolve/test_contracts.py`.

첫 최종seed재현: `python3 -B v11/twinresolve/run.py --mode reproduce --workers 1`. reproduce디렉터리가있으면`--out`에새절대경로를지정한다. 전체final: `python3 -B v11/twinresolve/run.py --mode final --workers 2 --out /absolute/new-twin-results`. 원래source/protocol/selectedparameters를바꾸지않는다.

원시 예측·통계재계산: `python3 -B v11/integration/verify_market_twin.py`. 이명령은Market의재현도있을때전체검증한다. 기존완료검증은VERIFICATION.json과INDEPENDENT_REVIEW.json에있다. 과거상속필드의정정은PROTOCOL_ERRATA.json에있으며원래잠긴protocol을대체한실험설정이아니다.
