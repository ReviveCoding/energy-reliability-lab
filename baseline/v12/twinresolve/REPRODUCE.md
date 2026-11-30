# TwinResolve-Interval v12 재현

프로젝트 루트 energy_method_lab에서 실행한다. Python3, NumPy, SciPy, pandas가 필요하다. 각 스크립트는 BLAS/OMP/MKL/NUMEXPR thread를1로 고정한다. 아래 실행은 frozen source와 prepared target을 사용하며 기존 results를 덮어쓰지 않는다.

## 첫 최종 seed 재현

배포 ZIP에서는 확인이 끝난 중복 reproduce 산출물만 제외한다. 이미 reproduce 디렉터리가 있으면 새로운 --out 경로를 지정한다.

```bash
python3 -B v12/twinresolve/test_contracts.py
python3 -B v12/twinresolve/run.py --mode reproduce
python3 -B v12/twinresolve/verify.py
```

verify.py는 기존 전체 results의 원시 예측·통계·정보 clock과 기본 reproduce 경로의 첫 seed를 확인한다. 과학적 계산을 바꾼 뒤 기존 source lock을 제거하여 검사를 통과시키는 용도로 사용하지 않는다.

## 전체 최종16 seed 재계산

```bash
python3 -B v12/twinresolve/run.py --mode final --out v12/twinresolve/recomputed_final
```

새 디렉터리에만 쓴다. 기존 results와 동일 설정·선택값을 사용한다. 새로운 후보를 선택하지 않는다.

## 개발 선택의 전체 재실행

원본 산출물이 보존된 별도 복사본에서만 development, selected_parameters.json, protocol_lock.json, results, reproduce를 다른 이름으로 옮긴 뒤 아래 순서로 실행한다. 기존 파일을 덮어쓸 필요는 없다.

```bash
python3 -B v12/twinresolve/test_contracts.py
python3 -B v12/twinresolve/run.py --mode development
python3 -B v12/twinresolve/run.py --mode lock
python3 -B v12/twinresolve/run.py --mode final
python3 -B v12/twinresolve/run.py --mode reproduce
python3 -B v12/twinresolve/verify.py
python3 -B v12/twinresolve/build_report.py
```

개발 seed4개와 최종16개는 protocol.json에 명시돼 있다. 추가적인 모델 선택이나 final 기반 threshold 조정은 포함하지 않는다. 과거 가구 target 재사용에 대한 한계는 REPORT_KO.md에 있다.
