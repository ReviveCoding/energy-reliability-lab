# SignalForge v10 재현 명령

모든 명령은 이 디렉터리에서 CPU 한 thread로 실행한다. v1-v9 의존 파일을 변경하지 않는다. 평가 출력 경로는 기존에 없는 새 경로를 써야 한다.

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
python3 -B verify_signal_v10.py
python3 -B run_signal_v10.py --mode evaluate --output reproduction_new
```

개발 전체를 다시 생성하려면 다음 명령을 사용한다. 최종 정책에 덮어쓰지 않으며 재현된 모델은 별도로 비교한다.

```bash
python3 -B run_signal_v10.py --mode development --output development_replay
```

저장된 개발 사례로 모델을 다시 fitting하는 검증은 다음과 같다. 압축된 경우에만 첫 명령으로 원래 JSON을 복원한다. 검증 후 원본 사례 JSON은 다시 gzip으로 보존할 수 있다. 모델 JSON과 CSV는 압축 여부와 무관하게 그대로 유지한다.

```bash
gzip -dk development/training_cases.json.gz
python3 -B verify_signal_v10.py results
```

`source_lock.json`은 실제 예측·학습·평가·검증 코드, protocol과 inherited 의존성을 개발 전에 잠근다. `policy_lock.json`은 선택 모델과 refit-v9 모델을 최종 평가 전에 잠근다. 보고서용 `generate_report.py`는 사후 표 생성만 수행하며 정책이나 평가 대비를 바꾸지 않는다.

실제로 수행한 최소 재생은 다음 명령이다. 저장된 observable feature 경로에서 모든 정책의 stopping, 요청 수, 서비스 시간, 위험 및 목적함수를 다시 계산하고 원래 결과와 비교한다.2880개 policy trace는 byte 단위로 같았다.6720개 행의 정책 수치를 확인했으며 fixed-supervised의 forecast hash 자체는 다시 구성하지 않았다.

```bash
python3 -B replay_saved.py
```

위 출력 디렉터리 `policy_reproduction`이 이미 있으면 별도 새 작업 복사본에서 실행하거나 기존 검증 산출물을 보존한 뒤 경로를 변경한다. 모델과 primary 분석을 바꾸어서는 안 된다. runtime과 UTC metadata는 실행마다 달라질 수 있으므로 결과 동일성 대상에 넣지 않는다. 재생은 원래 선택 모델을 사용하며 새 모델 선택을 수행하지 않는다.

저장된 개발 사례로 fitting 재생과 저장된 관측 feature에서 최종 정책을 재생하는 별도 프로세스 검증을 확인했다. 개발/최종 관측치 생성 전체와 audit 경계를 두 번 실행했다는 주장은 하지 않는다.
