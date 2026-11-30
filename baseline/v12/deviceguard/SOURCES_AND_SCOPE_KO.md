# DeviceGuard-Sense v12 출처와 범위

## 구현 계보

이번 분기는 ENERGY 연구 패키지의 v10/v11 DeviceGuard를 확장한다. IEEE-CIS 사기탐지 프로젝트의 원래 코드나 자료를 직접 개선했다는 의미가 아니다. 기존 버전은 수정하지 않고 v12/deviceguard에 새 코드와 산출물을 둔다.

v10/deviceguard/methods.py의 audit_evidence, source_screen, fast_actions를 그대로 사용한다. v11/deviceguard/methods.py의 AuditCollector, 실제 paired gain 회귀, MaturedMonitor와 최종 선택 정책을 읽기 전용으로 가져온다. 조건부 모형과 감시가 v10의 최초 state 거부를 다시 열 수 없게 한 제약, 원래 가격 기준과 순위 보존, 유효 잔여 horizon에 따른 감시 중단이 v12의 변경이다.

paired gain 항등식, state gate, ridge 회귀, 정보 성숙 이전의 관측 배제는 각각 새로운 수학적 발명으로 주장하지 않는다. 이번 기여 후보는 기존 정책의 관측된 실패를 겨냥해 이 요소를 제한적으로 결합하고, 비용을 포함한 대조와 분리 실험으로 효과를 확인하는 데 있다. 선행연구 대비 최초성, 특허성 또는 안전성 정리는 검증하지 않았다.

## null 정정의 외부 근거

[pandas 공식 IO 문서](https://pandas.pydata.org/docs/user_guide/io.html)는 기본 결측값 문자열 목록에 null을 포함하며, keep_default_na=False와 na_values=[''] 조합으로 빈 필드만 결측 처리하는 방법을 설명한다. [read_csv API 문서](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html)는 keep_default_na와 na_values의 결합 규칙을 정의한다. 문서 확인일은 2026-11-27이다. 설치된 라이브러리 버전은 ENVIRONMENT.json에 별도로 기록한다.

수정의 실제 근거는 외부 문서만이 아니다. 최초 v11 원시 CSV와 기존 집계를 직접 비교했고, 누락된 null160집계셀과240CV셀을 복원했다. 단위 시험은 문자 null의 보존과 빈 필드의 결측 처리를 함께 확인한다. final 결과는 사전 지정 seed를 포함한 전체 Cartesian 조합과 중복 여부를 검증한다.

## 자료와 비교 계약

새 실험은 사전에 지정한 새로운 합성 RNG seed다. 새로운 실제 주택, 센서 공급자, 관측 기간을 확보한 결과가 아니다. 실제 전력 자료에 대한 외부 일반화를 주장하지 않는다. 전체 batch metadata가 사전에 알려지며, 센서 query와 target label에만 구매·도착·성숙 제약을 적용하는 기존 counterfactual 계약을 유지한다.

모든 정책의 초기 audit 비용은 배포 한 번당 한 번만 넣는다. 배포 query와 monitoring query가 같으면 추가 query 비용을 중복 청구하지 않는다. 같은 household/window/case의 target label도 한 번만 청구한다. 모든 가격·예산 조합의 monitoring 구매 행을 저장하고 원시 ledger로 검증한다.

state/base-score의 고정 거부는 배포 구매에 적용된다. 최초 거부 state에서는 monitor도 구매하지 않지만, 승인 state의 monitor는 현재 case의 base_score가 가격 이하더라도 후속 판단을 위한 정보를 구매할 수 있다. horizon 필터는 마지막 잠재 eligible 배포 결정 전 label 성숙 조건만 검사한다. 정보의 실제 사용, 정책 채택, gain 또는 위험 감소를 보장하지 않는다.

## 해석의 한계

audit와 monitoring target label에는 완전한 DP 메커니즘을 적용하지 않는다. 원래 고정 학습 cohort의 nominal DP accounting을 전체 파이프라인 보장으로 확대하지 않는다. unbounded squared loss에 대한 위험 인증, 적응적 중단의 통계적 안전성, 최적 EVSI 또는 최적 knapsack을 주장하지 않는다.

launch delay는 기록하되, 지연 때문에 잃는 서비스 가치나 기회비용은 J에 넣지 않는다. 가격은 실험 비용 단위이고 실제 통화가 아니다. source screen에서 거부한 정책이 비용이나 관측 기반 결정을 사용하지 않는 것은 확인하지만, 시뮬레이터의 공통 관측 bank가 실제 서비스 callback 요청과 동일하게 구현됐다는 주장은 하지 않는다.
