# DeviceGuard v11 독립 정보·비용 검토

최종 소스와 실험 결과를 수정하지 않았다. 명시된 counterfactual batch 계약 아래에서 구매·성숙·비용 경계를 확인했으며, 엄격한 온라인 meter 서비스로 확대할 수 없다.

## 기존 정보 계약과 초기 우려의 해소

monitor_policy는 현재 tick에서 모든 남은 case의 metadata score를 예산 배분에 사용한다. 처음에는 각 cutoff에 metadata가 새로 도착하는 strict-online 계약과 충돌할 가능성을 지적했다. 이후 v8/v9/v10과 이미 잠긴 v11의 study.counterfactual_scope가 모두 전체 batch metadata의 선공개를 명시함을 직접 확인했다. 따라서 새로 허용 범위를 바꾼 것이 아니며, 그 기존 조건에서 현재 계산을 평가한다. 미래 case의 old reading 등 metadata까지 이미 알려진 조건이고, 실시간 meter forecasting 성능의 증거로 제시하면 안 된다.

## 실제 query reading과 target의 정보 경계

MaturedMonitor.request는 요청 position의 reading만 사용하고, target residual은 pending 구매 라벨이 target+2를 지나 현재 clock보다 먼저 성숙한 경우에 settle에서만 만든다. 미구매 reading과 미구매 label을 NaN으로 바꾼 통제 시험에서 모든 구매 결정·model update hash·비용이 불변이었다. 미래 case의 reading과 target만 크게 바꿔도 해당 label 성숙 전의 구매 결정은 불변이었다. 테스트는 추가 성능 시드가 아니다.

## 비용과 시점의 독립 재계산

7,680행의 upfront·deployment·monitor 추가 query·monitor label 비용 합, J, 전체 cap을 재계산했다. 모든 audit receipt의 query 수와 household/window/case 단위 중복 제거 label 수를 원시 구매 행에서 다시 세었다. 적응형 다음 batch는 이전 batch의 모든 label 성숙 후 새 household에 구매한다.

주요 budget.5/price.02에 저장된 모든 monitor query에서 같은 deployment query 공유는 한 번만 지불하며, monitor 전용 query만 추가 비용이 된다. 라벨은 같은 household/window/case에서 한 번만 지불한다. 아직 성숙하지 않은 label도 비용에는 포함되며 residual과 model update에는 들어가지 않는다. monitor update의 latest_label<clock과 마지막 stream 누적 비용이 정책 결과와 일치했다.

다른 budget/price의 monitor 개별 구매 ID는 저장되지 않아 그 영역은 집계 산술과 실행 코드 검사 범위다. 모든 조건의 개별 monitor 구매 ledger를 독립 재구성했다고 과장하지 않는다.

## 제한과 결과 판단

study_seed는 benchmark의 공통 counterfactual audit bank를 미리 계산한다. screen에서 거부된 정책은 그 관측을 사용한 의사결정이나 비용을 가지지 않지만, 실제 callback 서비스가 거부 시 관측 자체를 생성하지 않는 운영 구현을 입증한 것은 아니다.

trigger monitor는 과거 tick에서 줄인 query 수까지 남은 worst-case reserve에 계속 포함한다. cap에는 보수적이지만 절감 비용을 deployment에 모두 되돌리지 않는다. 이는 최종 선택된 periodic monitor에는 적용되지 않는 trigger arm의 성능 해석상 한계다. 최종 자료를 보고 해당 로직을 다시 맞추지 않았다.

선택 후보는 잠긴 승격 기준을 통과하지 못했다. source-score prior와 ridge, 예상 정보가치 배분, sandwich SE는 경험적 설계이며 shift-robust 가치 보장이나 전체 DP 보장을 주지 않는다. 초기 audit 때문에 생기는 launch 지연은 기록하지만 J에 기회비용을 포함하지 않는다. 이 검토가 그 한계를 해소한 것으로 표시하지 않는다.
