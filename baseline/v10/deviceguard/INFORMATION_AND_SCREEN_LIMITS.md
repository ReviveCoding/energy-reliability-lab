# 정보 접근, 실행 순서, 선별값의 한계

최종 실험의`study_seed`는 비교 정책의 잠재 결과를 같은 생성기에서 평가하기 위해 모든 감사 cohort를 생성한다. 따라서 실험 실행 자체에서 source screen이 물리적 수집을 막았다고 주장하지 않는다. screen을 거절한 정책 분기는 비용0,관측사용0,무구매로 평가하며 evidence=None를 주어도 해당 결정을 재현한다.

별도`operational_adapter.py`는 같은 잠긴 source_screen을 호출한 뒤, 통과할 때만 유료 수집·label성숙 callback을 호출하고 evidence를 계산한다. 거절시 callback0회, 통과시1회, 성숙전 label거절, 잠긴 최종후보와 선택동일성을 검사한다. 이 어댑터를 실제 서비스에 연결하거나 배포한 것은 아니다. 이는 실행순서 보완이며 final 정책·설정·성능 결과를 바꾸지 않는다.

source screen은 fast source만 남기지만 state0도 허용한다. 후속 감사 정책은 state0을 차단하므로 선별값은 후속 정책의 정확한 예상 net gain이 아니라 더 넓은 행동집합의 낙관적 source-model surrogate이다. 통과만으로 실제 비용순이득을 보장하지 않는다.

최종 mean gate는 감사에서 관측한 gain/score ratio의 부호만 사용한다. Score의 크기를 재보정하지 않으며 가격은 source screen, 기존 구매규칙, 최종J에 반영된다. 따라서 gross MSEgain 허용판정은 비용순이득 인증이 아니다. SE gate도 확률적 위험 인증이 아니다.

감사 이후 변화 조건은 현재 고정 정책이 이후의 새 정답을 받아 재검출하지 않고 보장도 제공하지 않음을 보여준다. 서로 다른 법칙이 모든 batch metadata에 같은 분포를 준다는 증명은 없으므로 모든 검출기의 정보론적 불가능성을 주장하지 않는다.

각 실제 선택의 절대 cutoff는deployment_launch_clock+배치상대cutoff로 계산한다. 구매한 감사 label은 이 시각 전에 성숙하며 query arrival≤deadline<target을 모든 선택 위치에서 검사한다. 대기시간과 성숙 시각은 기록하지만 대기의 기회비용은J에 포함하지 않는다.
