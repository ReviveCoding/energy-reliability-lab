# ENERGY methods v12

다섯 연구 가지의 구현·새 seed 실험·독립 재현 묶음이다. 시작 문서는 REPORT_KO.md이며, 합의명은 PROJECT_NAMES.json, 연구 기본값과 채택 조건은 RESEARCH_DEFAULTS.json에 있다.

PRIMARY_COMPARISONS.csv의46개 비교는 각 프로젝트가 사전에 정한 family별로 보정했다. INTEGRATED_VERIFICATION.json은 원시 예측·비용·통계·정보 시점·소스 보존을 확인한 기록이다. 결과를 본 뒤 final 후보를 바꾸지 않았다.

프로젝트별 REPRODUCE.md를 따라 실행한다. 기존 results에 덮어쓰지 않고 새 출력 디렉터리 또는 별도 복사본을 사용한다. 각 Python 프로세스는 CPU만 사용하며 BLAS/OMP/MKL/NUMEXPR thread1이다.

원본 v1–v11은 보존했다. 새 코드·원자료·모형·실패 및 정정본은 v12 아래에 있다. 전체 archive의 파일 목록과 SHA256은 MANIFEST_SHA256.json, 중복 재현 제외 내역은 PACKAGE_CONTENTS.json에 있다. 파일 미리보기나 시각 렌더를 자동 실행하지 않았다.
