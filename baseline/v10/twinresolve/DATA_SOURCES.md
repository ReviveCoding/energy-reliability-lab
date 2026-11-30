# 데이터와 선행 자료

## 최종 실제 정답 자료

Hebrail, G. and Berard, A. (2006). Individual Household Electric Power Consumption. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C58K54 . CC BY 4.0.

공식 설명: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

다운로드: https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip

공유 원본 ZIP의 SHA256은 9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff이다. 원본은 v10/market/external_data/household_power_original.zip에 한 번만 저장되어 있다.

공식 원자료는 프랑스 Sceaux의 한 가구에서 2006년12월부터 2010년11월까지 수집한 2,075,259개의 분별 기록이다. Global_active_power의 단위는 kW다. 본 실험은 이 열의 완전한 60개 분별 기록을 한 시간 평균으로 집계하고, 다른 센서 및 기상은 사용하지 않았다. 결측이 포함된 시간은 정답으로 평가하지 않는다. 원자료는 실제 관측이지만 2/8시간 provisional release와 24시간 final arrival 계약은 실험에서 모사했다.

## 개발 자료

Salam, A. and El Hibaoui, A. Power Consumption of Tetouan City. UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5B034 . CC BY 4.0.

공식 설명: https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city

CSV SHA256: ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40. 파일은 v9/external_data/tetouan_power_consumption.csv이다. 프로젝트의 과거 실험 노출을 고려해 이 자료는 개발용으로만 사용했다. 공식 변수 표에 target 단위가 명확히 기재되지 않아 kWh나 kW를 임의로 붙이지 않았다.

## 평가와 비교 방법의 1차 문헌

Gneiting, T. and Raftery, A. E. (2007). Strictly Proper Scoring Rules, Prediction, and Estimation. Journal of the American Statistical Association 102(477), 359–378. DOI: https://doi.org/10.1198/016214506000001437 . 저자 공개본: https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf

Flaspohler, G. E. et al. (2021). Online Learning with Optimism and Delay. ICML, PMLR139, 3363–3373. https://proceedings.mlr.press/v139/flaspohler21a.html

AR1, Gaussian filtering, convex interval-score 최소화, 경험 분위수는 기존 방법이다. 이 구현은 동일 정보 계약에서 조합의 효과를 분해하고 확인하는 실험이며, 새 coverage 또는 regret 정리를 주장하지 않는다.
