"""Report-only formatter; never changes protocols, models, or numerical results."""
import json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]

def table(frame):
    def fmt(v):
        if isinstance(v,float):return f'{v:.9g}'
        return str(v).replace('|','/')
    columns=list(frame.columns)
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
        ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])

def market():
    h=ROOT/'v11/market';p=pd.read_csv(h/'results/primary_comparisons.csv');d=pd.read_csv(h/'results/per_seed.csv')
    st=pd.read_csv(h/'results/state_per_seed.csv');sel=json.loads((h/'selected_parameters.json').read_text());ver=json.loads((h/'VERIFICATION.json').read_text())
    costs=[json.loads(x.read_text())['metadata'][sel['selected_variant']] for x in (h/'results/checkpoints').glob('*/metadata.json')]
    findings=dict(project='MarketForge',status='completed',selected_variant=sel['selected_variant'],primary_comparisons=p.to_dict('records'),
      decision=json.loads((h/'results/decision.json').read_text()),verification=ver,
      contribution='Native-MAE residual direction improved; additional input-router contribution not established',
      bank_seconds_mean=sum(c['bank_seconds'] for c in costs)/len(costs),additional_candidate_seconds_mean=sum(c['additional_candidate_seconds'] for c in costs)/len(costs),
      historical_full_gate_preserved=True,reused_targets=True,postfinal_tuning=False)
    (h/'KEY_FINDINGS.json').write_text(json.dumps(findings,indent=2)+'\n')
    text=f'''# MarketForge v11 구현 및 평가

## 판정

개발 단계에서 선택한 median3 잔차 보정과 입력별 혼합 후보는 동결된 기존 전체 gate 기준선 대비 MAE를 1.872879% 줄였다. 새 최종 계산 시드16개에서 모두 개선했으며, 사전 .5% 실용 향상과 fold/state 손해 제한을 통과했다. 해당 자료와 비용 조건 아래 연구 후보를 채택할 수 있다. 실제 서비스에 배포한 결과는 아니다.

개선의 근거는 기존 일곱 방향을 넘어서는 native-MAE 잔차 후보다. 입력별 라우터의 독립적인 추가 이득은 확인되지 않았다. 입력 라우터는 state 상수 혼합보다 평균 .015332% 나빴고 t 검정 Holm p=.164192였다. State 혼합도 global 상수보다 .001213% 나빴다. 최종 결과를 보고 더 좋아 보이는 global arm으로 선택을 바꾸지 않았다.

## 구현과 정보 순서

원래 51,200 neural update, hidden8, 네 checkpoint, ridge 네 penalty, 일곱 방향, selector와 전체 gate를 그대로 실행했다. `legacy_full`은 기존 v10 `legacy_gate`와 독립 재학습에서 정확히 일치했다. 원래 방법의 학습량이나 정보 접근을 약하게 줄여 만든 대조군이 아니다.

새 잔차의 기준은 별도의 `legacy_early`다. 이 기준선은 select 구간까지 fit한 뒤 동결한다. 그 다음의 원래 gate 구간을 45% 잔차 fit, 30% router fit, 25% 최종 축소 gate로 나눈다. 여섯 개10분 값이 겹치는 target horizon에 맞춰 경계마다5origin을 제거한다. 각 residual label은 그보다 먼저 완성된 모델의 예측에서 나온다. 같은 모델을 동결한 chronological holdout이며 매 구간 모델을 다시 맞추는 rolling-refit OOF라고 부르지 않는다.

원래 full legacy의 gate는 전체 구간을 사용하므로 early legacy와 같지 않다. 혼합계수0은 early legacy로 돌아간다. 이를 full legacy로 돌아가는 것이라고 잘못 표시하지 않았으며 둘 다 최종 대조군으로 유지했다.

잔차 target은 실제 전력 단위의 y−early prediction이다. Conditional median을 quantile .5의 작은 histogram gradient boosting으로 학습한다. 개발 후보는 leaf3/64회, leaf7/96회, leaf7/96회와 주간 lag의 세 가지였다. Tetouan 세 zone과 개발 시드2개에서 먼저 비교했고 leaf3/64회가 선택됐다. 주간 lag는 새로운 입력으로 구현해 개발 비교를 마쳤지만 최종 후보에는 들어가지 않았다.

Global, state, input 혼합은 같은 잔차 endpoint를 쓴다. Endpoint는 먼저0이상으로 투영하며 그 이후 convex mixture는 물리 하한을 지킨다. 입력 router는 depth1인 작은 가산 tree 모형이다. 각 행에서 최적 혼합비 r=clip((y−base)/delta,0,1)를 만들고 |delta|와 availability-path 확률을 곱한 가중 median 회귀를 fit한다. 혼합비가[0,1]에 있을 때 실제 MAE와 이 가중 절대손실은 혼합비와 무관한 상수만큼 다르며, 이 항등식을 수치적으로 검증했다. 마지막 gate는 독립 시간 구간에서0/.25/.5/.75/1중 축소율을 고른다. 1.28×block SE는 휴리스틱 점수이며 위험 인증으로 해석하지 않는다.

## 주요 결과

평균은 두 rolling fold를 먼저 시드 안에서 평균한 결과다. 아래 수치의 loss 단위는 다음 한 시간 평균 유효전력 kW의 MAE다.

{table(p[['candidate','reference','candidate_mean','reference_mean','relative_change_percent','ci95_low','ci95_high','p_t_holm','wins','losses','practical_confirmed']])}

{table(d.groupby(['fold','method'],as_index=False).primary_loss.mean())}

최대 fold 상대 손해는 −1.715512%, 최대 fold-state 상대 손해는 −.749075%였다. 모두 이 실험에서 개선한 방향이지만 서로 다른 가구를 반복한 근거는 아니다. Fresh/delayed/unavailable 네 경로의 확률은 .85/.05/.05/.05로 공통이며, 같은 시점의 네 경로를 독립 관측으로 세지 않는다.

## 비용과 반복 단위

기존 neural bank의 학습량은 최종32개 seed/fold에서 각각51,200updates로 유지했다. 측정된 평균 bank 실행 시간은{findings['bank_seconds_mean']:.3f}초, 잔차·router·gate·예측을 포함한 추가 후보 계산 시간은{findings['additional_candidate_seconds_mean']:.3f}초였다. 이 값은 현재 CPU 실행의 소요 시간이며 새 후보가 계산비 없이 생긴 것이라고 주장하지 않는다. 별도 운영 추론 지연 SLA를 측정한 것은 아니다.

UCI의 한 가구2009/2010자료는 v10에서 이미 평가했다. 이 버전에서 새로 만든 것은 계산 시드이며 새로운 독립 가구나 미공개 target holdout이 아니다. 따라서 작은 p값은 고정된 series에 대한 학습 seed 변동 범위의 근거다. 시계열이나 모집단 전체에 대한 일반화 확률로 해석할 수 없다. 두 해를 독립 표본으로 늘려 n32로 계산하지 않았다.

개발 Tetouan의 일부 zone에서는 상대 손해가15.7%까지 있었다. 이 개발의 이질성도 보존했다. 최종 가구에서 좋아졌다는 이유로 개발 실패를 삭제하지 않았다.

## 검증과 문서 정정

원시 예측에서192개 최종 MAE와 상태별 기여를 다시 계산했고,4개 primary contrast의 평균·paired 통계·Holm·실용구간이 일치했다. 첫 최종 시드를 두 fold 모두 별도 프로세스로 재실행해 예측·모델·수치CSV가 일치했다. 독립 검토는 target/native/Y를 대폭 교란해도 최종 선택 예측이 바뀌지 않는지 확인했다. 시간 경계와 path 가중도 일치했다.

상속된 checkpoint의 data.primary_metric에 오래된 standardized_target_MSE 문자열이 남아 있다. 실제 실행은 native MAE이며 재계산으로 확인했다. 원본을 보존하고 `METADATA_ERRATA.json`에 최초 표기와 실제 계산을 함께 기록했다. 실험 소스·선택값·최종 수치를 사후 수정하지 않았다.

## 선행연구와 기여 범위

[Ni 등, AISTATS2024](https://proceedings.mlr.press/v238/ni24a.html)은 여러 선형 expert를 router가 혼합하는 접근을 제시했다. 따라서 입력별 혼합 자체를 새 발명으로 주장하지 않는다. 여기의 구현상 차이는 기존 strong legacy를 유지한 상태에서 실제 MAE에 맞춘 잔차 방향을 시간 순서에 맞게 학습하고, 같은 endpoint로 상수/state/input 혼합을 비교한 데 있다. 결과가 지지한 부분과 지지하지 않은 부분을 분리했다.

[scikit-learn 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)의 quantile histogram boosting을 사용했다. 실행 버전은1.8.0이다. 표준 학습기 자체의 참신성을 주장하지 않는다. 개발 선택의 과적합 문제는 [Cawley와 Talbot2010](https://www.jmlr.org/papers/v11/cawley10a.html)의 구분에 따라 개발/최종 분리와 실패 후보 보존으로 다뤘으며, 자료를 여러 버전에서 재사용한 한계까지 없어진 것은 아니다.

수치 근거: results/per_seed.csv, state_per_seed.csv, gates.csv, checkpoints의 predictions.npz와metadata.json, primary_comparisons.csv. 검증 근거: VERIFICATION.json, INDEPENDENT_REVIEW.json. 실행 방법: REPRODUCE.md.
'''
    (h/'REPORT_KO.md').write_text(text)
    (h/'REPRODUCE.md').write_text('''# MarketForge v11 재현

energy_method_lab 디렉터리에서 Python3.12.14, NumPy2.3.5, SciPy1.17.0, pandas2.2.3, scikit-learn1.8.0을 사용한다. 각 실행은 CPU와 BLAS/OMP/MKL/NUMEXPR thread1만 사용한다.

사전 계약 검사는 `python3 -B v11/market/test_contracts.py`다. 첫 최종시드와 두 fold를 다시 실행하려면 `python3 -B v11/market/run.py --mode reproduce --workers 2`를 실행한다. reproduce 디렉터리가 이미 있다면 `--out`에 새 절대경로를 지정한다. 기존 결과를 덮어쓰지 않는다.

전체 최종 평가 재실행은 `python3 -B v11/market/run.py --mode final --workers 2 --out /absolute/new-market-results`다. 원래 source/protocol_lock과selected_parameters를 유지한다. 개발부터다시 선택하려면 원본 전체를 별도 사본에 두고 development를 새디렉터리에서 실행해야 하며, 결과에 따라현재선택파일을 바꾸어 같은 final을 다시 주장하지 않는다.

Market/Twin 원시 재계산은 `python3 -B v11/integration/verify_market_twin.py`다. 이 검사는각 프로젝트의 reproduce디렉터리도 확인하므로 해당재현을 먼저실행한다. 저장된실제실행 증거는 VERIFICATION.json과INDEPENDENT_REVIEW.json이다.
''')

def twin():
    h=ROOT/'v11/twinresolve';p=pd.read_csv(h/'results/primary_comparisons.csv');d=pd.read_csv(h/'results/per_seed.csv');ph=pd.read_csv(h/'results/phase_per_seed.csv')
    summary=d.groupby(['track','method'],as_index=False)[['mean_interval_score','coverage','coverage_error_abs','mean_width','lower_tail_penalty','upper_tail_penalty']].mean()
    sel=json.loads((h/'selected_parameters.json').read_text());ver=json.loads((h/'VERIFICATION.json').read_text())
    findings=dict(project='TwinResolve',status='completed',selected_parameters=sel,primary_comparisons=p.to_dict('records'),aggregate=summary.to_dict('records'),
      decision=json.loads((h/'results/decision.json').read_text()),verification=ver,retain='latent_direct',optimizer_unique_fits=7040,
      calibration_design_improved_but_performance_not_promoted=True,postfinal_tuning=False,conditional_vs_global_confounded_by_penalty=True)
    (h/'KEY_FINDINGS.json').write_text(json.dumps(findings,indent=2)+'\n')
    text=f'''# TwinResolve v11 구현 및 평가

## 판정

실제 발행한 예측을 보존하고 정답이24시간 뒤 도착한 후에만 보정하는 새 구현을 완료했다. 그러나 개발에서 선택한 global 보정은 최종 외부 구간에서 latent-direct보다 interval score가2.607445% 나빴으며16개 release seed 모두 악화했다. 기준선은 latent-direct로 유지한다. 조건부·강한 축소 패키지도 평균2.241007로 latent-direct2.222629보다 나쁘다. 개발 선택을 최종 결과로 뒤집거나 보정계수를 다시 맞추지 않았다.

## 유지한 부분과 바꾼 부분

기존 latent Gaussian 상태공간 likelihood와 관측잡음R, provisional release2/8시간 동화, final24시간 도착 및 mature bias adaptation을 유지했다. Direct lower-truncated Gaussian quantile도 원래대로다. 개선 후보는 그 이후의 두 endpoint만 작게 보정한다.

각 실제 issue에서 base q.1/q.9, predictive scale, 그 시점에 알려진 feature를 보관한다. 과거 label은 issue24 이상이고 issue+24≤현재시각일 때만 사용한다. 처음24개 gap 예측은 내부 초기화일 뿐 실제발행이 아니므로 보정 이력에 넣지 않는다. 사용 가능한 정답64개가 쌓이기 전에는 offset0으로 기존 예측을 그대로 쓴다. 이후 최근256개에서24clock마다 다시 fit한다.

목적은 실제 전력단위의 두 pinball loss 평균에 offset ridge penalty를 더한 것이다. Penalty는 역사 calibration의 native 표준편차에 개발 선택율을 곱한다. Global은 endpoint별 절편만, conditional은 절편과 두 feature를 쓴다. Feature는 과거 scale에 대한 현재 predictive scale의 로그비, 현재 도착해 있는 lag2 release innovation이다. Slope penalty는 절편의10배이고 offset은±.6predictive-sd 안으로 제한한다.

각 history row에서 원단위 endpoint를 먼저 만들고, 물리 하한0 및 endpoint 순서 투영을 수행한 뒤 pinball을 계산한다. 현재 예측에도 같은 투영을 쓴다. L-BFGS-B의 조각별 analytic gradient를 사용하며 매 fit에서 exactzero와 직전 계수도 비교한다. 선택된 과거 penalized objective는 zero보다 커지지 않는다. 이것은 미래 손실이나 전역 최적성의 보장이 아니다.

α=.2 interval score는 두 pinball loss 합의10배다. 이 항등식과 native 단위를1000배 바꿀 때 손실·penalty·gradient가 함께1000배 바뀌는 성질을 검증했다. 현재 방식은 단순 표준화오차 분위수의 이름만 바꾼 구현이 아니다. 각 issue의 scale이 loss에 들어가고, shrinkage와 feature 및 실제 projection이 최적화 안에 있다. 기존 empirical calibration과 같은 issue 이력만 쓰는 empirical 대조군도 별도로 유지했다.

## 개발 선택과 최종 설계

새 개발 seed4개에서 controlled rho0/.8/.95와 Tetouan3zone, 두 release 시나리오를 평가했다. Global penalty율 .02/.1/.5, conditional .1/.5, exactzero를 비교했다. Track별 동일 가중의 direct 대비 score 비와 first120 guard로 global.02를 선택했다. Global.02의 개발 objective는 .976142였고 conditional.1은 .982219였다.

조건부 모델과 global 모델을 최종 비교할 때는 penalty도 .1 대 .02로 다르다. 따라서 조건부 모델이 global보다 나은 결과를 feature 자체의 효과라고 분리해 말할 수 없다. 같은 penalty의 비교는 개발 자료 안에만 있다.

완전 관측 자료에서 처음 fit하는 clock은111이다. 첫 scored origin24부터87개는 설계상 보정0이다. First120 guard에는 그87개가 들어가므로 보정을 켠 직후의 성능만120개 관측한 것으로 해석하지 않는다.

## 주요 비교

{table(p[['scope','candidate','reference','candidate_mean','reference_mean','relative_change_percent','p_t_holm','wins','losses','practical_confirmed']])}

`latent_selected`와 `latent_pinball_global`은 선택된 같은 fit의 alias다. 중복 성공이나 독립 실험 두 개로 세지 않는다. Controlled에서는 선택 보정이+.198230%였고 통계적 이득이 없었다. External에서는+2.607445%로 악화했다. Matched-issued empirical2.359339보다 새 보정2.280583이 좋아진 사실은 강한 direct2.222629를 이겼다는 뜻이 아니다.

## 왜 coverage가 좋아져도 최종 score는 나빠졌는가

{table(summary)}

외부 구간의 평균 절대 coverage 오차는 direct .025558에서 selected .008184로 작아졌다. 그러나 width가1.423557에서1.465296으로 증가했다. 하단 miss penalty는.324688에서.252361로 줄었지만 상단 miss penalty는.474384에서.562926으로 커졌다. 폭 증가 .041739와 상단 penalty 증가 .088542가 하단 penalty 감소 .072328을 넘어서 total score가 .057954 커졌다. 수치는 각 조건을동일 가중으로 평균한 분해이며 실제 원시 예측에서 합을 다시 확인했다.

{table(ph[(ph.track=='external')&ph.method.isin(['latent_direct','latent_selected','latent_pinball_conditional'])].groupby(['phase','method'],as_index=False).mean_interval_score.mean())}

First24는 모든 새 후보가 direct와 같다. First120 평균에서는 선택 후보가 좋아졌지만 firsthalf와 secondhalf에서는 악화했다. 실패가 오직 첫 냉시작 몇 개에서만 생겼다는 설명은 맞지 않는다. 과거 window의 empirical objective 개선과 이후의 proper score 개선 사이에 여전히 전이 문제가 남아 있다. 현재 결과만으로 한 원인을 인과적으로 확정하지 않는다.

## 데이터와 통계 범위

최종 controlled는 새16개 시드다. 외부는 v10의 한 가구 winter/summer 두 구간, 관측 가능한1197개 target과 동일 base model을 다시 사용하고 release noise16개를 새로 생성했다. Two seasons를 독립 가구처럼 세지 않았고 조건과 시나리오는 seed 안에서 먼저 평균했다. 외부 p값과구간은 이 고정 target/base model에 조건부다. 새 운영 전력 release archive를 검증한 것이 아니다.

각 track에서 사전4contrast에 Holm을 적용했다. .5% practical contrast의 동시95% 구간도 따로 계산했다. Selected/global의 중복은 사전 family 안에남겨 보수적으로 계산했으며 좋은 결과만고르기위해사후제거하지않았다. 새 절차에formal coverage, exchangeability, delayed regret 정리를 붙이지 않는다.

## 검증과 초기 표기 보존

사전10검사, 원시 예측 지표17,920건과 독립 통계128항목 재계산을 통과했다. 첫 최종seed의 원자료·endpoint·CSV를 별도 프로세스로 생성해 정확히 일치했다. 독립 검토는 support 투영·endpoint crossing·clipping 활성영역에서 analytic gradient 최대절대오차5.21e−10을 확인했다. 미도착 release 교란과 미성숙 final target 교란도 과거 예측을 바꾸지 않았다.

Optimizer CSV는10,560행이지만 selected/global alias 중복을 제외하면 실제 고유 fit은7,040개다. 실패 상태는0이며 모든 row에서 실제 issue24이상, label maturity, zero objective 비교를 확인했다. 기록 행을 독립 fit수로부풀리지않는다.

잠긴 protocol에 v10의 과거 seeds와 write scope등 비활성 설명필드가 상속돼 있다. 실제 run.py는 final_seeds85103+137i와v11경로를 사용했다. 최초파일은보존하고 `PROTOCOL_ERRATA.json`에 실제필드와효력이없는상속필드를 명시했다. 소스·선택모형·최종수치 변경은 없다.

## 선행연구와 이번 기여

[Gneiting와 Raftery2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf)은 확률·분위수·구간 예측의 proper scoring rule을 다룬다. Interval score 자체를 새 지표로 주장하지 않는다. [Areces 등, ICML2025](https://proceedings.mlr.press/v267/areces25a.html)은 과거 정보를 쓰는 온라인 분위수 최적화와 조건별 coverage 결과를 제시한다. 우리 지연24, 모의 release, shrinkage, projection을 포함한 방법에 그 정리가 자동 적용되는 것은 아니다.

이번 구현의 검증 가능한 기여는 실제 issue와 calibration history의 일치를강제하고, proper loss와단위·정보 도착·물리 하한을 같은 실행에맞추며, 강한대조군을남긴 것이다. 이것이 외부성능 향상으로 이어지지 않았다는 점도 결과의일부다.

근거 파일: results/per_seed.csv, phase_per_seed.csv, optimizer.csv, primary_comparisons.csv와seed별npz. 검증: VERIFICATION.json, INDEPENDENT_REVIEW.json. 실행 방법: REPRODUCE.md.
'''
    (h/'REPORT_KO.md').write_text(text)
    (h/'REPRODUCE.md').write_text('''# TwinResolve v11 재현

energy_method_lab에서 Python3.12.14, NumPy2.3.5, SciPy1.17.0, pandas2.2.3, scikit-learn1.8.0을 사용한다. CPU thread1이며 원래v1–v10코드를 수정하지 않는다.

사전검사: `python3 -B v11/twinresolve/test_contracts.py`.

첫 최종seed재현: `python3 -B v11/twinresolve/run.py --mode reproduce --workers 1`. reproduce디렉터리가있으면`--out`에새절대경로를지정한다. 전체final: `python3 -B v11/twinresolve/run.py --mode final --workers 2 --out /absolute/new-twin-results`. 원래source/protocol/selectedparameters를바꾸지않는다.

원시 예측·통계재계산: `python3 -B v11/integration/verify_market_twin.py`. 이명령은Market의재현도있을때전체검증한다. 기존완료검증은VERIFICATION.json과INDEPENDENT_REVIEW.json에있다. 과거상속필드의정정은PROTOCOL_ERRATA.json에있으며원래잠긴protocol을대체한실험설정이아니다.
''')
if __name__=='__main__':market();twin();print('Wrote MarketForge and TwinResolve reports and findings.')
