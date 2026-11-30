"""Assemble reports and preserve all original scientific result tables."""
import json,re,platform,hashlib
from pathlib import Path
import numpy as np,pandas as pd,scipy,sklearn
from build_root_reports import table
ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'v11'
NAMES={'deviceguard':'DeviceGuard','market':'MarketForge','signal':'SignalForge','physical':'PhysicalTwin','twinresolve':'TwinResolve'}
def read(path):return json.loads(path.read_text())
def harmonize():
    frames=[]
    for folder,name in NAMES.items():
        p=pd.read_csv(HERE/folder/'results/primary_comparisons.csv')
        if folder=='deviceguard':
            cfg=read(HERE/folder/'protocol.json')['v11'];candidate=cfg['selected_candidate'];pairs=[]
            for _,r in p.iterrows():
                if r.family=='noquery_control':pairs.append((candidate,'none'))
                else:pairs.append(tuple(r.comparison.split('_vs_',1)))
            p['candidate']=[a for a,b in pairs];p['reference']=[b for a,b in pairs]
            p=p.rename(columns={'comparison':'contrast_id','n_units':'n_pairs','delta_mean':'difference','relative_percent':'relative_change_percent','ci_low':'ci95_low','ci_high':'ci95_high','p_holm':'p_t_holm'})
            p['metric']='standardized_MSE_plus_simulated_acquisition_price';p['practical_rule']='promotion uses mean -.5%, stable harm<=1%, shifted noquery harm<=.5%; not a CI-based equivalence claim'
        elif folder=='signal':
            p=p.rename(columns={'delay':'label_delay','relative_percent':'relative_change_percent','ci95_pointwise_low':'ci95_low','ci95_pointwise_high':'ci95_high','p_unadjusted':'p_t','sign_p':'p_sign','p_holm':'p_t_holm','sign_p_holm':'p_sign_holm','practical_mean_improvement':'practical_confirmed'})
            p['scope']='cap512_delay0';p['practical_rule']='mean absolute J difference<=-.01; separate Holm4 significance'
        elif folder=='physical':
            p=p.rename(columns={'id':'contrast_id'});p['scope']=p.family;p['practical_rule']='1% improvement with one-sided family-Bonferroni95 upper<0 and Holm t<.05'
        else:
            p['metric']='native_MAE_kW' if folder=='market' else 'interval_score_alpha0.2_native_units'
            p['practical_rule']='.5% improvement with two-sided family-Bonferroni95 upper<0; deployment additionally requires stated gates'
        p['project']=name;p['source_file']=f'{folder}/results/primary_comparisons.csv'
        if 'contrast_id' not in p:p['contrast_id']=p.candidate+'_vs_'+p.reference+'__'+p.scope
        p['family']=name+':'+p.family
        frames.append(p)
    combined=pd.concat(frames,ignore_index=True)
    cols=['project','contrast_id','scope','family','candidate','reference','metric','n_pairs','candidate_mean','reference_mean','difference','relative_change_percent','ci95_low','ci95_high','p_t','p_sign','p_t_holm','p_sign_holm','wins','ties','losses','practical_rule','practical_confirmed','source_file']
    extra=[c for c in combined.columns if c not in cols]
    combined[cols+extra].to_csv(HERE/'PRIMARY_COMPARISONS.csv',index=False)
    assert len(combined)==32 and set(combined.n_pairs)=={16}
    return combined
def verification():
    mv=read(HERE/'integration/market_twin_verification.json');ov=read(HERE/'integration/other_projects_verification.json')
    result=dict(status='complete',all_independent_recalculations_passed=all(v['passed'] for v in (mv|ov).values()),primary_contrasts=32,
      independent_statistic_checks=sum(v['independent_statistic_checks'] for v in (mv|ov).values()),
      preservation=read(HERE/'integration/PRESERVATION_VERIFICATION.json'),integration=mv|ov,
      project_verification={n:read(HERE/n/'VERIFICATION.json') for n in NAMES},
      independent_reviews={n:read(HERE/n/'INDEPENDENT_REVIEW.json') for n in ['deviceguard','market','twinresolve']},
      physical_full_replay=read(HERE/'physical/FULL_REPLAY_VERIFICATION.json'),device_full_first_seed_replay=read(HERE/'deviceguard/REPLAY_VERIFICATION.json'),
      no_final_result_retuning=True,no_external_deployment=True,cpu_only=True,threads_per_process=1,
      environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,scikit_learn=sklearn.__version__),
      interpretation=['Repeated conditions are aggregated within seed','External household targets reused from v10','Physical fixed-menu MSE certificate is not continuous MAE/hardware guarantee','Device metadata entire batch predeclared known','Signal risk certification does not certify total cost','Twin selected/global are aliases,7040unique fits'],
      file_preview_generated=False)
    (HERE/'INTEGRATED_VERIFICATION.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');return result
def main_report(comp,ver):
    common='''# ENERGY 프로젝트 v11 개선 구현·실험·검증 보고서

작성일: 2026-11-27, America/New_York 기준.

## 1. 완료한 일과 채택 판단

DeviceGuard, MarketForge, SignalForge, PhysicalTwin, TwinResolve의 개선안을 모두 구현하고, 개발 선택과 최종 평가를 분리해 실행했다. 각 프로젝트에서 새 최종 시드16개를 사용했다. 기존 코드와 결과를 보존했고, 새로운 후보가 강한 기존 방법을 이기는지 다시 확인했다.

성능 개선을 확인해 조건부 채택할 수 있는 변경은 MarketForge의 native-MAE 잔차 후보와 PhysicalTwin의 두 감사 예산 배분이다. DeviceGuard·SignalForge·TwinResolve의 새 전체 패키지는 강한 기준선을 넘지 못했으므로 기본값을 바꾸지 않는다. 일부 구성요소의 작은 개선을 전체 패키지의 우월성으로 확대하지 않았다.

| 프로젝트·조건 | 이번 후보 | 같은 실행의 기준선 | 결과 | 판단 |
| --- | ---: | ---: | --- | --- |
| DeviceGuard 주 목적 J | .552753496 | v10 gate .550425012 | +.423034% | 기존 gate 유지 |
| MarketForge MAE, kW | .312708594 | 기존 full gate .318677028 | −1.872879% | 자료·비용 조건 내 연구 후보 채택 |
| SignalForge J, delay0 | 1.090195885 | frozen v10 1.088670388 | +.140125% | 전체 패키지 교체 보류 |
| PhysicalTwin iid 감사, MAE kWh | .027817267 | 기존 joint t .029605971 | −6.041701% | target108+audit36 채택 |
| PhysicalTwin 상관 감사, MAE kWh | .028158758 | 기존 block3 .041403318 | −31.989127% | target72+audit72, block6 채택 |
| TwinResolve 외부 interval score | 2.280582946 | latent-direct 2.222629115 | +2.607445% | latent-direct 유지 |

음수 변화가 개선이다. 서로 다른 단위와 다른 문제의 값을 합쳐 총 성능 개선율을 만들지 않는다. 모든 숫자는 이번 동일 조건 대조에서 나온 값이다. 이전 버전의 다른 시드·다른 조건 평균을 현재 값과 섞어 비교하지 않았다. 근거는 PRIMARY_COMPARISONS.csv와 각 프로젝트의 results/per_seed.csv다.

이 채택 판단은 연구 코드 안의 방법 선택이다. 외부 센서, 전력 시장, 운영 API 또는 실제 배터리 하드웨어에 배포한 결과는 아니다.

## 2. 무엇을 구현했고, 무엇이 실제로 기여했는가

### DeviceGuard

예측 updater는 유지한 채 실제 paired 손실 이득을 배우는 conditional gain, 유료 적응 감사, 성숙 label만 쓰는 주기·trigger 감시를 구현했다. 초기 정보 가치는 decision boundary 주변의 미래 적용 가치와 실제 query/label 비용을 함께 고려한다. 감시 query가 기존 deployment query와 겹치면 한 번만 청구한다.

주기 감시는 적응 감사만 쓰는 후보보다 J를 .199190% 줄였다. 하지만 전체 후보는 v10 gate를 이기지 못했다. 감사 전에 분포가 바뀐 조건에서 기존 gate가 멈추던 구매를 새 조건부 점수가8/16시드에서 다시 허용했고, no-query 대비 J가1.930800% 커졌다. 감사 뒤 변화에서는 no-query보다12.485727% 나빴다. 더 유연한 모델이 항상 개선은 아니며, 기존에 유용했던 중단을 되돌리는 실패가 실제로 나타났다.

가장 중요한 범위는 전체 batch metadata 선공개다. v8부터 이 가정이 명시돼 있었고 v11도 같은 조건을 사용했다. 독립 검토에서 미래 metadata 접근이 먼저 지적됐으나 이전 잠긴 규약을 직접 확인해 사후 계약 변경이 아님을 확인했다. 미래 센서 reading과 target은 선공개가 아니다. 그 값들을 교란했을 때 구매·갱신이 성숙 전 바뀌지 않는지도 별도로 확인했다. 실제 streaming meter 환경에 대한 성공이라고 해석하지 않는다.

### MarketForge

기존 neural bank와 전체 gate를 그대로 대조군으로 남겼다. 새 후보는 먼저 동결한 early legacy의 이후 잔차에 conditional median을 맞춘다. Residual fit, router fit, final shrinkage gate를 시간상 분리해 겹치는 여섯 단계 target을 purge했다. Native MAE에 맞춘 후보를 기존 일곱 방향 밖에 추가한 것이 이번의 주요 변경이다.

개발에서 주간 lag와 더 큰 잔차 모형도 구현·비교했으나 작은 leaf3 모형이 선택됐다. 최종 선택 후보는16/16시드에서 full legacy보다 좋았고 .5% 실용 기준, fold1%와 state2% 손해 제한을 통과했다.

입력별 router는 state 상수보다 조금 나빴다. Global 상수가 더 단순하면서 평균적으로 좋았다는 탐색적 정보는 기록했지만 최종 결과를 보고 후보를 갈아 끼우지 않았다. 따라서 이번 개선을 router의 참신성으로 설명하지 않는다. 기존 후보 클래스의 한계를 잔차 모델로 넓힌 부분이 결과와 일치한다.

### SignalForge

인증된 현재 모델을 먼저 서비스하고, 다음 라벨을 기다리면서 모델 버전을 유지하는 기능을 구현했다. 구매 경로와 최종모델을 동일하게 둔 early-only 대조를 만들어 서비스 시점의 효과를 분리했다. 동시에 기존 prefix32/128/512 안에서 batch를 선택하고, 정보가 주는 후보 선택 이득과 모델 재학습 이득을 구분해 예측했다. 비용이 큰 잘못된 행동에 더 큰 개발 회귀 가중을 줬다.

Early-only의 delay0 차이는 정확히0이었다. Delay24에서는 J가 .001427, delay96에서는 .003413 낮아졌다. 이는 원래 인증의 유효 사건과 같은 서비스 계약 안에서 해석할 부분 개선이다. Batch까지 바꾼 전체 v11은 delay0의 강한 frozen-v10을 이기지 못했다.

Fixed-certified512 대비에는 평균 J차이−.010602로 기존 .01 실용 기준을 통과했다. 그러나 fixed-supervised 대비 차이는−.008738로 실용 기준 미달이었다. Delay96에서도 v10보다 좋아졌지만 fixed 대조군보다 나빴다. Weak-prior의 n32 조기 포기 감소는 평균 구매368→488과 함께 발생했고, 여러 사례가 n32를 아예 건너뛰었다. 학습된 판단이 완전히 해결됐다고 결론내리지 않는다.

### PhysicalTwin

총144쌍의 관측 예산에서 기존 source72+target36+audit36을 target108+audit36으로 재배분했다. 후보 수4개와 고정 감사 메뉴 및 기존 joint t 계산을 유지했다. 이 조건에서 MAE가6.041701% 줄었다. Source prior λ=.5도 개발에서 선택해 λ0과 비교했지만 추가 개선은 유의하지 않아 채택하지 않는다.

상관된 Gaussian 감사에서는 target72+audit72를12점×6독립 replicate vector로 구성했다. 기존3replicate의 자유도2에서6replicate의 자유도5로 바뀌었고, 전체 예산144는 유지했다. 기존 block3 대비31.989127% 개선했고 target108+audit36 block3 대비도30.714247% 개선했다. 이 변화는 fit/audit 자원 배분과 replicate 수가 함께 바뀐 패키지 효과다.

모든 후보가 유리한 기하에서 harm0만 보이는 문제를 보완하기 위해 near-zero와 adversarial 기하도 추가했다. 상관 조건에서 iid pooled joint t의 동시 사건 실패율은22.48%, near-zero에서 해로운 채택률은18.07%였다. 유효한 block6은 같은 진단에서 사건 실패율.78%, near-zero 해로운 채택률.49%였다. 인증 위반 사건과 실제 해로운 채택을 같은 지표로 부르지 않았다.

감사 없는 target72는 .023938432로, 새 joint144의 .027817267보다 여전히 낮은 MAE였다. 따라서 새 방식이 모든 비용·정확도 측면에서 우월한 것은 아니다. 고정 메뉴 MSE에 대한 감사가 필요한 조건에서의 개선이다. 연속 영역 MAE나 하드웨어 안전 보장을 얻었다고 말하지 않는다.

### TwinResolve

기존 latent 상태공간 모델과 direct quantile은 보존했다. 보정 이력은 실제 issue 당시 endpoint·scale·feature로 바꾸고, 정답이24시간 뒤 성숙한 후에만 사용했다. Native-unit pinball 목적, 강한 shrinkage, 물리 하한과 endpoint 순서 투영을 구현했다. 예전 empirical 보정과 같은 issue 이력만 사용하는 matched baseline도 만들었다.

개발에서 선택한 global .02 보정은 외부에서2.607445% 악화했다. Coverage 오차는 줄었지만 폭과 상단 miss penalty가 늘어 전체 proper score가 나빠졌다. Conditional .1 패키지는 global .02보다 낫지만 여전히 latent-direct보다 나빴다. 이 비교는 feature와 penalty를 동시에 바꾸므로 conditional feature 단독 효과로 해석하지 않는다.

처음64개 성숙 label이 쌓일 때까지0offset이므로 scored origin의 처음87개는 기본 예측과 같다. First120 guard를 보정 직후120개의 안정성 검증으로 부풀리지 않았다. Selected/global alias도 독립 성과 두 개가 아니다. Optimizer 기록10,560행 중 고유 fit은7,040개다.

## 3. 연구적 새로움의 위치

이번 버전은 선행연구에 없는 일반 정리나 최초의 acquisition/router/calibration 알고리즘을 만들었다는 주장이 아니다. 기존 아이디어를 이 프로젝트의 목적함수·비용·도착 정보·검증 단위에 맞춰 구체화했고, 강한 대조군을 보존한 비교로 어느 부분이 작동하는지 확인했다.

| 관련 선행연구 | 이미 알려진 핵심 | 이번 구현과 해석 경계 |
| --- | --- | --- |
| [Li와 Oliva2025](https://proceedings.mlr.press/v258/li25h.html) | 정보 획득비와 결정 보상의 공동 고려 | Device는 실제 updater의 paired-MSE 이득과 유료 감시를 맞췄다. 해당 RL 전체나 이론을 구현했다는 주장은 없다 |
| [Kobayashi 등2026](https://proceedings.mlr.press/v306/kobayashi26a.html) | 조건부 정보량을 사용하는 active feature acquisition | 실제 MSE 개선과 정보량은 서로 다른 목적이다. 이름이나 최신성만으로 성능을 추정하지 않았다 |
| [Ni 등2024](https://proceedings.mlr.press/v238/ni24a.html) | 여러 expert의 입력별 혼합 | Market의 router 자체는 새 개념이 아니며 이번 결과는 주로 새 잔차 방향을 지지한다 |
| [Adachi 등2024](https://proceedings.mlr.press/v238/adachi24b.html) | 비용과 속도에 따른 적응 batch 크기 | Signal은 기존 유한 인증 prefix와 동결 모델 서비스 계약을 유지했다. 최적중단 정리는 없다 |
| [Zecchin 등2025](https://proceedings.mlr.press/v267/zecchin25a.html) | e-process 기반 적응 learn-then-test | 선택·중단과 통계 유효성을 구분했다. 기존 인증의 유효 조건을 넘어 확장하지 않았다 |
| [Peherstorfer 등2016](https://dspace.mit.edu/entities/publication/f104683d-44c4-40ec-bd06-47502c5c0bfd) | 다중 충실도 모델의 비용·정확도 배분 | Physical의 supervised fit/audit 자원 배분에 해당 Monte Carlo 최적성 정리를 그대로 붙이지 않는다 |
| [Gneiting와 Raftery2007](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf) | 확률·분위수·구간 예측의 proper score | Coverage만 개선되는 실패를 interval score의 폭·양쪽 miss로 분해했다 |
| [Areces 등2025](https://proceedings.mlr.press/v267/areces25a.html) | 과거 정보와 온라인 quantile 최적화 | Twin의24지연·projection·shrinkage에 원 논문의 coverage 정리가 자동 적용되지 않는다 |

문헌의 상세 출처는 각 프로젝트 부록과 SOURCES.json에 있다. 보고서에 제시한 자체 성능 숫자는 논문의 실험 숫자가 아니라 이번 코드의 결과다.

## 4. 통계와 데이터의 한계

모든 주요 비교는 사전에 정한 조건을 시드 안에서 먼저 평균하고 n16으로 paired 분석했다. Policy row수, grid cell수, source/target 쌍수, certification 반복수를 통계 표본 n으로 더하지 않았다. 32개의 사전 contrast가 있지만 이들이32개의 서로 독립된 성과를 의미하지 않는다.

Holm 보정은 각 프로젝트가 잠근 family 안에서 했다. 전체 프로젝트32개를 한 family로 합친 전역 주장을 하지 않는다. Market와Twin은 .5% practical contrast에 양측 family-Bonferroni95 구간을 사용했다. Physical은1% contrast의 단측 family-Bonferroni95 상한과 Holm t 기준을 사용했다. Device는 사전 평균 개선·손해 한도와 Holm 기준, Signal은 절대 J개선 .01과 별도 Holm 기준이다. 서로 다른 규칙을 같은 신뢰구간 보장처럼 취급하지 않는다.

Market와Twin의 외부 데이터는 [UCI 한 가구 전력 자료](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)이며 v10의 target을 재사용했다. Market의 반복은 학습 난수, Twin의 외부 반복은 모의 release 난수에 대한 것이다. 두 해나 두 계절을 서로 다른 가구로 세지 않는다. 신규 계산 seed가 신규 미공개 데이터와 같지는 않다.

Device·Signal·Physical의 controlled 결과는 시뮬레이터 가정에 조건부다. 실제 sensing archive, 시장 운영, 하드웨어 실험을 대신하지 않는다. 비용계수 역시 실험상 계수이며 실제 금액으로 해석하지 않는다. Device의 초기 감사 대기 기회비용과 기존 public/DP 자료 획득비, Signal의 역사8192개와p0용256개 label 비용은 이번 신규 라벨 J와 별도다. 이 제외 사항을 숨긴 end-to-end 비용 우월성을 주장하지 않는다.

개발 후보를 많이 비교할수록 선택 기준 자체를 과적합할 수 있다는 문제는 [Cawley와 Talbot2010](https://www.jmlr.org/papers/v11/cawley10a.html)의 구분과 관련된다. 소스·프로토콜·선택값을 최종 전에 잠그고 실패도 보존했지만, 누적 프로젝트에서 이미 본 외부 자료를 재사용한 한계는 남는다.

## 5. 검증 범위와 최초 기록

복원한 기존v1–v10 묶음의1,437개 파일을 전후 SHA256으로 확인했다. 내용 변경이나 누락은0개이며, v11밖에 새로 생긴 프로젝트 파일도0개다. 이전 전체 작업공간의4,422개를 모두 다시 복원했다고 주장하지 않는다. 현재 보존 범위는 실제 제공된 v10 묶음이다.

| 프로젝트 | 실제 재현 범위 | 독립 검증의 핵심 |
| --- | --- | --- |
| DeviceGuard | 첫 최종seed의 생성기부터 재실행,8개 원자료CSV 바이트 일치 | 7,680행 비용·J,159,616audit기록,38,880monitor기록,미구매/미성숙정보 교란 |
| MarketForge | 첫 최종seed의 두fold,예측·모델·수치CSV 일치 | 192개예측 MAE·상태기여,기존v10과full legacy 동일성,test-label교란 불변 |
| SignalForge | 첫 최종seed 관측·audit·정책 재생,선택모형 및refit-v9 재학습 | 사전181개와최종36개,early-only의구매경로동일성,미래truth입력0 |
| PhysicalTwin | 전체16seed와모든보정 실험 재실행,30개수치파일 바이트 일치 | 감사비용·제약·joint/block통계,near-zero/adversarial 기하 |
| TwinResolve | 첫 최종seed의분포·endpoint·수치CSV 일치 | 17,920개지표재계산,24지연,실제issue,coldstart,projection gradient |

통합 검증은 프로젝트의 집계 함수를 재사용하지 않고 원시 행과 예측에서 평균·paired t·sign·신뢰구간·Holm을 다시 계산했다. 모든32primary에 대해 확인했고 비용 합도 맞았다. 상세 검사 수와범위는 INTEGRATED_VERIFICATION.json에 있다. 성공한 재현 실행을 새로운 통계 표본으로 더하지 않았다.

처음 만든 구현과 정정도 보존했다. Device의zero-prior 초안과시험fixture 누락, Signal의보고서formatter 의존성 오류, Physical의n1 진단 집계, Market의상속된MSE 문자열, Twin의비활성v10 protocol 설명이 해당한다. 실제 성능 숫자를 바꾼 사후 보정은 없다. Metadata 정정은 최초 표기와 실제 실행을 같이 남겼다. 사용자에게 잘못된 초기 성공 결론을 대신 보여줄 필요가 없도록, 실패·정정의 근거를 아래 부록에 포함했다.

## 6. 적용 상태와 남은 개발 과제

이번 배치의 적용 상태는 다음과 같이 고정한다. Market은 사전에 선택한 residual-input 후보를 해당조건의 연구 후보로 유지한다. Physical은 iid joint-t 조건에서target108+audit36, 독립Gaussian replicate-vector 조건에서target72+audit72 block6을 채택한다. Device의강한v10 gate, Signal의기존강한정책, Twin의latent-direct는 유지한다. 신규모듈·비교군·실패원본은 삭제하지 않는다.

남은 과제는 이번 결과를 재튜닝하는 작업과 구분한다. Market은 새로운 가구/기간에서 작은global residual과input router를 같은 사전조건으로 비교할 근거가 필요하다. Device는 기존stop 보호와metadata가순차도착하는실제계약을 별도로 다뤄야한다. Signal은weak-prior에서거의512개를사게된비용구조를줄여야한다. Physical은Gaussian/독립replicate가정과실제장비의불일치,감사없는72대조의비용우위를검토해야한다. Twin은서로다른운영구간에대한transfer와동일penalty feature ablation이필요하다. 이항목들을이번에이미성공한것으로기록하지않는다.

## 7. 산출물과 재현

PRIMARY_COMPARISONS.csv는32개주요비교를공통열로묶되원래metric·family·실용기준과출처경로를보존한다. 각프로젝트의원본CSV는그대로별도보관한다. INTEGRATED_VERIFICATION.json은검사결과,초기자료보존,독립review,재현범위를담는다. 코드묶음에는동결된부모의존성·원자료·전처리·v11소스·선택모형·개발및최종결과·실패기록·재현명령을포함한다. 중복재현산출물의배포범위는PACKAGE_CONTENTS.json에명시한다.

실행환경은Python3.12.14,NumPy2.3.5,SciPy1.17.0,pandas2.2.3,scikit-learn1.8.0이다. CPU만사용했고각프로세스의BLAS/OMP/MKL/NUMEXPRthread는1이다. 실행은`python3 -B`로하며기존결과디렉터리를덮어쓰지않는다. 구체명령은각프로젝트의REPRODUCE.md에있다.

이후 부록에는 프로젝트별 구현, 전체 비교표, 비용·정보 계약, 실패 진단, 재현 및 문헌 근거를 원문으로 포함한다.

'''
    parts=[common]
    for i,(folder,name) in enumerate(NAMES.items(),1):
        content=(HERE/folder/'REPORT_KO.md').read_text()
        content=re.sub(r'^(#{1,5}) ',lambda m:'#'+m.group(1)+' ',content,flags=re.M)
        content=re.sub(r'(?<!\]\()(https?://[^\s<>]+)',lambda m:'['+m.group(1)+']('+m.group(1)+')',content)
        parts.append(f'\n# 부록 {i}. {name}\n\n'+content+'\n')
    text=''.join(parts)
    # CommonMark: separate every heading from its surrounding content.
    lines=text.splitlines();out=[]
    for i,line in enumerate(lines):
        if re.match(r'^#{1,6} ',line) and out and out[-1]!='':out.append('')
        out.append(line)
        if re.match(r'^#{1,6} ',line) and i+1<len(lines) and lines[i+1]!='':out.append('')
    text='\n'.join(out)+'\n'
    assert '**' not in text and '—' not in text
    (HERE/'REPORT_KO.md').write_text(text)

def sources():
    records=[
      ('cost_acquisition','Towards Cost Sensitive Decision Making','https://proceedings.mlr.press/v258/li25h.html'),
      ('active_measurement','Learning-To-Measure: In-Context Active Feature Acquisition','https://proceedings.mlr.press/v306/kobayashi26a.html'),
      ('risk_monitoring','On Continuous Monitoring of Risk Violations under Unknown Shift','https://proceedings.mlr.press/v286/timans25a.html'),
      ('mixture','Mixture-of-Linear-Experts for Long-term Time Series Forecasting','https://proceedings.mlr.press/v238/ni24a.html'),
      ('batch','Adaptive Batch Sizes for Active Learning: A Probabilistic Numerics Approach','https://proceedings.mlr.press/v238/adachi24b.html'),
      ('altt','Adaptive Learn-then-Test: Statistically Valid and Efficient Hyperparameter Selection','https://proceedings.mlr.press/v267/zecchin25a.html'),
      ('multifidelity','Optimal Model Management for Multifidelity Monte Carlo Estimation','https://dspace.mit.edu/entities/publication/f104683d-44c4-40ec-bd06-47502c5c0bfd'),
      ('proper_score','Strictly Proper Scoring Rules, Prediction, and Estimation','https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf'),
      ('online_quantile','Online Conformal Prediction via Online Optimization','https://proceedings.mlr.press/v267/areces25a.html'),
      ('selection_bias','On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation','https://www.jmlr.org/papers/v11/cawley10a.html'),
      ('household_data','Individual Household Electric Power Consumption','https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption'),
      ('stopping','Hitting the target: stopping active learning at the cost-based optimum','https://link.springer.com/article/10.1007/s10994-022-06253-1'),
      ('confidence_sequences','Time-uniform, nonparametric, nonasymptotic confidence sequences','https://arxiv.org/abs/1810.08240'),
      ('simultaneous_inference','Simultaneous Inference Using Multiple Marginal Models','https://onlinelibrary.wiley.com/doi/full/10.1002/pst.2428'),
      ('t_intervals','NIST Confidence Limits for the Mean','https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm'),
      ('quantile_implementation','HistGradientBoostingRegressor official documentation','https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html')]
    (HERE/'SOURCES.json').write_text(json.dumps([dict(id=i,title=t,url=u,accessed_date='2026-11-27',source_kind='primary paper,author repository,official dataset,or official documentation',performance_numbers_source='v11 experiment only, not this reference') for i,t,u in records],ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    comp=harmonize();ver=verification();main_report(comp,ver);sources()
    print(json.dumps(dict(primary_contrasts=len(comp),independent_statistic_checks=ver['independent_statistic_checks'],all_passed=ver['all_independent_recalculations_passed'],report_bytes=(HERE/'REPORT_KO.md').stat().st_size)))
