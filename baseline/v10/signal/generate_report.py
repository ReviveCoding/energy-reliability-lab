"""Postprocessing only; does not affect any model, stopping rule, or contrast."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parent

def table(frame):
    cols=list(frame.columns);lines=['| '+' | '.join(map(str,cols))+' |','| '+' | '.join(['---']*len(cols))+' |']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{x:.6g}' if isinstance(x,float) else str(x) for x in row)+' |')
    return '\n'.join(lines)

def main():
    p=json.loads((ROOT/'protocol.json').read_text());selection=json.loads((ROOT/'development/selection.json').read_text())
    data=pd.read_csv(ROOT/'results/policy_rows.csv');primary=pd.read_csv(ROOT/'results/primary_comparisons.csv')
    checks=json.loads((ROOT/'VERIFICATION.json').read_text());invariants=json.loads((ROOT/'invariant_verification.json').read_text())
    macro=data.groupby(['cap','label_delay','method'])[['expected_log_loss','episode_average_log_loss','current_label_requests','paid_but_abstained_labels','objective']].mean().reset_index()
    macro.to_csv(ROOT/'macro_summary.csv',index=False,float_format='%.17g')
    z=data[(data.cap==512)&(data.label_delay==0)]
    cells=z.groupby(['operator','scenario','method'])[['objective','expected_log_loss','current_label_requests']].mean().reset_index()
    cells.to_csv(ROOT/'mechanism_cells.csv',index=False,float_format='%.17g')
    contrast=[]
    for (op,sc),g in z.groupby(['operator','scenario']):
        w=g.pivot(index='seed',columns='method',values='objective')
        row=dict(operator=op,scenario=sc)
        for ref in ['v9_frozen_transfer','refit_v9','fixed_certified','first_certificate']:
            delta=w.continuation_v10-w[ref]
            row['delta_'+ref]=delta.mean();row['wins_'+ref]=int((delta< -1e-12).sum());row['losses_'+ref]=int((delta>1e-12).sum())
        contrast.append(row)
    contrast=pd.DataFrame(contrast);contrast.to_csv(ROOT/'mechanism_contrasts.csv',index=False,float_format='%.17g')
    strong=primary[primary.reference.isin(['fixed_certified','fixed_supervised'])]
    promote=bool(((strong.difference<=-.01)&(strong.p_holm<.05)).all())
    status='두 강한 고정512 기준선에 대한 사전 실용·통계 기준을 충족했다.' if promote else '구현과 검증은 완료했으나 두 강한 고정512 기준선에 대한 사전 실용·통계 기준을 모두 충족하지 못했다. 기존 방법의 전면 대체는 권하지 않는다.'
    core=primary[['reference','candidate_mean','reference_mean','difference','ci95_pointwise_low','ci95_pointwise_high','p_holm','sign_p_holm','wins','ties','losses','practical_mean_improvement']]
    cap512=macro[macro.cap==512]
    wait=cap512.pivot(index='method',columns='label_delay',values='objective').reset_index()
    cc=z[z.method=='continuation_v10'];paid=int((~cc.adopted & (cc.current_label_requests>0)).sum())
    certified=data[data.method!='fixed_supervised']
    report=f'''# ENERGY SignalForge v10 구현 및 확인 결과

## 판정

{status}

이번 평가의 정책 입력은 독립 역사 bank 256개로 추정한 p0이며, 실제 잠재 p0를 제공하지 않았다. 최종16개 seed는 43103+137i이다. 선택된 설정은 {selection['chosen']}이며 최종 결과를 보기 전에 잠갔다. 개발 선택과 최종 평가 결과는 분리했다.

## 무엇을 개선했는가

v9에서 이미 작동한 independent betting과8개 후보를 유지했다. 개선은 continuation feature와 학습 응답에만 적용했다. 미래 위험 개선을 현재 선택을 미래 후보의 현재 버전으로 바꾸는 항과 그 후보가 이후 fitting으로 변하는 항으로 분해했다. 첫 항을 순수한 인과적 인증 효과라고 주장하지 않는다. 고정 p0-only/spectral/baseline은 두 번째 항이0이다. 두 ridge는 서로 다른 feature 집합을 사용하므로 동일 회귀를 두 번 적은 구성이 아니다.

후보별 upper와 empirical ranking 차이, fixed/fitted 상태, 이전 prefix 대비 fitted 후보 순위 변화가 feature에 추가됐다. 미래 라벨 수와 서비스 지연 비용도 따로 예측한다. 위험 인증 경계나 후보 fitting 자료를 바꾸지 않았고 current fitting 라벨을 임의로 audit에 재사용하지 않았다.

## 개발과 독립성

64개 개발 seed를4개 stage의 독립16개 seed block으로 나누어 후진 학습했다. 별도16개 개발 선택 seed에서 penalty10/50/200 중 하나를 선택했다. 선택 기준은 cap512의10개 operator/world 셀과3개 지연 평균이었다. 선택 평균은 {selection['scores']}이다. 이 숫자는 개발용이며 최종 성능 근거로 세지 않는다.

회귀 응답에는 합성 true risk를 사용했다. 배포 feature와 stopping API에는 world, operator명, true risk, 미래 라벨이 없다. 입력 p0는 현재 라벨과 독립인256개 라벨 bank에서 추정한다. 각 seed 아래 world, 지연, cap 행은 독립 표본이 아니다.

## Primary 결과

필터는 `results/policy_rows.csv`, cap512, label_delay0, estimated_p0256이다. 가격0.1, horizon1024를 고정했다. 각 seed 안에서 두 operator와 다섯 world를 먼저 평균했다. 아래 차이는 v10에서 비교군을 뺀 값이며 음수가 좋다. paired t와 exact sign에 각각 Holm4를 적용했다. 구간은 pointwise95%이며 동시 구간이 아니다. 실용 기준은 평균차 -0.01 이하이다.

{table(core)}

frozen-v9는 기존 known-p0/zero-delay 학습 정책을 이번 조건으로 옮긴 transfer 비교다. refit-v9는 v9 feature와 ridge10을 동일한 새 개발 자료와 지연을 반영한 target으로 다시 학습했다. fixed-certified는 같은 위험 인증을 유지하고, fixed-supervised는 모든 요청 라벨을 fitting에 쓰되 baseline 대비 위험 인증을 제공하지 않는다. 후자의 강한 위험 성능을 숨기지 않았다.

## 지연과 비용 조건

아래는 cap512에서10개 셀과16개 seed를 동일 가중한 목적함수다. 지연24/96은 탐색적 스트레스이며 별도의 primary 성공으로 세지 않는다.

{table(wait)}

현재 episode는 고정 iid이고, 한 묶음 응답을 받는 데0/24/96 forecast period가 걸린다. 순차 요청은 묶음마다 기다리며 최종 중단까지 baseline을 사용한다. fixed512는 한 묶음으로 요청한다. 지연에 따른 실제 에너지 release 과정을 재현한 실험은 아니다.

모든 요청 라벨을 지불한다. cap512 delay0의 v10에서160개 seed×조건 중 최종 baseline으로 돌아오면서 양의 라벨을 지불한 사례는 {paid}개다. 평균 요청 수는 {cc.current_label_requests.mean():.6f}, 평균 paid-but-abstained 라벨은 {cc.paid_but_abstained_labels.mean():.6f}다. 이런 지출이 사전적으로 전부 낭비였다고 단정하지 않는다.

가격 민감도 파일 `results/frozen_policy_repricing.csv`는 선택과 요청 라벨 수를 고정하고 가격만 바꾼 결과다. 가격별 재학습을 한 것이 아니다. 역사 channel 라벨8192개와 p0 bank256개는 별도 열로 기록했고, current-label 비용에 매번 새로 구입하는 비용으로 더하지 않았다.

## 조건별 기전 진단

아래 cap512 delay0 셀별 차이는 탐색적이다. 각 셀의 분모는16개 seed다. full-law에서 이전의 exact p0-only와 달리 이번 p0-only는256개 bank로 추정되므로 처음부터 Bayes 최적이라는 설명을 사용하지 않는다.

{table(contrast)}

세부 위험, 요청 수, 선택 후보와 predicted certificate/learning gain은 `mechanism_cells.csv`, `results/policy_rows.csv`, `results/policy_traces.json`에 남겼다. 평균 개선이 있을 때에도 일부 조건의 과소 구매와 과잉 구매를 별도로 확인해야 한다. 이번 비교는 feature 보강과 응답 분해를 함께 바꿨으므로 각 요소의 단독 인과적 기여를 식별하지는 않는다.

## 검증

사전 불변식 {invariants['passed']}개와 최종 검증 {checks['passed']}개를 통과했다. 확인 대상은 후보별 fitting/audit 독립성, 고정 후보 불변성, 분해 항등식, 서비스 비용 항등식, 현재 prefix만 읽는 요청 trace, 동일 정보 계약, 무라벨 prior/full 구별 불가능성이다.

최종 audit에서 비어 있지 않은 상계 {checks['nonempty_bounds']}개 중 관측된 실패는 {checks['observed_bound_failures']}개다. 인증 정책의 기록된 risk harm 행은 {checks['observed_risk_harm_rows']}개다. 행들은 서로 의존하므로 이 숫자를 독립 calibration 시행 수로 바꾸지 않았다.

재생 검증: {checks['evaluation_replay']}. 별도 프로세스에서 저장된 관측 feature 경로와 잠금 모델로6720개 정책 행의 stopping, 요청 수, 위험 및 비용 수치와2880개 정책 trace를 재구성했다. 모든 trace는 byte 단위로 일치했고 정책 수치 오차는1e-12 이내였다. 원시 CSV의 모든 metadata/forecast hash를 재생한 것은 아니며 fixed-supervised forecast hash 자체는 재구성하지 않았다. Audit와 관측치 생성기를 두 번 실행하지 않았다. 선택 모델과 refit 모델은 저장된 개발 사례로 fitting을 다시 수행해 일치를 확인했다.

## 남은 한계와 보존 결정

위험 인증은 baseline 대비 위험만 제어한다. 총비용 개선, fixed-supervised 대비 우월성, 전역 optimal stopping은 보장하지 않는다. 조건별 실패를 숨기거나 최종16개 seed에 맞추어 재튜닝하지 않았다. 이번 결과가 미달한 primary 비교는 `FAILURE_LOG.md`에 명시했다. v1-v9 파일은 변경하지 않았다.

전체 데이터는36 outcome의 합성 세계다. 실제 에너지 데이터, 시간적으로 변하는 현재 분포, 외부 prevalence에서의 이득은 아직 검증하지 않았다. 위험 보장은 고정 episode iid와 외부 bank 독립성, 사전 지정8후보×5look 등의 기존 가정을 유지한다.

## 선행연구와 새로움의 범위

- Waudby-Smith and Ramdas, bounded-mean betting: https://arxiv.org/abs/2010.09686
- Zecchin, Park and Simeone, Adaptive Learn-then-Test, ICML2025: https://proceedings.mlr.press/v267/zecchin25a.html
- Ernst, Geurts and Wehenkel, batch fitted value methods, JMLR2005: https://www.jmlr.org/papers/v6/ernst05a.html

Betting, e-process 순차 검사, 후진 회귀 정책 학습 자체는 기존 방법이다. 본 구현의 연구 대상은 고정 후보와 학습 후보의 차이를 활용한 continuation 응답 분해와 비용/서비스를 포함한 구매 결정이다. 새로운 통계 정리나 선행연구 최초성은 주장하지 않는다.

## 재현

코드와 명령은 `REPRODUCE.md`, 기계 판독 계획은 `protocol.json`, 사전 hash는 `source_lock.json`, 학습 후 hash는 `policy_lock.json`에 있다. 원시 CSV, 학습 target, 모델과 실패 결과를 함께 보존한다. 큰 feature 사례 JSON은 gzip으로 압축할 수 있고 원래 hash와 압축 hash를 `artifact_compression.json`에 기록한다.
'''
    (ROOT/'METHODS_RESULTS.md').write_text(report)
    failed=primary[(primary.difference>-.01)|(primary.p_holm>=.05)]
    failure='# Signal v10 실패 및 미달 기록\n\n실행 오류와 연구 성능 미달을 구분한다. 최종 결과를 본 뒤 재튜닝하지 않았다.\n\n## Primary 판정 미달\n\n'+(table(failed[['reference','difference','p_holm','practical_mean_improvement']]) if len(failed) else '사전 기준 미달 없음.')+'\n\n## 실행 상태\n\n개발, debug, 평가, 독립 평가 재생 및 모델 재생의 상태는 각 RUN_START/runtime와 VERIFICATION에 기록했다. 예외가 발생하면 해당 출력 디렉터리의 failure.json을 보존하도록 실행기를 작성했다.\n'
    (ROOT/'FAILURE_LOG.md').write_text(failure)
    key=dict(status=status,promote_over_both_fixed512=promote,selection=selection,primary=primary.to_dict('records'),
        macro=macro.to_dict('records'),checks=checks,practical_margin=.01,source_protocol_and_model_locked=True,test_retuned=False)
    (ROOT/'key_results.json').write_text(json.dumps(key,ensure_ascii=False,indent=2)+'\n')
    print('Report and key results completed; no preview displayed')

if __name__=='__main__':main()
