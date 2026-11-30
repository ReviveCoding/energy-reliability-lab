#!/usr/bin/env python3
"""Post-evaluation reporting only; no policy or result modification."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
import numpy as np,pandas as pd
from signal_v11 import ROOT,load_json,dump,utc

def table(frame,columns=None):
    f=frame[columns] if columns else frame
    def cell(x):
        if x is None or (isinstance(x,float) and np.isnan(x)):return ''
        if isinstance(x,(float,np.floating)):return format(x,'.8g')
        return str(x).replace('|','\\|').replace('\n',' ')
    lines=['| '+' | '.join(map(str,f.columns))+' |','| '+' | '.join(['---']*len(f.columns))+' |']
    lines.extend('| '+' | '.join(cell(x) for x in row)+' |' for row in f.itertuples(index=False,name=None))
    return '\n'.join(lines)

def main():
    p=load_json(ROOT/'protocol.json');selection=load_json(ROOT/'development/selection.json')
    verification=load_json(ROOT/'VERIFICATION.json')
    d=pd.read_csv(ROOT/'results/policy_rows.csv');primary=pd.read_csv(ROOT/'results/primary_comparisons.csv')
    extra=pd.read_csv(ROOT/'results/exploratory_comparisons.csv');regret=pd.read_csv(ROOT/'results/action_regret_diagnostics.csv')
    macro=d.groupby(['label_delay','method'])[['objective','expected_log_loss','episode_average_log_loss','current_label_requests','response_batches']].mean().reset_index()
    core=['v11_combined','frozen_v10','refit_v9','fixed_certified','fixed_supervised','early_only','batch_only','information_only','no_query']
    core_macro=macro[macro.method.isin(core)]
    key=primary.set_index('reference')
    fixed=primary[primary.reference.isin(['fixed_certified','fixed_supervised'])]
    practical=bool(fixed.practical_mean_improvement.all())
    significant=bool((fixed.p_holm<.05).all())
    sign=bool((fixed.sign_p_holm<.05).all())
    promote=practical and significant and sign
    cells=d[(d.label_delay==0)&d.method.isin(core)].groupby(['operator','scenario','method'])[['objective','expected_log_loss','current_label_requests']].mean().reset_index()
    weak=d[(d.label_delay==0)&(d.operator=='weak_original')&(d.scenario=='prior_shift')]
    weak_summary=[]
    for method,g in weak.groupby('method'):
        if method not in core:continue
        dg=regret[(regret.delay==0)&(regret.operator=='weak_original')&(regret.scenario=='prior_shift')&(regret.method==method)&(regret.n==32)]
        weak_summary.append(dict(method=method,objective=float(g.objective.mean()),labels=float(g.current_label_requests.mean()),
            final_baseline_at32=int(((g.current_label_requests==32)&(~g.adopted)).sum()),
            n32_false_abandonments=int(dg.false_abandonment.sum()) if len(dg) else None,
            denominator_seeds=len(g)))
    findings=dict(version='11.0',project='ENERGY SignalForge',generated_utc=utc(),
        implementation_complete=True,baseline_replacement_recommended=promote,
        promotion_rule='both strong fixed baselines: mean J improvement at least.01, t Holm<.05 and sign Holm<.05; full limitations retained',
        original_practical_margin=.01,practical_both_fixed=practical,t_significant_both_fixed=significant,sign_significant_both_fixed=sign,
        selection=selection,primary=primary.to_dict('records'),core_macro=core_macro.to_dict('records'),
        weak_prior=weak_summary,verification=verification,
        interpretation=dict(new_data='32new training+16new selection+16new final seeds; v10training64seed paths reused',
            primary_scope='cap512 delay0 estimated prior256, equal10cells inside16seed; no external energy data',
            action_algorithm='one-step jumps with replanning; not a globally optimal dynamic program',
            regression='regret-weighted squared loss surrogate; not exact regret minimization or calibrated value confidence interval',
            certificate='same8candidates x original5looks, active4; fixed snapshots only, fresh certificate for each fitted version',
            counterfactual_diagnostics='true-risk regret and future prefixes used only after decisions, never live',
            history_cost='8192historical channel labels+256prior labels disclosed separately; not included in incrementalJ',
            reproduction='first finalseed fully regenerated; all16original finalseeds actuallygenerated; no claim all16replayed twice'))
    dump(ROOT/'KEY_FINDINGS.json',findings)
    cols=['reference','candidate_mean','reference_mean','difference','relative_percent','ci95_pointwise_low','ci95_pointwise_high','p_holm','sign_p_holm','wins','ties','losses','practical_mean_improvement']
    ablation=extra[extra.candidate.isin(['early_only','batch_only','v11_combined','information_only','no_regret','no_probe'])]
    factor=extra[extra.candidate.str.startswith('factor_')]
    text=f'''# ENERGY SignalForge v11: batch 구매와 인증 모델의 조기 서비스

작성: {utc()}

## 1. 판정

요청한 세 변경을 구현하고 최종 신규16시드에서 실제 관측·audit를 생성하여 평가했다. 기존 v1–v10은 읽기 전용 의존성으로 유지했다. 선택모형은 {selection['configuration']}, n32 probe margin은 {selection['probe_margin']}이다. 사전 실용 기준은 기존과 같이 평균 J 개선0.01이며 변경하지 않았다.

두 강한 fixed512 대조군에 대한 실용 기준 동시 충족은 {practical}, paired t Holm 동시 통과는 {significant}, sign Holm 동시 통과는 {sign}이다. 보수적 기본값 교체 판정은 {promote}다. 구현 완료와 성능 개선 입증을 구분한다. 판정은 합성 연구 조건에 한정되며 실제 서비스 배포나 현실 에너지 효과를 뜻하지 않는다.

## 2. 무엇을 유지하고 바꿨는가

여덟 후보, 후보 생성법, independent betting, fixed/fitted 후보별 audit 독립성, baseline 대비 위험 기준은 유지했다. 현재 후보는 even fitting, odd audit를 사용하고, fitting에 현재 라벨을 쓰지 않는 고정 후보만 원래 정의대로 전체 prefix를 audit한다. 현재 라벨을 추가로 audit와 fitting에 중복 재사용하지 않는다.

첫 변경은 frozen v10의 구매경로를 그대로 고정한 채 이미 인증된 동결 예측기를 다음 batch가 도착할 때까지 서비스하는 early_only다. 두 번째는 다음 prefix를32,128,512 중 선택하는 batch 행동공간이다. 세 번째는 미래 선택 후보의 현재 버전으로 바꾸는 정보·선택 가치와 같은 후보의 fitting 변화를 분해하고, 실제 행동 부호를 잘못 고르면 손해가 큰 학습 사례에 더 높은 가중치를 부여하는 회귀다. 첫 분해 항을 순수 인과적 인증 가치로 부르지 않는다.

최종 primary는 cap512이며 active prefix는0,32,128,512다. 인증 오류 예산은 원래8후보×5look에 계속 나눈다. 사용하지 않은2048 look의 예산을 회수하여 인증을 느슨하게 하지 않았다. 새 임의 look나 후보를 추가하지 않았다.

## 3. 새 구매 정책과 한계

현재 prefix n에서 허용된 모든 m>n에 대해, 추가 자료 후 선택된 후보와 현재 선택 사이의 위험 차이를 예측한다. 그 후보의 현재 버전과 미래 버전 사이를 이용해 정확히 두 항으로 분해한 개발 target을 사용했다. 고정 후보의 fitting target은0이다. 라벨비는0.1×(m−n)/1024이고, 남은 horizon과 알려진 batch delay를 반영한다. Batch-only는 기다리는 동안 baseline을 사용하므로 현재 인증 후보 대비 포기한 서비스 이득을 비용에 추가한다. Combined는 현재 인증된 버전을 바로 서비스한다.

각 action은 다음 도착 prefix까지를 보는 one-step lookahead이며 도착 후 다시 계획한다. 미래 여러 행동을 정확히 적분한 Bellman 최적해는 아니다. Regret 가중은 비용을 고려한 squared-loss surrogate이며 전역 action regret 최소화 보장이 아니다. 미래 위험을 예측하는 회귀의 불확실성에 새 확률적 보장을 붙이지 않았다.

Weak/prior의 조기 포기 대응은 현재 empirical risk가 좋아 보이지만 아직 인증되지 않은 고정 후보가 있고, 가장 좋은 예측 순이득이 개발에서 정한 작은 음수 범위 안에 있는 n32에서만 다음 허용 prefix까지 한 번 탐색하는 규칙이다. 무조건128까지 구매하지 않는다. 선택 margin이0이면 probe는 개발 단계에서 채택되지 않은 것이다. Probe는 구매 판단만 바꾸며 인증되지 않은 후보를 배포하지 않는다.

## 4. 조기 서비스의 인증 계약

서비스에 사용하는 예측기는 해당 prefix에서 인증된 파라미터를 동결한다. 다음 prefix에서 같은 이름의 후보를 다시 fitting해도 이전 인증을 상속하지 않는다. 해당 버전은 원래의 새 prefix audit를 통과해야 한다. 인증된 모델 사이의 batch 경계 전역 선택이며 입력별 임의 gating을 하지 않는다. 새 prefix에서 후보가 채택되지 않으면 원래 selector대로 baseline을 사용한다. 이전 incumbent보다 단조 개선한다는 보장은 없다.

사전에 정한 모든 후보·look의 동시 사건과 고정 iid episode 계약 아래에서 서비스에 사용하는 각 인증 버전의 기대 위험은 baseline 이하이다. 이를 매 실현 경로의 누적 손실 우월성, 총비용 우월성, 비정상 스트림 보장으로 확대하지 않는다. 현재 예측보다 좋은 모든 후보를 찾는 최적성 보장도 없다.

## 5. 개발과 최종 분리

v10의64개 학습시드 경로를 재사용했고 새32개 학습시드의 관측·audit를 생성했다. 별도의 새16개 선택시드로 rich/split 모형의 penalty10/100, regret-weight0/1, probe-margin0/.002를 선택했다. 선택 기준은 cap512에서10개 셀×3개 delay의 동일 가중 평균J다. 동일한96개 학습시드로 refit-v9를 다시 학습했다. 기존 frozen v10도 강한 대조군으로 남겼다.

Base/rich feature와 total/split 응답의2×2 모형은 모두 구현했다. Factorial 대조는 선택된 penalty와 가중치를 공통으로 사용한다. 따라서 같은 hyperparameter에서 feature·분해를 비교하는 결과이며, 각 factor를 따로 최적으로 튜닝했다는 뜻은 아니다.

최종시드는83103+137i, i=0,…,15이며 개발·선택과 구분한다. 과거 protocol/config의 seed 필드와 충돌이 없는지 확인했다. Protocol/source는 개발 전에, 모형과 선택결과는 최종 관측 생성 전에 hash로 잠갔다. 최종 결과에 맞춘 재튜닝은 하지 않았다. 합성 true risk는 개발 target과 사후 평가에만 사용한다. Runtime API는 관측된 현재 prefix의 feature, 인증 선택, forecast hash만 받는다.

## 6. 사전 primary

각 seed 안의 두 operator×다섯 world를 평균하여16개 paired 비교를 만들었다. 표의 차이는 v11_combined에서 대조군을 뺀 값으로 음수가 좋다. Pointwise95% 구간은 동시 구간이 아니다. Paired t와 exact sign에 각각 Holm4를 적용한다. 실용 기준은 기존0.01이며 다른 조건의 개선으로 이 기준을 대체하지 않는다.

{table(primary,cols)}

## 7. 비용과 지연

{table(core_macro,['label_delay','method','objective','expected_log_loss','episode_average_log_loss','current_label_requests','response_batches'])}

Delay24/96은 탐색적 스트레스다. 실제 에너지 관측의 release 과정을 재현한 것이 아니라 고정 iid episode의 retrospective batch-label service다. 모든 요청 라벨을 지불하고, 중간 서비스의 각 동결 버전과 기간을 합산한다. 역사 channel8192개와 prior256개는 별도 정보 자원이며 현재 episode에서 새로 구입하는 비용으로 J에 더하지 않았다. Fixed-supervised는 그 역사 정보가 필요하지 않으므로 전체 역사 구축비까지 포함한 총비용 우월성은 주장하지 않는다.

## 8. 효과를 분리한 비교

Early-only 대 frozen-v10은 같은 구매경로와 같은 최종 모델의 서비스 시점 효과다. Batch-only 대 information-only는 같은 가치모형에서 sequential prefix만 허용하는지 jump를 허용하는지의 차이다. Combined 대 batch-only는 서비스 방식이 action 선택에도 영향을 주므로 구매경로까지 같은 순수 서비스 효과로 해석하지 않는다.

{table(ablation,['candidate','reference','delay','difference','relative_percent','p_unadjusted','sign_p','wins','ties','losses'])}

### Feature와 응답 분해의2×2

{table(factor,['candidate','reference','delay','difference','relative_percent','p_unadjusted','sign_p','wins','ties','losses'])}

위 비교는 탐색적이다. 여러 대조 중 유리한 것만 골라 primary 성공으로 세지 않는다.

## 9. 약한 prior와 조기 종료

{table(pd.DataFrame(weak_summary))}

False-abandonment는 현재 행동을 모두 결정한 뒤 합성 true risk로 계산한 진단이다. 허용된 더 큰 prefix에 직접 도착해 종료했을 때 양의 순이득이 있었는데 중단한 경우다. 이 hindsight 값을 정책 입력에 전달하지 않았다. 이는 단일 다음 action에 대한 oracle이며 모든 미래 정책의 전역 최적성과는 다르다. 셀당 분모는16시드이고, trace 행을 추가 독립 표본으로 세지 않는다.

## 10. 검증과 재현

사전 검사{load_json(ROOT/'PRECHECK.json')['passed']}개와 최종 검사{verification['passed']}개를 통과했다. 최종 정책 행은{verification['policy_rows']}개, audit 행은{verification['audit_rows']}개다. 비어 있지 않은 상계{verification['nonempty_bounds']}개 중 관측된 실패는{verification['observed_bound_failures']}개다. 인증 정책의 최종 위험 harm 행은{verification['observed_final_risk_harm_rows']}개이고 서비스 harm segment는{verification['observed_service_harm_segments']}개다. 이 반복 행들이 독립 calibration 시행이라는 뜻은 아니다.

새 최종16시드 모두 관측과 audit를 실제 생성했다. 별도 프로세스로 첫 시드83103의 관측·audit를 다시 생성하고 모든 정책 수치, 사례, trace가 일치함을 확인했다.16시드 전체를 두 번 새로 생성한 검증은 아니다. 선택모형과 refit-v9는 저장된 개발 사례로 다시 fitting하여 모형 전체의 일치를 확인했다. 실제 데이터나 제3자의 독립 검증은 아직 없다.

## 11. 선행연구와 새로움

Adaptive batch size 자체는 Adachi 등의 AISTATS2024 연구가 다룬다. 비용·사용기간에 따른 stopping 비교는 Pullar-Strecker 등의 연구가 다룬다. Time-uniform confidence sequence는 Howard 등의 기존 연구이며 모델을 audit 자료로 재학습하는 편향을 자동 해결하지 않는다. 여기서 구현한 연구 후보는 기존 유한 인증 메뉴를 유지하면서 동결 모델 서비스, batch jump, 후보의 고정/학습 구분과 비용 가중 action 판단을 결합한 것이다. 새로운 통계 정리나 선행연구 최초성을 주장하지 않는다.

- https://proceedings.mlr.press/v238/adachi24b.html
- https://link.springer.com/article/10.1007/s10994-022-06253-1
- https://arxiv.org/abs/1810.08240

수치 근거는 results/policy_rows.csv, per_seed.csv, primary_comparisons.csv, exploratory_comparisons.csv, action_regret_diagnostics.csv다. 개발 선택과 raw data, 모델, source hash, verification을 함께 보존했다. REPRODUCE.md에 절차가 있다.
'''
    (ROOT/'REPORT_KO.md').write_text(text)
    print(json.dumps(dict(promote=promote,primary=primary[['reference','difference','p_holm','sign_p_holm','practical_mean_improvement']].to_dict('records')),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
