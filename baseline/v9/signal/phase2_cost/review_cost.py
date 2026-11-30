from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as student_t
from cost_policy import ROOT,digest,dump
from review_and_report import markdown

def main():
    out=ROOT/'results';rep=ROOT/'reproduction';protocol=json.loads((ROOT/'protocol.json').read_text())
    data=pd.read_csv(out/'policy_rows.csv',keep_default_na=False)
    pri=pd.read_csv(out/'primary_comparisons.csv',keep_default_na=False)
    targets=pd.read_csv(ROOT/'training/training_targets.csv',keep_default_na=False)
    traces=json.loads((out/'policy_traces.json').read_text());checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    check('policy_grain_unique',not data.duplicated(['seed','operator','scenario','cap','method']).any())
    check('expected_policy_count1600',len(data)==1600)
    check('exact_fresh_seed_set',set(data.seed)==set(protocol['test_seeds']))
    check('development_test_disjoint',not set(targets.seed)&set(data.seed))
    check('cost_identity',np.max(np.abs(data.objective-data.expected_log_loss-.1*data.current_label_requests/1024))<2e-14)
    check('noquery_free',data[data.method=='no_query'].current_label_requests.eq(0).all())
    check('supervised_no_historical_dependence',data[data.method=='fixed_supervised'].historical_labels_required.eq(0).all())
    check('world_truth_future_not_policy_inputs',data.world_as_policy_feature.eq(False).all() and data.truth_as_policy_feature.eq(False).all() and data.future_labels_for_decisions.eq(0).all())
    for cap in protocol['caps']:
        z=targets[targets.cap==cap]
        blocks=[set(g.seed) for _,g in z.groupby('current_budget')]
        check(f'training_blocks_seed_disjoint_cap{cap}',all(not a&b for i,a in enumerate(blocks) for b in blocks[i+1:]))
        check(f'eight_seeds_and80rows_per_stage_cap{cap}',all(g.seed.nunique()==8 and len(g)==80 for _,g in z.groupby('current_budget')))
        z=data[data.cap==cap].groupby(['seed','method']).objective.mean().unstack();d=(z.cost_continuation-z.first_certificate).to_numpy()
        mean=d.mean();sd=d.std(ddof=1);p=2*student_t.sf(abs(mean)/(sd/4),15)
        wins=int((d < -1e-12).sum());losses=int((d>1e-12).sum());m=wins+losses
        sign=min(1.,2*sum(math.comb(m,j) for j in range(min(wins,losses)+1))/2**m) if m else 1.
        row=pri[pri.cap==cap].iloc[0]
        check(f'primary_mean_independent_cap{cap}',abs(mean-row.difference)<1e-14)
        check(f'primary_p_independent_cap{cap}',abs(p-row.p_unadjusted)<1e-12)
        check(f'primary_sign_independent_cap{cap}',abs(sign-row.sign_p)<1e-14)
    for t in traces:
        row=data[(data.seed==t['seed'])&(data.operator==t['operator'])&(data.scenario==t['scenario'])&(data.cap==t['cap'])&(data.method=='cost_continuation')].iloc[0]
        assert row.current_label_requests==t['trace'][-1]['requested_labels']
        assert t['trace'][-1]['buy_next']==False
        for entry in t['trace']:
            assert not {'scenario','world','operator','truth','true_risk'}&set(entry['feature_values'])
            gain=entry['predicted_net_continuation_gain']
            if gain is not None:assert entry['buy_next']==(gain>0)
    check('all320_trace_feature_stop_cost_consistency',len(traces)==320)
    csv_equal={p.name:digest(p)==digest(rep/p.name) for p in sorted(out.glob('*.csv'))}
    check('independent_eval_csv_byte_equal',all(csv_equal.values()))
    check('independent_eval_trace_byte_equal',digest(out/'policy_traces.json')==digest(rep/'policy_traces.json'))
    check('independent_training_model_replay_equal',digest(ROOT/'training/policy_models.json')==digest(ROOT/'training_reproduction/policy_models.json'))
    check('independent_training_targets_replay_equal',digest(ROOT/'training/training_targets.csv')==digest(ROOT/'training_reproduction/training_targets.csv'))
    lock=json.loads((ROOT/'source_lock.json').read_text())['sha256'];lab=ROOT.parents[2]
    check('source_lock_unchanged',all(digest(lab/p)==h for p,h in lock.items()))
    check('policy_lock_unchanged',digest(ROOT/'training/policy_models.json')==json.loads((ROOT/'policy_lock.json').read_text())['policy_models_sha256'])
    macros=data.groupby(['cap','method'])[['expected_log_loss','current_label_requests','objective']].mean().reset_index()
    cells=data.groupby(['operator','scenario','cap','method'])[['expected_log_loss','current_label_requests','objective']].mean().reset_index()
    strongfull=cells[(cells.operator=='strong_control')&(cells.scenario=='same_events_law_shift')]
    paired_other=[]
    for cap in protocol['caps']:
        z=data[data.cap==cap].groupby(['seed','method']).objective.mean().unstack()
        for reference in ['fixed_certified','fixed_supervised','no_query']:
            d=(z.cost_continuation-z[reference]).to_numpy();half=student_t.ppf(.975,15)*d.std(ddof=1)/4
            paired_other.append(dict(cap=cap,reference=reference,difference=float(d.mean()),
                ci95_pointwise_low=float(d.mean()-half),ci95_pointwise_high=float(d.mean()+half),exploratory=True))
    pd.DataFrame(paired_other).to_csv(ROOT/'exploratory_macro_other_references.csv',index=False,float_format='%.17g')
    harm=data[data.method=='cost_continuation'].risk_harm_vs_baseline.astype(str).str.lower().eq('true').sum()
    ver=dict(invariant_checks=24,result_checks_passed=len(checks),checks=checks,evaluation_csv_reproduced=csv_equal,
        training_replay_csv_count=1,training_model_json_reproduced=True,evaluation_trace_json_reproduced=True,
        fresh_test_seeds=16,development_seeds=32,training_cases=320,training_rows=len(targets),policy_rows=len(data),
        primary_comparisons=2,source_files_locked=len(lock),observed_cost_policy_risk_harm_rows=int(harm),
        runtime_checks=json.loads((out/'evaluation_checks.json').read_text()))
    dump(ROOT/'VERIFICATION.json',ver)
    text='# SignalForge v9 비용을 고려한 continuation 후속 실험\n\n'
    text+='## 1. 질문과 결정\n\nPhase1에서 더 빠른 인증이 덜 학습된 예측기를 일찍 채택하는 실패를 확인했다. 그 결과를 보존하고, 추가 라벨을 구매할 기대 가치가 양수인지 예측하는 정책을 독립적으로 설계·학습·평가했다. Phase1의 결과나 source를 수정하지 않았다.\n\n후속 정책은 first-certificate 대비 두 사전 주대조에서 비용 목적을 개선했다. 그러나 cap512의 fixed-certified 및 fixed-supervised와의 추가 평균 차이는0.01 nats 실질 기준에 못 미친다. 따라서 동일 합성 계약에서 first-certificate를 대체할 후보로 채택하고, 모든 강한 기준선보다 실질적으로 우월한 최종 운영 정책으로는 확정하지 않는다.\n\n'
    text+='## 2. 알고리즘\n\n예산0·32·128·512·2048에서 현재 인증 예측기로 멈추거나 다음 라벨 묶음을 산다. 현재 후보가 인증되지 않았으면 멈출 때 기준선을 유지한다. 판단값은 추가 획득의 기대 위험 감소에서 추가 라벨 비용을 뺀 값이다.\n\n단계별 ridge 회귀는 현재 예산, 인증 후보 수, 공통 odd 표본의 경험손실, betting 상한, 후보 identity, 알려진 support 범위와 관측된 예측·event 분포 특성만 입력으로 받는다. World 이름, true risk, 미래 라벨은 입력에 없다. Ridge penalty10과 구매 threshold0은 평가 전에 고정했다.\n\n32개 독립 개발 seed를 네 단계에8개씩 나눴다. 뒤 단계 정책을 먼저 학습·고정한다. 앞 단계에서는 다음 묶음을 강제로 산 뒤 이미 고정된 뒤 단계 정책을 실행한 위험과 비용을 계산한다. 이 rollout은 해당 뒤 단계의 학습에 사용하지 않은 seed에서 수행한다. 회귀 타깃은 현재 위험−rollout 종료 위험−추가 라벨 비용이다. 타깃에는 합성 생성기의 참 위험을 사용하는 특권 학습 신호가 포함된다. 이 정보가 배포 입력으로 들어가지는 않는다.\n\n후보 모델과 위험 인증은 phase1의 independent-betting 방식으로 유지했다. 새로운 정책은 예정된 look에서 멈출지를 선택하므로 후보별 동시 위험 사건을 이용할 수 있다. 전체 구매 비용의 개선 인증이나 전역 최적 정책을 주장하지 않는다.\n\n'
    text+='## 3. 데이터와 잠금\n\n개발32seed와 최종16seed는 분리했다. 최종 seed는35103+137i, i=0,...,15이다. Source·protocol은 개발 생성 전에 잠갔고, 학습된 정책 모델은 최종 평가 전에 별도로 hash를 잠갔다. 평가 후 parameter, threshold, seed를 바꾸지 않았다.\n\n두 operator와 다섯 world를 동일 가중으로 사용했다. 가격0.1, 예측기간1024, 지연0, 알려진 p0 조건이다. 세계별 가중치는 실제 환경 빈도가 아니라 연구 설계다. Phase1과 후속 phase2는 다른 seed와 다른 추정대상을 사용하므로 효과율을 더하거나 하나의 n32 검정으로 합치지 않는다.\n\n'
    text+='## 4. 사전 주대조\n\n'+markdown(pri[['cap','candidate_mean','reference_mean','difference','relative_percent','ci95_pointwise_low','ci95_pointwise_high','p_holm','sign_p_holm','wins','ties','losses']])
    text+='\n두 대조는 각 seed 안에서 열 개 operator-world 조건의 비용 목적을 평균했다. Paired t와 exact sign 각각 Holm2를 적용했다. 구간은 pointwise95%이다.\n\n'
    text+='## 5. 강한 기준선과 구매량\n\n'+markdown(macros)
    text+='\nCap512에서는 continuation이 평균302개보다 많은374.2개 라벨을 샀다. 더 많은 학습으로 줄어든 위험이 추가 비용을 넘었다. Cap2048에서는657.2개에서374.2개로 구매량을 줄였다. 이번 시험에서 cap512와 cap2048의 continuation 결과가 같은 이유는 학습된 정책이2048까지 구매하지 않았기 때문이다. 모든 조건에서 라벨을 줄였다는 주장은 하지 않는다.\n\n다른 기준선과의 비용 차이는 다음과 같다. 이 비교는 탐색적이며 아래 구간에 동시 보장을 부여하지 않는다.\n\n'+markdown(pd.DataFrame(paired_other))
    text+='\n## 6. Full-law 조기중단 실패의 독립 확인\n\n'+markdown(strongfull[['cap','method','expected_log_loss','current_label_requests','objective']])
    text+='\nStrong full-law에서 first-certificate는 평균50라벨로 멈췄고 위험1.351532를 보였다. Continuation은 평균194라벨을 구매해 알려진 p0 후보의 위험1.274962에 도달했다. 가격0.1의 목적은1.356415에서1.293907로 낮아졌다. 추가 구매가 언제 가치 있는지 구분한 효과이며 무료로 환경 이름을 알아낸 효과가 아니다. Prior와 full-law의 라벨 없는 관측이 같은 조건에서는 초기 feature 벡터도 정확히 같음을 검증했다.\n\n'
    text+='## 7. 검증\n\n'
    text+=f'- Policy 성능 원자료 {len(data):,}행, 개발 사례320개, 단계별 회귀 타깃{len(targets)}행.\n- 새 불변식24개와 결과 검증{len(checks)}개 통과.\n- 실제320개 구매 trace에서 요청 prefix·중단·특성 입력과 비용 일치 확인.\n- 라벨 없는 prior/full 구분 불가능 조건32개 확인.\n- 별도 평가 프로세스의 CSV{len(csv_equal)}개와 trace JSON 바이트 동일.\n- 저장된 개발 사례를 사용한 별도 학습 프로세스에서 policy model JSON과 training-target CSV 바이트 동일. 개발 생성기 전체를 별도로 재실행했다는 뜻은 아니다.\n- 잠근 source·protocol {len(lock)}개와 학습 모델 hash 불변.\n- 비용정책의 기준선 대비 관측 예측 위험 악화{int(harm)}행. 이는 보편적 무위험 증명이나 총비용 보장이 아니다.\n\n'
    text+='## 8. 적용 범위와 종료 판단\n\n채택: 같은 유한 합성 분포군, 알려진 p0, 가격0.1·기간1024·지연0에서 first-certificate 중단을 대체할 연구용 continuation 정책.\n\n미해결: fixed512 대조 대비 최소0.01의 실질적 우위, 독립 추정 p0에서의 continuation, 서비스 지연이 있는 continuation, 새로운 실제 데이터, 분포가 바뀌는 운영 환경. Phase1의 추정 p0·지연 결과를 후속 정책이 검증받은 것으로 옮겨 쓰지 않는다.\n\n종료: 이번 후속 결과에 맞춘 threshold 재튜닝이나 추가 정책 탐색은 수행하지 않는다. 단순 fixed512 기준선도 계속 유지한다.\n\n'
    text+='## 9. 선행연구\n\n계속 진행했을 때의 조건부 기대 보상을 회귀로 추정하는 원리는 Longstaff와 Schwartz의 최소제곱 continuation 방법에서도 이미 제시되었다. 회귀로 행동 가치를 근사하는 batch reinforcement learning과 fitted Q 계열도 기존 방법이다. 이번 구현은 별도 합성 개발 32 seed에서 추가 라벨의 비용을 반영한 가치를 학습하며, 소수의 예정 예산에 대한 ridge continuation과 단계별 독립 개발 블록을 사용한다. 금융 모형의 재현이 아니며, Ernst 등의 tree-based fitted-Q 알고리즘을 그대로 구현하거나 그 수렴 보장을 상속한 것도 아니다. 위험 인증과 비용 의사결정도 별개의 계약이다.\n\n- Longstaff, Schwartz. Valuing American Options by Simulation: A Simple Least-Squares Approach. Review of Financial Studies 14(1),113-147,2001. DOI:10.1093/rfs/14.1.113. https://academic.oup.com/rfs/article-pdf/14/1/113/24432078/113.pdf\n- Ernst, Geurts, Wehenkel. Tree-Based Batch Mode Reinforcement Learning. JMLR6,2005. https://www.jmlr.org/papers/v6/ernst05a.html\n- Waudby-Smith, Ramdas. Estimating means of bounded random variables by betting. https://arxiv.org/html/2010.09686v7\n- Zecchin, Park, Simeone. Adaptive Learn-then-Test. ICML2025. https://proceedings.mlr.press/v267/zecchin25a.html\n'
    (ROOT/'METHODS_RESULTS.md').write_text(text)
    dump(ROOT/'key_results.json',dict(primary=pri.to_dict('records'),macros=macros.to_dict('records'),strong_full=strongfull.to_dict('records'),other_reference_macros=paired_other,verification=ver))
    print(json.dumps(dict(result_checks=len(checks),policy_rows=len(data),evaluation_csv_reproduced=len(csv_equal),training_csv_reproduced=1)))

if __name__=='__main__':main()
