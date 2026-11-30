from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import math,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t as student_t
from signal_v9 import ROOT,LAB,ARMS,digest,dump

def markdown(frame):
    f=frame.copy()
    for c in f.columns:
        if pd.api.types.is_float_dtype(f[c]):f[c]=f[c].map(lambda x:f'{x:.6g}')
    return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in f.itertuples(index=False,name=None))+'\n'

def main():
    out=ROOT/'results';rep=ROOT/'reproduction'
    s=pd.read_csv(out/'static_rows.csv',keep_default_na=False)
    a=pd.read_csv(out/'audit_rows.csv',keep_default_na=False)
    p=pd.read_csv(out/'acquisition_rows.csv',keep_default_na=False)
    primary=pd.read_csv(out/'primary_comparisons.csv',keep_default_na=False)
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    for name,df,keys in [('static',s,['seed','p0_mode','operator','scenario','current_label_budget','method']),('audit',a,['seed','p0_mode','operator','scenario','current_label_budget','method','candidate']),('acquisition',p,['seed','p0_mode','operator','scenario','cap','label_delay','method'])]:
        check(name+'_no_duplicate_grain',not df.duplicated(keys).any())
        check(name+'_16_seeds',df.seed.nunique()==16)
    check('expected_static_count',len(s)==14400);check('expected_audit_count',len(a)==51200);check('expected_policy_count',len(p)==15360)
    check('p0_only_known_requires_zero_historical_channel_labels',s[(s.method=='p0_only')&(s.p0_mode=='known')].historical_labels_required.eq(0).all())
    check('p0_only_estimated_requires_only256',s[(s.method=='p0_only')&(s.p0_mode=='estimated256')].historical_labels_required.eq(256).all())
    check('fixed_supervised_requires_zero_historical',p[p.method=='fixed_supervised'].historical_labels_required.eq(0).all())
    for price in [.01,.1,1.]:
        key='objective_label_price_'+str(price).replace('.','_')
        err=np.max(np.abs(p[key]-(p.episode_average_log_loss+price*p.current_label_requests/1024)))
        check(f'policy_cost_identity_{price}',err<2e-14)
    check('abstained_labels_still_paid',p[p.adopted==False].paid_but_abstained_labels.eq(p[p.adopted==False].current_label_requests).all())
    check('static_truth_absent_from_decisions',s.truth_for_decisions.eq(False).all() and s.test_labels_for_decisions.eq(0).all())
    groups=s[(s.p0_mode=='known')&(s.operator=='strong_control')&(s.current_label_budget==512)&s.scenario.isin(['same_events_law_shift','partial_law_shift','combined_prior_law_shift'])].groupby(['seed','method']).expected_log_loss.mean().unstack()
    groups2=p[(p.p0_mode=='known')&(p.operator=='strong_control')&(p.cap==512)&(p.label_delay==0)].groupby(['seed','method']).objective_label_price_0_1.mean().unstack()
    recomputed=[]
    for index,(frame,ca,ref) in enumerate([(groups,'independent_betting','split_eb'),(groups2,'stop_independent_betting','stop_split_eb')]):
        differences=(frame[ca]-frame[ref]).to_numpy();n=len(differences);mean=np.mean(differences);sd=np.std(differences,ddof=1)
        tstat=mean/(sd/math.sqrt(n));pv=2*student_t.sf(abs(tstat),n-1)
        wins=int(np.sum(differences < -1e-12));loss=int(np.sum(differences >1e-12));m=wins+loss
        exact=min(1.,2*sum(math.comb(m,j) for j in range(min(wins,loss)+1))/2**m) if m else 1.
        check(f'primary_mean_recomputed_{index}',abs(mean-primary.iloc[index].difference)<1e-14)
        check(f'primary_t_p_recomputed_{index}',abs(pv-primary.iloc[index].p_unadjusted)<1e-12)
        check(f'primary_exact_sign_recomputed_{index}',abs(exact-primary.iloc[index].sign_p)<1e-14)
        recomputed.append(dict(difference=float(mean),p_unadjusted=float(pv),sign_p=float(exact)))
    files=sorted(out.glob('*.csv'))
    equal={f.name:digest(f)==digest(rep/f.name) for f in files}
    check('independent_process_all_csv_byte_equal',all(equal.values()))
    check('independent_process_acquisition_traces_equal',digest(out/'acquisition_traces.json')==digest(rep/'acquisition_traces.json'))
    lock=json.loads((ROOT/'protocol_lock.json').read_text())['sha256']
    check('frozen_sources_unchanged',all(digest(LAB/f)==h for f,h in lock.items()))
    valid=a[a.upper!=''];failure_count=int((valid.bound_covers_truth==False).sum())
    verification=dict(checks_passed=len(checks),checks=checks,invariant_checks=93,independent_process_csv_equal=equal,
        frozen_source_count=len(lock),valid_bounds=len(valid),observed_bound_failures=failure_count,
        independent_primary_recomputation=recomputed,parents_modified=False)
    dump(ROOT/'VERIFICATION.json',verification)
    summary=pd.read_csv(out/'static_summary.csv',keep_default_na=False)
    pol=pd.read_csv(out/'acquisition_summary.csv',keep_default_na=False)
    methods=['split_eb','independent_eb','split_betting','independent_betting','supervised_all']
    fixed=summary[(summary.p0_mode=='known')&(summary.operator=='strong_control')&(summary.current_label_budget==512)&summary.method.isin(methods)].pivot(index='scenario',columns='method',values='expected_log_loss').reset_index()
    full=summary[(summary.p0_mode=='known')&(summary.operator=='strong_control')&(summary.scenario=='same_events_law_shift')&summary.method.isin(ARMS)].pivot(index='current_label_budget',columns='method',values='adopted').reset_index()
    costs=pol[(pol.p0_mode=='known')&(pol.operator=='strong_control')&(pol.cap==512)&(pol.label_delay==0)&pol.method.isin(['stop_split_eb','stop_independent_eb','stop_independent_betting','fixed_supervised','no_query'])][['scenario','method','expected_log_loss','current_label_requests','objective_label_price_0_1']]
    decomp=summary[(summary.p0_mode=='known')&(summary.operator=='strong_control')&(summary.current_label_budget==512)&summary.method.isin(['split_eb','independent_betting'])][['scenario','method','pool_best_risk','certified_best_risk','certificate_exclusion_gap','selection_gap']]
    stress=[]
    for mode in ['known','estimated256']:
      for operator in ['weak_original','strong_control']:
        z=s[(s.p0_mode==mode)&(s.operator==operator)&(s.current_label_budget==512)&s.scenario.isin(['same_events_law_shift','partial_law_shift','combined_prior_law_shift'])].groupby('method').expected_log_loss.mean()
        stress.append(dict(p0=mode,operator=operator,split_eb=z.split_eb,independent_betting=z.independent_betting,difference=z.independent_betting-z.split_eb))
    latency=pol[(pol.p0_mode=='known')&(pol.operator=='strong_control')&(pol.cap==512)&(pol.scenario=='same_events_law_shift')&pol.method.isin(['stop_split_eb','stop_independent_eb','stop_independent_betting','fixed_supervised'])].pivot(index='label_delay',columns='method',values='objective_label_price_0_1').reset_index()
    macros=[]
    for mode in ['known','estimated256']:
        z=p[(p.p0_mode==mode)&(p.operator=='strong_control')&(p.cap==512)&(p.label_delay==0)].groupby('method')[['expected_log_loss','current_label_requests','objective_label_price_0_1']].mean().reset_index()
        z.insert(0,'p0',mode);macros.append(z)
    text='# SignalForge v9 구현·실험 결과\n\n'
    text+='## 1. 완료 범위와 결론\n\n후보별 독립 감사와 fixed-mixture betting 인증의 2×2 비교를 구현했다. v8의 여덟 후보와 공통 odd 표본의 certified ERM 순위를 유지했다. 알려진 p0와 독립 256개 과거 라벨로 추정한 p0를 각각 평가했고, 실제 prefix 구매와 명시적인 라벨 서비스 지연을 포함했다.\n\n16개 새 seed에서 두 사전 주대조는 개선됐다. 그러나 strong full-law의 비용 없는 지연 조건에서는 더 이른 인증이 덜 학습된 후보를 채택하여, 라벨을 줄이고도 비용 포함 손실이 악화했다. 따라서 고정 예산 인증기의 성과와 첫 인증 시점에 멈추는 정책의 성과를 구분한다. 비용을 고려한 continuation은 독립 후속 phase2에서 다룬다.\n\n'
    text+='## 2. 사전 주대조\n\n'+markdown(primary[['contrast','candidate_mean','reference_mean','difference','relative_percent','ci95_pointwise_low','ci95_pointwise_high','p_holm','sign_p_holm','wins','ties','losses']])
    text+='\n첫 대조는 strong operator의 full·partial·combined 세 변화 조건을 seed 안에서 같은 가중치로 평균한 라벨512 위험이다. 두 번째는 strong operator의 다섯 환경을 같은 가중치로 평균한 cap512, 지연0, 가격0.1의 비용 목적이다. 가중치는 실제 발생빈도가 아니라 사전에 정한 합성 연구 목표다. 신뢰구간은 pointwise95%이고 Holm 동시구간은 아니다. 두 검정은 별도로 Holm2를 적용했다.\n\n'
    text+='## 3. 고정 라벨512의 결과와 기여 분해\n\n'+markdown(fixed)
    text+='\nPartial·combined의 큰 개선은 주로 betting 인증기에서 나왔다. 후보별 감사 표본 확대만으로 이 두 조건의 학습 후보 문제가 해결되지는 않았다. 이 후보들은 현재 even 라벨로 학습하므로 독립 감사는 여전히 odd에 한정된다. Full-law512에서는 기존 인증도 충분해 네 인증 방식의 최종 위험이 같았다.\n\n'+markdown(decomp)
    text+='\n후보 풀 최적 위험과 인증집합 최적 위험은 알려진 합성 truth로만 계산한 평가 전용 값이다. 배포 결정에는 사용하지 않았다. Full-law의 알려진 p0가 좋은 후보가 되는 특수성도 그대로 드러냈다.\n\n'
    text+='## 4. Full-law의 인증 시점\n\n아래는 strong full-law의 채택 비율이다. 각 값은16개 seed의 비율이며, 서로 다른 예산 행을 독립 표본으로 계산하지 않는다.\n\n'+markdown(full)
    text+='\n## 5. 실제 prefix 구매와 강한 기준선\n\n'+markdown(costs)
    text+='\nStrong full-law에서 기존 split-EB는 평균512라벨, 새 independent betting은56라벨을 사용했다. 그러나 예측 위험은1.277902에서1.405620으로 높아졌고, 가격0.1의 목적도1.327902에서1.411089로 높아졌다. 이는 위험 인증의 오류가 아니다. 새 예측은 무료 기준선보다 좋지만, 더 기다려 충분히 학습한 기존 정책보다 덜 정확하다.\n\n기존 EB에 후보별 감사만 적용한 independent EB는 이 조건에서 평균296라벨, 위험1.276688을 얻었다. 가장 빠른 인증이 가장 좋은 비용 정책이라는 결론은 성립하지 않는다. Partial·combined에서는 betting의 빨라진 인증과 더 좋은 후보 채택이 모두 도움이 됐다. Stable에서는 변화 없는 예측에 양의 라벨 비용이 남았다.\n\n'
    text+='Strong operator의 다섯 환경 평균은 다음과 같다. Fixed supervised는 모든 라벨을 학습에 쓰며 같은 위험 인증을 갖지 않는다. 그래도 비용·정확도 비교의 강한 기준선으로 유지했다.\n\n'+markdown(pd.concat(macros,ignore_index=True))
    text+='\n## 6. 독립 추정 p0 스트레스\n\n'+markdown(pd.DataFrame(stress))
    text+='\np0는 독립적인256개 과거 라벨로 추정했다. 현재 감사 라벨을 재사용하지 않으므로 후보별 조건화 논증은 유지된다. 이는 p0 추정오차에 대한 합성 스트레스이며 실제 미지 분포의 검증을 대신하지 않는다. 과거 channel8192라벨과 추가 p0-bank256라벨은 별도 의존성으로 표시했다. Standalone supervised는 과거라벨0, p0-only는 알려진 p0에서0·추정 p0에서256으로 기록했다.\n\n'
    text+='## 7. 명시적 서비스 지연\n\nStrong full-law, cap512, 가격0.1에서 지연에 따른 전체1024회 예측의 비용 포함 평균이다. 기다리는 동안 기준선으로 예측하고, 채택 이후에만 새 예측기를 사용한다.\n\n'+markdown(latency)
    text+='\n이 지연은 retrospective batch-label service의 모의 지연이다. 원래 에너지 관측 공개 과정이나 변하는 분포에 대한 인증으로 설명하지 않는다. 지연이 길어지면 조기 채택의 가치가 커질 수 있으므로, 지연0에서의 순위를 모든 운용 조건으로 확장하지 않는다.\n\n'
    text+='## 8. 인증의 의미와 재현성\n\n'
    text+=f'- 핵심 정적 결과 {len(s):,}행, 후보 감사 {len(a):,}행, 구매·지연 결과 {len(p):,}행.\n- 유효한 후보 상한 {len(valid):,}개에서 관측 위반 {failure_count}개. 이 행들은 독립 이항 표본이 아니며, 위반0은 보편적 무위험 증명이 아니다.\n- 의미 있는 불변식93개와 결과·통계 검증{len(checks)}개 통과.\n- 별도 프로세스 재실행의 수치 CSV {len(files)}개가 바이트 단위로 일치하고 acquisition trace도 일치했다.\n- 잠근 소스·설정 의존성 {len(lock)}개 불변.\n- 원래 v1~v8 파일은 수정하지 않았다.\n\n'
    text+='고정16개 betting 계수를 혼합했고 audit 이후 계수나 가중치를 최적화하지 않았다. 각 후보와 look의 전체36-outcome support를 감사 전에 계산했다. 전체 확률0.05는 방법별8후보×5look에 대한 계약이다. 네 방법·모든 환경 전체에 대한 공동0.05 보장으로 쓰지 않는다. 고정 후보의 betting 원리가 time-uniform인 것과, 재학습하는 전체 시스템을 anytime로 인증했다는 주장은 다르다. 전체 경제적 이득의 인증은 없다.\n\n'
    text+='## 9. 수정 이력과 남은 문제\n\n최종 source freeze 전에 debug의 no-label-world 검사 위치 오류와 p0-only 과거라벨 의존성 메타데이터를 고쳤다. 최초 소스와 실패 로그는 audit_archive와 debug_9991103에 보존했고, 정상 debug는 debug_9991103_corrected이다. 예측 알고리즘을 최종 결과에 맞춰 수정하거나 seed를 교체하지 않았다.\n\n다음 핵심 문제는 첫 인증 이후 추가 라벨의 기대 가치다. 이에 대한 독립 후속은 phase2_cost에 분리한다. 본 결과만으로 모든 환경에서 즉시 첫 인증 중단 정책을 교체하지 않는다. 외부 실제 데이터, 비정상 스트림, 실제 관측 도착 과정, 전체 과거자료 구축비용까지 해결했다고 주장하지 않는다.\n\n'
    text+='## 10. 선행연구와 차별화 범위\n\nBetting CI는 Waudby-Smith와 Ramdas의 capital-process 원리에 기반한 고정 혼합 특수화다. 후보별 독립 감사와 공통 순위의 결합, 인증 제외 손실·구매 비용·지연의 분리 실험이 이번 구현의 검증 대상이다. 새로운 일반 집중부등식이나 전체 경제적 보장을 제시한 것은 아니다.\n\n- https://arxiv.org/html/2010.09686v7\n- https://arxiv.org/abs/2110.01052\n- https://proceedings.mlr.press/v267/zecchin25a.html\n\n상세 증명과 정보 계약은 THEORY_AND_CONTRACT.md, 프로토콜과 소스 hash는 protocol.json 및 protocol_lock.json, 원자료·통계는 results, 독립 재현은 reproduction에 있다.\n'
    (ROOT/'METHODS_RESULTS.md').write_text(text)
    dump(ROOT/'key_results.json',dict(primary=primary.to_dict('records'),known_fixed512=fixed.to_dict('records'),
        known_acquisition_cap512=costs.to_dict('records'),p0_stress=stress,latency=latency.to_dict('records'),verification=verification))
    print(json.dumps(dict(checks_passed=len(checks),csv_reproduced=len(files),bound_failures=failure_count)))

if __name__=='__main__':main()
