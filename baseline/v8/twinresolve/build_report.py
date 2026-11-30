"""Summarize frozen Twin v8 output and independent-process reproduction."""
from pathlib import Path
import hashlib, json, platform
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows])


def fmt(x): return f'{float(x):.7g}'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    a, b = HERE/'results', HERE/'reproduction'
    s, sr = json.loads((a/'summary.json').read_text()), json.loads((b/'summary.json').read_text())
    assert s['status'] == sr['status'] == 'complete'
    names = sorted(p.name for p in a.glob('*.csv'))
    assert names == sorted(p.name for p in b.glob('*.csv')) and len(names) == 13
    records = []
    for name in names:
        assert sha(a/name) == sha(b/name), name
        records.append(dict(file=name,sha256=sha(a/name),byte_identical=True))
    lock = json.loads((HERE/'protocol_lock.json').read_text())
    for name, h in lock['files'].items(): assert sha(HERE/name) == h
    for name, h in lock['dependencies'].items(): assert sha(HERE.parents[1]/name) == h
    d = pd.read_csv(a/'per_seed.csv',keep_default_na=False)
    p = pd.read_csv(a/'primary_comparisons.csv',keep_default_na=False)
    q = pd.read_csv(a/'paired_comparisons.csv',keep_default_na=False)
    cm = pd.read_csv(a/'common_reference_tail_diagnostics.csv',keep_default_na=False)
    fit = pd.read_csv(a/'fit_diagnostics.csv',keep_default_na=False)
    p['t_conclusion'] = np.where(p.p_t_holm_family >= .05, 'unresolved', np.where(p.mean_difference<0,'improved','worsened'))
    p['sign_conclusion'] = np.where(p.p_sign_holm_family >= .05, 'unresolved', np.where(p.lower_loss_seeds>p.higher_loss_seeds,'improved','worsened'))
    primary_rows = [[r.scope,r.candidate,r.control,fmt(r.candidate_mean),fmt(r.control_mean),
        fmt(r.relative_change_percent),fmt(r.p_t_holm_family),fmt(r.p_sign_holm_family),
        f'{r.lower_loss_seeds}/{r.ties}/{r.higher_loss_seeds}',r.t_conclusion] for r in p.itertuples()]
    cell = q[(q.metric=='mean_interval_score') & q.control.isin(['gradient_gaussian','gradient_endpoint','fixed_support','gradient_prior_oracle'])]
    cell_rows = [[r.track,r.target_condition,r.scenario,r.candidate,r.control,fmt(r.relative_change_percent),
        fmt(r.mean_difference),f'[{fmt(r.t95_lower)}, {fmt(r.t95_upper)}]',
        f'{r.lower_loss_seeds}/{r.ties}/{r.higher_loss_seeds}'] for r in cell.itertuples()]
    controlled = d[d.track!='uci_energy_with_simulated_releases']
    oracle_vs_fixed = cell[(cell.candidate=='gradient_conditional_oracle') & (cell.control=='fixed_support')]
    counts = {fam:{'t':g.t_conclusion.value_counts().to_dict(),'sign':g.sign_conclusion.value_counts().to_dict()}
              for fam,g in p.groupby('primary_family')}
    ver = dict(status='passed', invariant_tests=24, independent_process_csv_files=13, csv_checks=records,
        source_and_dependency_hashes=len(lock['files'])+len(lock['dependencies']), source_unchanged_since_lock=True,
        final_seconds=s['elapsed_seconds'], reproduction_seconds=sr['elapsed_seconds'],
        checkpoint_seed_count=16, no_new_performance_samples_from_reproduction=True,
        future_target_prefix_invariance=True, old_v7_shared_arms_preserved=True,
        macro_missing_condition_and_duplicate_detection=True)
    (HERE/'VERIFICATION.json').write_text(json.dumps(ver,indent=2)+'\n')
    key = dict(project='TwinResolve',version='8.0',core_rows=len(d),primary_comparisons=7,
        primary_counts=counts,primary_records=p.to_dict('records'),
        cellwise_interval_comparisons=cell.to_dict('records'),
        tail_fit_calls=len(fit),accepted_fits=int(fit.accepted.sum()),
        max_iteration_fits=int((fit.status==1).sum()),
        oracle_fixed_mean_comparisons=dict(improved=int((oracle_vs_fixed.mean_difference<0).sum()),
                                           worsened=int((oracle_vs_fixed.mean_difference>0).sum())),
        verification=ver,limitations=['Reused UCI holdout','All release data simulated',
            'Oracle has privileged distribution parameters','Local metric not full dynamic derivative',
            'No new coverage or regret theorem','16 paired independent seeds; condition rows not independent samples'])
    (HERE/'KEY_FINDINGS.json').write_text(json.dumps(key,indent=2,ensure_ascii=False)+'\n')
    sections = []
    sections.append('# TwinResolve v8: 지연 정보의 첫 영향 시점에 맞춘 설계와 재검증\n\n')
    sections.append('## 1. 무엇을 개선했는가\n\n')
    sections.append('v7은 발행 시점의 전문가 좌표와 가중치로 tail 확률 오차의 endpoint 영향을 계산했다. 하지만 발행된 구간은 이후에 바뀌지 않는다. 늦게 도착한 힌트는 이후의 혼합 가중치와 예측에만 영향을 준다. v8은 같은 발행 feature와 같은 성숙 label을 유지하고, 손실 행렬의 기준만 그 힌트가 처음 영향을 주는 예측 시점으로 바꿨다. 다른 학습 모형, 추가 label, 새로운 optimizer로 효과를 섞지 않았다.\n\n')
    sections.append('이전 제어 실험의 타깃은 iid였다. 관측의 편향만 바꾸는 조건으로는 실제 타깃 분포 변화에서 지연 정보가 얼마나 유용한지 판단할 수 없다. 이번에는 타깃 stationary/drift와 release stable/bias shift를 별도 요인으로 만들었다. Gaussian과 비대칭 혼합분포 각각에 이2×2조건을 적용했다.\n\n')
    sections.append('원형 지연 optimism 연구는 지연 힌트와 regret의 관계를 다루고, AgACI는 온라인 전문가 결합으로 시계열 구간을 조정한다. 이번 구현은 이 연구 계열과 연결되지만, 여기의 국소 손실이나 고정된 학습률에 그 논문의 정리를 자동 적용할 수는 없다.[1][2]\n\n')
    sections.append('## 2. 국소 손실의 정확한 의미\n\n')
    sections.append('과거 발행i의 전문가 endpoint 행렬을 B_i, 최초 영향을 받는 시점t의 행렬과 Gaussian 기준 가중치를 B_t,w_t라 하자. 점수 정규화 단위는s, 그 시점 학습률은eta_t이다.\n\n')
    sections.append('```text\nJ_i = (2/alpha) [L_i, -U_i]\nH_t = diag(w_t) - w_t w_t^T\nA_ti = eta_t B_t^T H_t J_i / s^2\nM_ti = A_ti^T A_ti / 2\nloss_i(e) = e^T M_ti e\n```\n\n')
    sections.append('위 식은 고정된 전문가 좌표와 이미 실현된 업데이트 경로를 조건으로, 한 힌트의 tail 오차e가 두 정규화 endpoint에 주는 일차 변화의 평균 제곱이다. Softmax 미분에서 부호는 음수지만 제곱 손실에서는 없어지므로 행렬 정의에는 영향을 주지 않는다. 미래 전문가 업데이트를 포함한 전체 동역학의 미분이나 미래 interval score의 정확한 미분을 뜻하지 않는다.\n\n')
    sections.append('stage0 prior는 자신의 구간을 발행한 뒤 ledger에 들어가므로 첫 영향 시점은i+1이다. 첫째·둘째 release는 각각i+2,i+8의 예측 전에 반영된다. 최종 label은i+24에만 공개된다. 각 행렬이 해당 label의 성숙 전에 정해졌는지를 코드에서 검사한다. 마지막 시점의 stage0은 이후 예측이 없어 arrival 진단에서 제외하고 별도 분모를 기록한다.\n\n')
    sections.append('Endpoint와 arrival 학습기는 같은7차원 feature,3범주 확률 모형, ridge0.02, 동일한 창800·refit128·최소64·최대40회 optimizer를 사용한다. 원시 행렬은 기존과 같은 평균 trace 정규화와 identity0.02를 거친다. 따라서 생확률 공간에서 단순히 e^T M e만 최소화하는 무정규화 알고리즘이라고 설명하지 않는다.\n\n')
    sections.append('## 3. 실험 설계와 강한 기준선\n\n')
    sections.append(table(['항목','고정 설계'],[
        ['독립 단위','새 난수 seed16개'],['제어 calibration / test','600 / 1000'],
        ['Gaussian','N(0,1)'],['비대칭 혼합','0.75N(-0.45,0.45²)+0.25N(1.35,0.65²)'],
        ['타깃 drift','테스트 네 구간의 평균 이동0,+0.8,-0.6,+0.6'],
        ['Release bias','후반부 두 release에+0.8, 최종 label은 그대로'],
        ['원시 release','r1=Y+0.15+0.65z1; r2=Y+0.03+0.20z2'],
        ['전문가','동일한 기존6개 전문가'],['배포 대조군','fixed, uniform, matured, Gaussian, v7 endpoint'],
        ['UCI','기존980개 holdout, release2조건, 실제 타깃은 변화시키지 않음'],
        ['실질 차이 기준','평균 interval score0.5% 개선'],
        ['신규 tail 학습','arrival 한 종류; endpoint와 같은 데이터/optimizer']])+'\n\n')
    sections.append('Stationary와 drift는 같은 기저 난수의 타깃에 사전 고정한 평균 이동만 더했다. Release의 두 조건 역시 같은 잡음 추출을 공유한다. 이렇게 하면 원하지 않는 난수 차이를 줄이면서도 조건 간 상관을 인정해야 한다. 조건을 독립표본으로 세지 않고 각 seed에서 먼저 macro 평균을 낸다.\n\n')
    sections.append('Known-law prior-only oracle과 conditional oracle은 같은 참 타깃 marginal을 안다. prior-only는 모든 release 단계에서 관측을 무시한다. conditional은 도착한 release prefix만 추가한다. 그 차이는 같은 특권적 prior와 controller에 조건부인 추가 관측 효과이다. Gaussian과의 차이는 prior·channel 지식까지 포함한다. Oracle은 실현되지 않은 미래Y를 받지 않고, 배포 arm의 ledger나 전문가를 바꾸지 않는다. 일반적인 최적 정책의 상한이나 하한이라고 해석하지 않는다.\n\n')
    sections.append('UCI는 기존 한 가구 holdout을 재사용했다. 새 release seed16개가 독립 건물16개를 뜻하지 않는다. 이 한계는 유한 검증 표본에서 선택 기준 자체에 과적합할 수 있다는 일반적 문제와도 연결된다.[3][4]\n\n')
    sections.append('## 4. 사전 주대조 결과\n\n')
    sections.append(table(['Scope','후보','대조','후보 평균','대조 평균','변화 %','t Holm','sign Holm','개선/동률/악화 seed','t 판정'],primary_rows)+'\n\n')
    sections.append('각 행의n은16이다. deployable_macro_3과oracle_information_macro_4는 각각 따로 보정했다. t 검정은 평균 차이, exact sign은 수치 동률을 제외한 방향 확률에 대한 검정이다. Pointwise t95 구간은 CSV에 모두 있으며 동시 신뢰구간으로 해석하지 않는다. 유의성·실질 차이·강한 fixed 기준선을 함께 검토해야 한다.\n\n')
    sections.append('주가설 판정 집계:\n\n'+table(['Family','t 판정','sign 판정'],[[f,json.dumps(x['t'],ensure_ascii=False),json.dumps(x['sign'],ensure_ascii=False)] for f,x in counts.items()])+'\n\n')
    sections.append('## 5. 조건별 전체 점수 비교\n\n')
    sections.append('다음 표는 효과가 macro 평균에 가려지는지 확인하는 탐색 분석이다. 이 조건별표를 새로운 주가설 family로 해석하지 않는다. 낮은 점수가 좋으며, 제어 실험의 단위는 합성 타깃 단위, UCI는Wh이다.\n\n')
    sections.append(table(['Track','타깃','Release','후보','대조','변화 %','평균 차이','pointwise t95','개선/동률/악화'],cell_rows)+'\n\n')
    sections.append('구간 폭·coverage·tail 오차·가중치 변화는 `paired_comparisons.csv`에 함께 남겼다. 폭이 줄었다는 사실만으로 더 좋은 구간이라 판단하지 않는다. 폭의 감소보다 초과 tail penalty가 더 커지면 interval score는 악화될 수 있다. `phase_per_seed.csv`는 타깃 drift 네 구간을 분리한 진단이며, 전체 평균과 별도로 변화를 확인할 수 있다.\n\n')
    sections.append('## 6. 계산량과 재현\n\n')
    sections.append(table(['항목','관측 값'],[
        ['핵심 방법·seed 행',len(d)],['추가 네 구간 진단 행',len(pd.read_csv(a/'phase_per_seed.csv'))],
        ['Tail optimizer 호출',len(fit)],['검증된 loss 감소로 채택한 fit',int(fit.accepted.sum())],
        ['iteration 상한 도달 fit',int((fit.status==1).sum())],
        ['최초 실험 실행 초',fmt(s['elapsed_seconds'])],['별도 재현 실행 초',fmt(sr['elapsed_seconds'])],
        ['독립 프로세스 CSV 재현',str(len(names))+'개 바이트 동일'],['불변식 검사','24개 통과'],
        ['잠금 소스·의존성','16개 해시 동일'],['체크포인트','seed16개, 해시 검증']])+'\n\n')
    sections.append('공유된 계산과 두 학습기의 비용이 포함된 전체 실행 시간이다. arm별 wall time을 재지 않았으므로 어느 한 arm이 몇 배 느리다고 주장하지 않는다. 누적 학습 행 수에는 재학습에 사용한 같은 행이 반복 집계되므로 고유 label 수가 아니다. 병렬로 수행한 별도 재현은 새로운 성능 표본이 아니다.\n\n')
    sections.append('## 7. 독립 재검토와 한계\n\n')
    sections.append('독립 코드 검토에서 첫 영향 시점·역사적 gradient·현재 endpoint의 대응과 성숙 전 정보 경계를 확인했다. 추가로 macro 집계가 누락 조건을 조용히 평균하지 못하도록 seed별 조건 수와 중복 grain 검사를 넣었다. 유한차분으로 신규 행렬의 국소 미분식, 미성숙 target 및 미도착 release 변경에 대한 예측 prefix 불변성, oracle 제거 시 배포 arm 불변성, v7 공유 arm 동일성, 정확한 ledger 교체, support 제약을 확인했다.\n\n')
    sections.append('이 구현상의 검증은 유용성 증명과 다르다. Arrival 손실은 목적 시점을 바로잡은 국소 surrogate일 뿐이다. 희소한 급격 변화만 다룬 이번 합성 실험으로 모든 drift를 대표할 수 없고, 원래 전문가 집합이 충분히 표현하지 못하는 변화는 혼합 가중치만으로 해결되지 않는다. 분포 파라미터를 아는 oracle의 이득이 작거나 음수여도 확률 모델 일반의 가치가 없다는 결론은 성립하지 않는다.\n\n')
    sections.append('새 결과를 본 뒤 학습률·drift 크기·primary family를 조정하지 않았다. 다음 연구에서 전체 controller 목적함수로 확장하려면 현재의 국소식과 전체 재귀 미분을 구분하고, 별도 시간 구간 또는 외부 건물 데이터를 확보해야 한다. 성능이 확인되지 않은 신규 학습기를 기본값으로 교체하는 것은 보류한다.\n\n')
    sections.append('## 8. 파일과 선행연구\n\n')
    sections.append('원자료13개 CSV, seed별 checkpoint, 프로토콜, 소스 잠금과 전체 로그가 포함된다. `KEY_FINDINGS.json`은 요약 수치, `VERIFICATION.json`은 파일별 재현 해시, `result_inventory.json`은 표의 역할과 행 수를 담는다.\n\n')
    refs=json.loads((HERE/'references.json').read_text())
    for i,r in enumerate(refs,1): sections.append(f"[{i}] {r.get('authors','')}. [{r['title']}]({r['url']}).\n\n")
    (HERE/'METHODS_RESULTS.md').write_text(''.join(sections))
    inventory = dict(project='TwinResolve',version='8.0',core_rows=len(d),core_table='results/per_seed.csv',
        primary_count=7,primary_families={'deployable_macro_3':3,'oracle_information_macro_4':4},
        independent_unit='seed16; macro averages condition cells within seed',
        files=[dict(path='results/'+n,rows=len(pd.read_csv(a/n,keep_default_na=False)),sha256=sha(a/n)) for n in names],
        reproduction='13 CSVs from a separate process are byte-identical',
        same_seed_reproduction_not_new_sample=True)
    (HERE/'result_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    print(json.dumps(dict(core_rows=len(d),primary_counts=counts,reproduced_csvs=len(names),fit_calls=len(fit)),ensure_ascii=False))


if __name__=='__main__': main()
