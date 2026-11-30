"""Read completed locked results, verify reproduction, and report all arms."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import hashlib,json,platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy,sklearn
from run import hashes,NUMERIC

HERE=Path(__file__).resolve().parent

def main():
    cfg=json.loads((HERE/'protocol.json').read_text());lock=json.loads((HERE/'protocol_lock.json').read_text())
    current=hashes();assert all(current[k]==lock[k] for k in current)
    out=HERE/'results';repro=HERE/'reproduction';first=cfg['seeds'][0]
    identical={name:(out/'checkpoints'/str(first)/name).read_bytes()==(repro/'checkpoints'/str(first)/name).read_bytes() for name in NUMERIC}
    assert all(identical.values())
    d=pd.read_csv(out/'per_seed.csv');ph=pd.read_csv(out/'phase_per_seed.csv');diag=pd.read_csv(out/'diagnostics.csv')
    fits=pd.read_csv(out/'distribution_fits.csv');primary=pd.read_csv(out/'primary_comparisons.csv')
    assert sorted(d.seed.unique())==cfg['seeds'];assert len(d)==16*10*13
    assert d[['mean_interval_score','coverage','mean_width']].notna().all().all()
    assert d.support_violation_rate.max()==0
    assert diag[['ledger_error','policy_ledger_error','max_kkt_violation']].max().max()<1e-7
    assert diag.max_expected_score_change.max()<1e-7
    nonconverged=fits[(fits.model=='latent')&(~fits.fit_success)]
    nonconverged.to_csv(HERE/'NONCONVERGED_FITS.csv',index=False)
    failures=fits[(fits.model=='latent')&(fits.failed_starts>0)]
    failures.to_csv(HERE/'FAILED_OPTIMIZER_STARTS.csv',index=False)
    verification=dict(status='passed',source_and_parameter_lock_matches=True,independent_process_reproduction=identical,
        first_reproduced_seed=first,n_methods=13,n_primary_performance_rows=len(d),n_phase_rows=len(ph),
        tests_log_sha256=hashlib.sha256((HERE/'TESTS.log').read_bytes()).hexdigest(),
        maximum_ledger_error=float(diag.ledger_error.max()),maximum_policy_ledger_error=float(diag.policy_ledger_error.max()),
        maximum_kkt_violation=float(diag.max_kkt_violation.max()),maximum_expected_score_change=float(diag.max_expected_score_change.max()),
        support_violation_rate=float(d.support_violation_rate.max()),nonconverged_selected_fit_rows=len(nonconverged),
        fit_rows_with_any_failed_start=len(failures),optimizer_failure_rows_preserved=True,
        final_seed_count=len(d.seed.unique()),external_unit='one household and two fixed calendar blocks; release-seed uncertainty only',
        actual_release_archive=False,formal_coverage_guarantee=False,
        runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
    (HERE/'VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')
    selected=json.loads((HERE/'selected_parameters.json').read_text())
    aggregate=d.groupby(['track','method'])[['mean_interval_score','coverage','coverage_error_abs','mean_width','lower_miss_rate','upper_miss_rate']].mean().reset_index()
    aggregate.to_csv(HERE/'TRACK_SUMMARY.csv',index=False)
    # Preserve all cell/phase directions; these are descriptive repeated slices.
    comparison=[]
    for (track,condition,scenario,phase),g in ph.groupby(['track','condition','scenario','phase']):
        for candidate,reference in [('ar1_guarded','latent_direct'),('ar1_calibrated','ar1_direct'),('ar1_direct','latent_hull')]:
            a=g[g.method==candidate].set_index('seed');b=g[g.method==reference].set_index('seed')
            delta=a.mean_interval_score-b.mean_interval_score
            comparison.append(dict(track=track,condition=condition,scenario=scenario,phase=phase,candidate=candidate,reference=reference,
                candidate_mean=float(a.mean_interval_score.mean()),reference_mean=float(b.mean_interval_score.mean()),
                relative_change_percent=float(100*delta.mean()/b.mean_interval_score.mean()),
                n_seed_pairs=len(delta),worse_seed_count=int((delta>1e-12).sum()),better_seed_count=int((delta<-1e-12).sum())))
    slices=pd.DataFrame(comparison);slices.to_csv(HERE/'PHASE_COMPARISONS.csv',index=False)
    cells=d[(d.track=='external')&d.method.isin(['latent_hull','latent_direct','ar1_direct','ar1_calibrated','ar1_guarded'])]
    cells=cells.groupby(['condition','scenario','method'])[['mean_interval_score','coverage','coverage_error_abs','mean_width']].mean().reset_index()
    meta=json.loads((out/'external_metadata.json').read_text())
    text='''# TwinResolve v10 방법과 결과\n\n## 판정 범위\n\n이 실험은 분포 모형의 간소화, 행동공간 확장, 지연된 꼬리 calibration을 분리해 비교한다. 기존 미래 조건화, signed interval score, 동일 expert bank는 유지했다. Gaussian direct quantile은 기존 v9의 강한 비교 방법이다. AR1 자체나 Kalman filtering, empirical quantile을 새 알고리즘이라고 주장하지 않는다.\n\n실제 UCI235 한 가구 전력 정답에 가상 provisional release를 붙였다. 실제 provisional archive나 운영 검증은 없다. 두 시간블록은 동일 가구의 겨울과 여름이며, 16개 시드의 외부 불확실성은 이 고정 정답 경로에서 release 난수만 바뀌는 조건부 불확실성이다. 지역이나 가구 모집단으로 확장할 수 없다.\n\n## 사전 고정한 설계\n\n- 최종 시드는 45103+137i, i=0..15이다. 개발은 65103, 65240, 65377, 65514를 사용했다.\n- Tetouan은 프로젝트의 앞선 Market 실험 노출을 고려해 전부 개발용이다.\n- 외부 최종은 2009-02-15 및 2010-07-01 00:00부터 각각 연속 600시간 origin이다. 2009 블록의 base model은 2007년, 2010 블록은 2007–2008년 자료로만 fit했다.\n- 정답은 해당 한 시간의 60개 완전한 분별 Global_active_power 평균(kW)이다. 불완전 시간은 결측으로 남기고 시간축을 압축하지 않는다. 예측 입력 전력은 origin t−24까지이며 다른 전기 센서나 기상은 사용하지 않는다.\n- 명목 coverage .8, 실용 향상 .5%, track별 사전 primary 4개이다. 반복 조건을 시드 안에서 평균낸 후 n16으로 paired t/sign 검정을 하고 각각 Holm 보정했다. .5% 주장은 candidate−.995 reference의 Bonferroni 동시 95% 구간 상한으로 판단한다.\n\n## 초기 정보와 지연 계약\n\n평가 clock0에서 calibration은 origin−25까지 완전히 관측되어 있다. 이전 24개 gap origin을 내부 초기화 구간으로 처리해, clock0까지 이미 도착한 2/8시간 release를 필터와 공통 기준선에 반영한다. gap의 정답도 issue+24가 될 때만 들어간다. 초기화 중 계산한 interval은 당시 실제로 발행한 예측이라고 주장하지 않으며 평가하지 않는다. 각 평가시점에서 t−24보다 늦은 정답을 변경해도 이전 예측이 바뀌지 않는 불변식 테스트를 통과했다.\n\n## 방법의 차이\n\n1. latent: v9 Gaussian latent AR1+독립 outcome noise의 likelihood를 유지하고 두 deterministic initial starts, maxiter500으로 최적화를 안정화했다. 선택된 fit과 실패한 start를 모두 기록한다.\n2. ar1: 중심화 OLS로 rho와 innovation variance를 fit하고 R=0으로 둔다. rho 범위는 공통으로 [0,.995]다. 동일한 2/8시간 noisy release 동화와 24시간 final update 및 matured release-bias adaptation을 그대로 사용한다. 이 비교는 분포 모형뿐 아니라 OLS 대 제한된 두-start likelihood 추정 규칙 차이도 포함하므로, R만 제거한 순수 인과효과라고 해석하지 않는다.\n3. hull/direct: 두 모형 모두 공통 expert hull의 Gaussian expected interval score 최소화와 비제약 lower-truncated Gaussian quantile을 각각 낸다. hull 결과는 원래 Gaussian 기준점보다 plug-in expected score가 증가하지 않아야 한다. 실제 손실 감소 보장은 아니다.\n4. empirical tail calibration: 과거600 중 앞300으로 fit하고 뒤300의 지연 예측에서 처음24개를 뺀 표준화오차를 초기 자료로 사용한다. rolling256 오차의 .1/.9 경험 분위수로 비대칭 endpoint를 만들고, 발행된 분포의 실제 오차는 정답이 24시간 뒤 성숙한 후에만 추가한다.\n5. calibrated: Gaussian direct endpoint와 empirical endpoint를 개발에서 고른 strength로 섞는다. guarded는 이 calibrated endpoint와 기존 Gaussian 기준선의 고정 convex blend다. 이 empirical 절차에 exchangeability나 formal coverage 보장을 부여하지 않는다. 과거 calibration 오차를 만들 때의 모형은 300개로 fit하지만 실제 평가 모형은 600개로 fit하므로 추정 오차 분포가 정확히 같지도 않다. 이 차이와 시간 의존성 때문에 empirical calibration은 검증 대상이지 자동 보장이 아니다.\n\n'''
    text+=f"개발 선택값은 strength={selected['strength']}, step={selected['step']}, 사전 feasibility 충족={selected['selection_feasible']}이다. 전체 개발 grid는 selected_parameters.json과 development/development_grid.csv에 보존했다. 선택 기준은 각 track coverage 오차가 AR1 direct보다 .005를 넘게 나빠지지 않고, 첫 절반 정규화 score가 AR1 direct보다 1%를 넘게 나빠지지 않는 후보 중 평균 정규화 score가 가장 작은 값이다. Final 결과를 본 뒤 값을 바꾸지 않았다.\n\n"
    text+='## Primary 결과\n\n'+primary[['scope','candidate','reference','candidate_mean','reference_mean','relative_change_percent','p_t_holm','wins','losses','practical_simultaneous95_high','practical_confirmed']].to_markdown(index=False)+'\n\n'
    text+='## 모든 방법의 score, coverage, 폭\n\n'+aggregate.to_markdown(index=False)+'\n\n'
    text+='## 외부 블록과 release 조건\n\n'+cells.to_markdown(index=False)+'\n\n'
    text+='## 초기/후기 실패와 과도한 요약 방지\n\n전체 phase 비교는 PHASE_COMPARISONS.csv에 보존했다. 아래는 guarded가 강한 latent direct 기준선보다 나빠진 평균 phase만 추린 사후 진단이다. 중복 first24/first120/firsthalf와 두 release 시나리오의 shift 이전 구간은 독립 반복이 아니다. 이 표로 gate를 다시 맞추지 않았다.\n\n'
    bad=slices[(slices.candidate=='ar1_guarded')&(slices.relative_change_percent>0)]
    text+=bad.to_markdown(index=False) if len(bad) else '해당 평균 phase 손해는 관측되지 않았다. 개별 시드 안전성을 보장하지 않는다.'
    text+='\n\n## 검증과 실패 보존\n\n'+json.dumps(verification,ensure_ascii=False,indent=2)+'\n\n'
    text+='초기 debug의 수치적 support 경계 오류는 audit_archive/pre_support_guard에 원소스와 로그를 보존했다. 혼합 endpoint가 공유 support보다 몇 ulp 아래로 내려가면 expected-score 함수가 거부하던 문제였다. 실제 발행 interval을 바꾸지 않고, 기대손실 평가 인수에만 기존 v5와 같은 64eps 허용범위 검사를 적용했다. material support 위반은 여전히 오류로 처리한다.\n\n'
    text+='## 기록과 재현\n\nprotocol_lock.json은 자체 소스, v2–v9 동결 의존 코드, 원자료 SHA256, 선택 calibration 값, 전처리된 입력과 base model을 모두 고정한다. results/per_seed.csv가 모든 시드/조건/방법 원시 지표, phase_per_seed.csv가 기간별 지표다. 첫 최종 시드의 endpoint/분포 trace는 압축 CSV로 보존하고, 별도 프로세스에서 재실행한 numerical checkpoint 파일은 바이트 단위로 일치했다. 최종 소스는 수정하지 않았다.\n\n'
    text+='## 선행 자료\n\n- UCI235 공식 자료/단위/결측 설명: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption , DOI https://doi.org/10.24432/C58K54\n- Flaspohler et al., Online Learning with Optimism and Delay, ICML2021: https://proceedings.mlr.press/v139/flaspohler21a.html\n- Gneiting and Raftery, Strictly Proper Scoring Rules, Prediction, and Estimation, JASA2007: https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf\n\n새 방법론의 검증 단위는 이 조합의 정보 계약과 원인 분리 및 실제 성능이다. 기존 개념의 새 이름이나 평균 우위만으로 일반 이론을 주장하지 않는다.\n'
    (HERE/'METHODS_RESULTS_KO.md').write_text(text)
    print(json.dumps(verification,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
