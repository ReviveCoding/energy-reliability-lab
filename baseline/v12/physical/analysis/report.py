"""Read locked outputs and write human-facing reports; no experiment mutation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,sys
from pathlib import Path
import pandas as pd,numpy as np
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE));import run
def table(d):
    def fmt(x):
        if isinstance(x,(float,np.floating)):return f'{x:.8g}'
        return str(x).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(map(str,d.columns))+' |','| '+' | '.join(['---']*len(d.columns))+' |']+['| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None)])
def main():
    run.validate_lock();cfg=json.loads((HERE/'protocol.json').read_text());out=HERE/'results'
    rows=pd.read_csv(out/'per_seed.csv');pr=pd.read_csv(out/'primary_comparisons.csv');cert=pd.read_csv(out/'certificates.csv');ca=pd.read_csv(out/'independent_calibration.csv')
    selected=json.loads((HERE/'SELECTED_PARAMETERS.json').read_text());verification=json.loads((HERE/'VERIFICATION.json').read_text());assert verification['passed']
    primary=pr.set_index('id');decisions={}
    for contract,ident in [('iid','iid_focused_vs_family'),('correlated','corr_focused_vs_family')]:
        r=primary.loc[ident];decisions[contract]=dict(promote=bool(r.practical_confirmed and r.p_t_holm<.05),reference=r.reference,candidate=r.candidate,contract='fixed12point menuMSE; independent Gaussian audit assumptions only',production_deployment=False)
    run.write_json(HERE/'DECISION.json',decisions)
    scopes={};continuous=[];slices=[]
    for contract,modes,candidate,reference in [('iid',['gaussian_nominal','gaussian_scale150'],'selected_iid','target108_joint'),('correlated',['gaussian_correlated'],'selected_corr','target72_block6')]:
        q=rows[rows.noise_mode.isin(modes)];scopes[contract]=q.groupby('method').response_mae_kwh.mean().to_dict()
        pivot=q.pivot(index=['seed','mechanism','cell','noise_mode'],columns='method',values='response_mae_kwh');delta=pivot[candidate]-pivot.frozen_base
        continuous.append(dict(contract=contract,cases=len(delta),continuous_MAE_harm_cases=int((delta>1e-12).sum()),maximum_MAE_harm=float(delta.max())))
        p=q.pivot_table(index='cell',columns='method',values='response_mae_kwh')
        for cell in p.index:slices.append(dict(contract=contract,cell=cell,candidate_MAE=p.loc[cell,candidate],reference_MAE=p.loc[cell,reference],relative_change_percent=100*(p.loc[cell,candidate]/p.loc[cell,reference]-1)))
    cert2=cert[cert.noise_mode=='gaussian_correlated'].groupby('method').agg(n=('accepted','size'),accepted=('accepted','sum'),lambda_mean=('deployed_lambda','mean'),harm=('harmful_adoption','sum'),contract_valid=('certificate_assumptions_satisfied','all')).reset_index()
    cal=ca[((ca.noise_mode=='gaussian_correlated')&ca.method.isin(['block36','block72','selected_corr72']))|((ca.noise_mode=='gaussian_nominal')&ca.method.isin(['joint36','selected_iid36']))]
    findings=dict(project='PhysicalTwin-Audit',version='v12',completed=True,selected=selected,primary_comparisons=pr.to_dict('records'),decisions=decisions,
        means_by_contract=scopes,continuous_domain_harm=continuous,verification=verification,
        novelty='pre-audit candidate-family reduction and focused alpha budget; existing t and Bonferroni theory, no new theorem',
        calibration='fresh seed1297401 and20000trials; not reused v11 evidence',postfinal_retuning=False)
    run.write_json(HERE/'KEY_FINDINGS.json',findings)
    ps=pr[['id','candidate_mean','reference_mean','relative_change_percent','ci95_low','ci95_high','p_t_holm','wins','losses','practical_confirmed']]
    lines=['# PhysicalTwin-Audit v12 결과','',
        '## 결론','',
        f"IID 신규 집중 인증 채택 판정은 {decisions['iid']['promote']}, 상관 Gaussian 판정은 {decisions['correlated']['promote']}다. 이는 실험상 정책 채택 판정이며 실제 장비 배포가 아니다. 각각 v11의 같은 총144 pair 정책을 기준으로1%실용 개선과 사전 Holm 기준을 확인했다.",'',
        'source prior를 더 복잡하게 만들지 않았다. target-only 예산의 장점을 유지하고, 감사 전에 full-target gray7 하나를 지정하거나 네 후보의 오류 예산을 .1/.7/.1/.1로 나누어 검정력을 집중하는 방법을 비교했다. 개발에서 IID와 상관 조건 모두 singleton이 선택됐다. 새 최종16개 seed에서 이 선택을 바꾸지 않았다.','',
        '## 사전 설계와 공정한 비교','',
        '모든 menu는 기존12점이며 가중치는 균일하다. 새 정책은 기존 네 후보로 계산한 측정 allocation을 그대로 사용한다. 따라서 계측 도메인이나 측정 비용을 몰래 바꾸지 않는다. singleton은 audit 전에 full-target gray7을 한 개 지정하고 나머지 세 후보의 audit 선택권을 포기한다. 선택권 감소와 더 작은 임계값의 tradeoff가 새 비교의 대상이다.','',
        'IID는 target108+audit36=144 pair를 유지한다. 상관 조건은 target72+audit72=144 pair다. 같은 target72/target36 후보 및 같은 menu의 block3와 block6도 추가했다. 두 정책의 후보 예측 hash는 전부 동일하다. block3는72+36=108 pair, block6는72+72=144 pair여서 이 대조는 추가36 audit pair의 효과이며 비용 일치 실험은 아니다. 기존 legacy144와 target108+audit36도 보존했다.','',
        '한 pair는 두 physical rollout이다. source72가 필요한 legacy는 실제 정책 비용에 source72를 포함한다. unchecked72/108/144는 gray7 제약모형을 그대로 사용하며 별도 audit만 생략한 강한 정확도 대조다.','',
        '| 같은 총예산 비교 | 후보 | 기준 | 총 pair |','|---|---|---|---:|','| IID 집중 검정 | target108 singleton+audit36 | target108 네 후보 joint+audit36 | 양쪽144 |','| 상관 집중 검정 | target72 singleton+audit72 | target72 네 후보 block6+audit72 | 양쪽144 |','',
        '| 반복 수 분리 비교 | fit 후보 | audit | 총 pair |','|---|---|---:|---:|','| block3 | 동일 target72와 target36의 gray4/7 |12점×3=36 |108 |','| block6 | 동일 target72와 target36의 gray4/7 |12점×6=72 |144 |','',
        '## 인증 수식과 범위','',
        r'고정된 correction d와 menu 가중치 w에 대해 B=Σwᵢdᵢ², g=Σwᵢdᵢ(μᵢ−rᵢ)로 두면 실제 menu MSE 차이는 Bλ²−2gλ이다. 독립 감사에서 g의 하한 L을 만들고 λ=clip(L/B,0,1)를 선택한다. Bλ²−2Lλ<−10⁻⁵인 경우만 반영한다. L≤g인 사건에서 모든 선택 λ의 고정 menu 상대 MSE 보증이 성립한다.','',
        'IID는 독립·등분산 Gaussian 감사의 미지 공통분산을 pooled 추정하고 df24를 쓴다. block은 서로 독립인12차원 Gaussian 반복 vector를 가정하며 vector 내부 상관은 임의여도 된다.3회/6회 vector는 df2/5다. singleton은 t(1−.025,df), 가중 네 후보는 t(1−.025wₖ,df)를 사용하며 오류 예산 합은 .025다. 이 t·Bonferroni 원리는 기존 방법론이다. 연속 도메인 MAE, 임의 꼬리분포, 장비 안전의 보증으로 확대하지 않는다.','',
        '## 개발 선택','',table(pd.DataFrame(selected['selection_scores'])),'',
        '개발 seed는1280103+137i, i=0..3이다. 개발 기준은 지정 noise scope와12셀에서의 연속 response MAE 평균이다. 최종 seed는1290103+137i, i=0..15이며 source·protocol·선택값·precheck와 의존성 hash를 최종 전에 고정했다.','',
        '## 사전 지정 최종 비교','',table(ps),'',
        '낮은 MAE가 좋다. 모든 CI는 차이의 pointwise95%구간이다. 실용 판정에는 candidate−.99reference의 family-Bonferroni 단측95%상한과 Holm t<.05를 함께 썼다. IID2개와 correlated3개 family 내부를 따로 보정했고 두 family 전체의 공동FWER를 주장하지 않는다. t/sign 검정의 표본단위는 셀을 먼저 평균한16개 seed다.','',
        '## 조건별 성능과 연속 도메인 손해','',table(pd.DataFrame(slices)),'',table(pd.DataFrame(continuous)),'',
        '위 연속 MAE 손해 건수는 frozen physics 대비 평가다. 인증의 harmful_adoption은 고정 menu MSE 기준이므로 두 수치가 달라도 모순이 아니다. 실제 결과에서 손해가0인 구간도 모든 새 도메인에서 무손해임을 뜻하지 않는다. unchecked 대조와의 성능·측정비 차이는 primary 및 per_seed 원자료에 보존했다.','',
        '## 상관 조건 채택률','',table(cert2),'',
        '## 새 calibration','',table(cal[['noise_mode','method','geometry','independent_trials','failure_rate','accepted_rate','harm_rate','harm_cp95_high']]),'',
        '고정 기하에 새 seed1297401을 사용해 noise별20000회 실행했다. beneficial,near_zero,adversarial을 모두 확인한다. 세 truth geometry는 같은 noise와 event를 공유하므로 독립 event 시행 수를 세 배로 세지 않는다. 명목 .025는 확률 상한이며 유효 계약에서도 드문 실제 harm이 가능하다. correlated에서 pooled IID 방법의 결과는 가정 위반 대조이며 유효한 인증으로 보고하지 않는다. t4는 모든 Gaussian 계약 밖의 stress 결과다.','',
        '상관 조건에서 block72 네 후보의 event failure .675%가 singleton의2.310%로 증가했다. beneficial 채택은65.645%에서80.745%로 증가했지만, near_zero harm도 .395%에서1.380%, adversarial harm도 .285%에서1.095%로 증가했다. 둘 다 같은 명목2.5%계약을 만족하는 설계지만, 보수성을 줄인 성능 향상을 실제 희귀 손해 확률까지 감소한 것으로 해석하면 안 된다.','',
        '## 검증과 재현','',
        f"검증 {verification['n_checks']}개 통과. 원시 성능 {len(rows)}행, certificate {len(cert)}행이다. 같은후보 block3/6, 정책별 구매수, 제약·anchor, 감사 전 계획·모형 lock, 미구매 감사값 poison 불변성과 truth/test 제외 API, seed 단위 통계와 Holm, 첫 최종 seed와 새 calibration의 독립 과정 재현을 확인했다. 최종 결과를 보고 parameter를 바꾸지 않았다.",'',
        '## 근거 문헌','',
        '- NIST, Confidence Limits for the Mean: https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm',
        '- Wasserman and Roeder, Weighted Hypothesis Testing,2006: https://www.stat.cmu.edu/tr/tr830/tr830.pdf','',
        '본 실험의 수치 근거는 results/per_seed.csv, primary_comparisons.csv, certificates.csv, candidate_bounds.csv, audit_plans.csv, query_ledger.csv.gz, policy_footprints.csv.gz와 independent_calibration.csv다.','']
    (HERE/'REPORT_KO.md').write_text('\n'.join(lines))
    (HERE/'REPRODUCE.md').write_text('''# PhysicalTwin-Audit v12 재현

기존 결과는 덮어쓰지 않는다. 원본 v1-v11과 v12 scientific source의 hash는 protocol_lock.json에 있다. Python3.12와 RUN.json의 numpy/pandas/scipy 버전을 사용한다. CPU1, 모든 BLAS/OpenMP thread1이다.

빈 결과 경로를 가진 보존 작업 사본에서 실행한 순서:

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B v12/physical/verify.py --phase pre
python -B v12/physical/run.py --phase development
python -B v12/physical/run.py --phase lock
python -B v12/physical/run.py --phase final
python -B v12/physical/run.py --phase reproduce_first
python -B v12/physical/verify.py --phase final
python -B v12/physical/analysis/report.py
```

개발 선택은 다시 고르는 실험이 아니라 저장 SELECTED_PARAMETERS.json과 일치하는지 확인한다. 원래 final은16seed다. reproduction_first는1seed와 전체 새 calibration을 재현하며 n1통계 검정을 생성하지 않는다. 타깃·감사·계측장부는 정책별로 나눠 저장하고 공통난수 공유를 독립표본으로 추가하지 않는다.
''')
    print(json.dumps(dict(report=str(HERE/'REPORT_KO.md'),decisions=decisions)),flush=True)
if __name__=='__main__':main()
