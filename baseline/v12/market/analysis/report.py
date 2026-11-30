"""Produce the v12 readout from immutable experiment outputs."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,sys,platform
from pathlib import Path
import numpy as np,pandas as pd,scipy,sklearn
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE));import run
def table(d):
    def fmt(x):return f'{x:.8g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(map(str,d.columns))+' |','| '+' | '.join(['---']*len(d.columns))+' |']+['| '+' | '.join(fmt(v) for v in row)+' |' for row in d.itertuples(index=False,name=None)])
def write(name,obj):(HERE/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def main():
    assert run.hashes()==json.loads((HERE/'protocol_lock.json').read_text())
    out=HERE/'results';cfg=json.loads((HERE/'protocol.json').read_text());selection=json.loads((HERE/'selected_parameters.json').read_text());verification=json.loads((HERE/'VERIFICATION.json').read_text());assert verification['passed']
    rows=pd.read_csv(out/'per_seed.csv');states=pd.read_csv(out/'state_per_seed.csv');pr=pd.read_csv(out/'primary_comparisons.csv');decision=json.loads((out/'decision.json').read_text());gates=pd.read_csv(out/'gates.csv')
    means=rows.groupby('method').primary_loss.mean().sort_values();fold=rows.pivot_table(index='fold',columns='method',values='primary_loss')
    st=states.pivot_table(index=['fold','state_name'],columns='method',values='conditional_loss');st['selected_vs_full_percent']=100*(st.selected_policy/st.legacy_full-1)
    meta=[]
    wall={f"{x['fold']}_seed{x['seed']}":x['seconds'] for x in json.loads((out/'PROGRESS.json').read_text())}
    for f in sorted((out/'checkpoints').glob('*/metadata.json')):
        a=json.loads(f.read_text());b=a['method'];meta.append(dict(checkpoint=f.parent.name,bank_seconds=a['bank_seconds'],before_prediction_archive_seconds=a['total_seconds'],checkpoint_wall_seconds=wall[f.parent.name],frozen_v11_study_seconds=b['original_v11_study_seconds'],expanded_fit_origins=b['expanded_fit_origins'],old_fit_origins=b['v11_residual_fit_origins'],**b['new_model_timing']))
    timings=pd.DataFrame(meta);gated=gates.drop_duplicates(['seed','fold','representation','strategy'])
    dev=pd.read_csv(HERE/'development/per_seed.csv').pivot(index=['seed','fold'],columns='method',values='primary_loss')
    strategy=selection['selected_strategy'];devratio=100*(dev['residual_'+strategy]/dev.legacy_full-1)
    devzones=devratio.groupby('fold').mean().reset_index(name='selected_vs_full_percent')
    attribution=[dict(contrast='v11 endpoint to expanded residual',delta_kW=float(means.residual_endpoint-means.v11_endpoint),relative_change_percent=float(100*(means.residual_endpoint/means.v11_endpoint-1))),
      dict(contrast='same-capacity direct to residual endpoint',delta_kW=float(means.residual_endpoint-means.direct_endpoint),relative_change_percent=float(100*(means.residual_endpoint/means.direct_endpoint-1))),
      dict(contrast='expanded endpoint to selected guard',delta_kW=float(means.selected_policy-means.residual_endpoint),relative_change_percent=float(100*(means.selected_policy/means.residual_endpoint-1)))]
    native=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,scikit_learn=sklearn.__version__,cpu_only=True,threads=1)
    write('RUNTIME.json',native)
    findings=dict(project='MarketForge-QTR-Energy',version='v12',completed=True,selected=selection,decision=decision,primary_comparisons=pr.to_dict('records'),method_means=means.to_dict(),attribution=attribution,
        timing_means=timings.mean(numeric_only=True).to_dict(),verification=verification,runtime=native,
        data_scope='new computational seeds on same UCI2352009/2010 single household; Tetouan development only',postfinal_tuning=False,
        controlled_comparison='same input feature matrix, native targets, available upstream model, fit rows, weights and64tree/3leaf budget; target-offset representation is intended difference',
        causal_limits='Only this fixed HGB budget compared. Not superiority to every tuned direct model, nor SOTA. Expanded fit versus v11 changes data allocation.')
    write('KEY_FINDINGS.json',findings);write('DECISION.json',decision)
    displaycols=['candidate','reference','candidate_mean','reference_mean','relative_change_percent','ci95_low','ci95_high','p_t_holm','wins','losses','practical_confirmed']
    timecols=['bank_seconds','frozen_v11_study_seconds','residual_fit_seconds','direct_fit_seconds','residual_prediction_seconds','direct_prediction_seconds','before_prediction_archive_seconds','checkpoint_wall_seconds']
    timed=timings[timecols].agg(['mean','median','min','max']).T.reset_index(names='timing_item')
    lines=['# MarketForge-QTR-Energy v12 결과','',
        '## 결론과 채택 판정','',
        f"개발에서 선택한 정책은 {strategy}이며 최종 채택 판정은 {decision['promote']}다. 최종 판정은 legacy_full과 frozen v11_input 양쪽에 대해0.5%실용 개선, Holm t<.05, 연도/상태 손해 기준을 모두 요구한다. 판정이 false이면 v11 기본값을 유지한다. 실제 운영 배포는 수행하지 않았다.",'',
        '개발 실패도 그대로 남겼다. 선택 정책은 Tetouan 개발 전체 평균에서 legacy_full보다4.203586% 나빴고 최악 zone-state 평균은18.336307% 나빴다. guard는 세 사전 후보 중 가장 낮은 guard 위반과 평균 비율로 선택됐으며, 개발 자료에서 모든 지역에 안전하다는 근거는 없다. 이 개발 결과를 보고 새 후보나 학습 설정을 추가하지 않았다.','',
        '## 바꾼 부분','',
        'v11에서 효과가 확인된 작은 native-MAE 잔차 모델을 유지하고 입력 라우터를 제거했다. 기존 residual-fit 구간과 router-fit 구간을 합쳐 같은3-leaf/64-iteration HGB의 학습자료로 사용했다. upstream early predictor는 합쳐진 구간보다 앞에서 이미 동결돼 있다. 최종 gate 구간은 학습에 합치지 않고 독립적으로 남겼다.','',
        '새 endpoint, 마지막 gate 전체의 scalar shrink, 전체와 최근 절반의 손해를 함께 반영하는 recent_guard를 사전 등록했다. guard는 scale0/.25/.5/.75/1에 대해 paired MAE 차이와1.28×48-origin block SE를 계산하고 전체/최근 점수 중 더 나쁜 값을 최소화한다. scale0은 정확히 early legacy다. full legacy와 동일한 fallback이라고 주장하지 않는다. 이 gate는 경험적 선택 규칙이며 유한표본 위험 인증이 아니다.','',
        '## 같은 용량·정보의 직접 타깃 대조','',
        '새 residual HGB와 direct-target HGB는 같은19개 입력, 같은 시간행, 같은 availability 경로 가중치, 같은 random_state와 hyperparameter를 사용한다. 입력에는 원래 path별16개 feature와 early/ridge/direction의 세 값이 포함된다. residual은 y−early를, direct는 y를 학습한다. 두 모델 모두 early 값과 upstream 모델에 접근한다. residual target+early=y 항등식 및 feature/index/weight hash를 검증했다.','',
        '각 모델은 quantile=.5,3leaves,64iterations,learning_rate=.05,min_samples_leaf128,L2=1,max_bins127,early_stopping=false다. 실제 실행 시간은 별도로 기록했다. 같은 알고리즘 예산이 같은 wall time이나 같은 학습함수 집합을 뜻하지 않는다. 잔차 offset이 주는 표현상의 차이가 이 대조의 목적이다. 직접모형의 여러 용량·학습률을 최적화한 SOTA 비교는 아니다.','',
        f"새 fit origin 수는 {sorted(timings.expanded_fit_origins.unique().tolist())}, 기존 잔차 fit 수는 {sorted(timings.old_fit_origins.unique().tolist())}이다. 네 경로가 동일한 정답을 공유하므로 행이 네 배라는 이유로 독립표본 수를 늘리지 않는다. 원래51200-update bank와 full legacy, early legacy, v11 endpoint/input을 같은 새 seed에서 재구성해 함께 보존했다.",'',
        '## 개발 선택','',table(pd.DataFrame(selection['development_scores'])),'',table(devzones),'',
        '개발 seed는1230103+137i,i=0..3이며 세 Tetouan zone을 사용했다. 최종 seed는1240103+137i,i=0..15다. 개발 전에 protocol을 정했고, 개발 선택·과학 코드·통계 의존성 hash를 최종 전에 잠갔다. 최종 결과를 보고 더 좋아 보이는 secondary arm으로 바꾸지 않았다.','',
        '## 최종 사전 지정 비교','',table(pr[displaycols]),'',
        'MAE 단위는kW이고 낮을수록 좋다. 각 seed 안에서 두 rolling fold를 먼저 동일 가중 평균하고 n16 paired t와 exact sign을 계산했다. 다섯 비교 안에서 t와 sign을 각각 Holm 보정했다. 표의 차이 CI는 pointwise95%이고, 실용 판정은 candidate−.995reference의 family-Bonferroni95%상한을 별도로 사용한다.','',
        '## 방법별 평균과 귀속','',table(means.reset_index(name='MAE_kW')),'',table(pd.DataFrame(attribution)),'',
        'expanded residual 대 v11 endpoint는 같은 작은 모델에서 학습기간 재배치의 효과를 본다. expanded residual 대 direct endpoint는 동일한 추가 용량과 데이터에서 잔차 표현을 비교한다. selected 대 expanded endpoint는 scalar guard의 추가 영향을 본다. 이 대조들을 합쳐 전체 패키지의 이득을 모두 라우터 또는 새 tree capacity의 효과로 부르는 해석을 피한다.','',
        '## 연도와 상태','',table(fold[['legacy_full','v11_input','residual_endpoint','direct_endpoint','selected_policy']].reset_index()),'',
        table(st[['legacy_full','v11_input','selected_policy','selected_vs_full_percent']].reset_index()),'',
        f"최종 legacy_full 대비 최대 연도 평균 상대손해는 {100*decision['max_fold_relative_harm']:.8f}%, 최대 연도×상태 평균 상대손해는 {100*decision['max_fold_state_relative_harm']:.8f}%다. 이 값은 저장된 고정 시계열에서의 평균이며 새로운 가구의 손해 상한이 아니다.",'',
        '## 계산비','',table(timed),'',
        'bank 시간은 기존51200-update 학습을 포함한다. frozen_v11_study는 기존 후보 선택·full/early gate·v11 두 추가 모델·예측·진단을 포함한다. 새 residual/direct의 fit과 prediction 시간은 따로 기록한다. 전체 실험 시간에는 대조군 두 개를 모두 학습하는 비용과 기존 비교군 비용이 포함된다. 선택 정책을 배포할 때 새 HGB는 한 개64trees이며 v11의 별도 입력 라우터64trees가 필요 없다. 실제 단일 예측 지연시간 benchmark는 측정하지 않았다.','',
        'metadata의 total_seconds는 prediction NPZ를 저장하기 직전 측정값이다. 표에서는 before_prediction_archive_seconds로 정확한 측정지점을 표시했고, NPZ 저장까지 포함한 실제 checkpoint wall time은 PROGRESS.json에서 별도로 가져왔다. 공유 호스트 부하가 있으므로 이 시간으로 통제된 상대속도 향상을 주장하지 않는다.','',
        '## 자료·검증 범위','',
        '실제 최종 자료는 UCI235의 동일 가구2009/2010 전력 시계열이며 이전 v10/v11에서 이미 평가한 정답을 재사용했다. 새로운 계산 seed는 새로운 외부 가구가 아니다.2009년은 한 fold의 test이며 다음 fold의 development이므로 독립 가구 두 개로 세지 않는다. 현재 접근 가능한 로컬 자료에서 새 가구 archive를 찾지 못해 외부성의 한계를 그대로 명시했다.','',
        f"검증 {len(verification['checks'])}개 통과.32 checkpoints의 예측에서 native MAE와 상태기여를 재계산했고 최대 차이는 {verification['max_metric_error']:.3g}다. 첫 seed 두 fold의 예측·gate·손실이 독립 재현과 정확히 일치했다. 첫 bank에서 future native/standardized test label을 크게 바꿔도 모든10개 원래 예측 배열이 불변이었다. 같은 정보 hash,5-origin purge, model/source lock, 다섯 통계와 Holm·실용상한도 확인했다.",'',
        '## 원전과 원자료','',
        '- scikit-learn HistGradientBoostingRegressor의 quantile/pinball loss 및 tree budget 문서: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html',
        '- NIST, Confidence Limits for the Mean: https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm','',
        '실험 근거는 results/per_seed.csv,state_per_seed.csv,gates.csv,primary_comparisons.csv 및32개 checkpoint의 predictions.npz,models.joblib,metadata.json,model_lock.json이다. 실제 사용 패키지 버전은 RUNTIME.json에 기록했다.','']
    (HERE/'REPORT_KO.md').write_text('\n'.join(lines))
    (HERE/'REPRODUCE.md').write_text('''# MarketForge-QTR-Energy v12 재현

v1-v11와 원본 final 결과를 보존한 별도 작업 사본에서 실행한다. 과학 source/선택값 hash는 protocol_lock.json, 패키지 버전은 RUNTIME.json에 있다. 아래 순서는 최초 실행이며 기존 output을 덮어쓰지 않는다.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B v12/market/run.py --mode development
```

개발 선택을 저장값과 비교한 뒤 run.hashes()를 protocol_lock.json에 고정했다. 그 후 실행:

```bash
python -B v12/market/run.py --mode final
python -B v12/market/run.py --mode reproduce
python -B v12/market/verify.py
python -B v12/market/analysis/report.py
```

기존 디렉터리를 보존하며 추가로 재생할 때는 `--mode reproduce --out <새 경로>`를 쓴다. reproduce는 첫 최종 seed의 두 fold만 다시 학습한다. 과학 코드를 바꾸거나 final에서 strategy를 다시 선택하지 않는다. 새 target data가 아니라 같은 고정 가구의 계산 난수 반복임을 유지한다.
''')
    print(json.dumps(dict(report=str(HERE/'REPORT_KO.md'),decision=decision),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
