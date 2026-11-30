from __future__ import annotations
from pathlib import Path
import json,hashlib,math
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def read(path):
    return pd.read_csv(HERE/path,keep_default_na=False,na_values=[''])

def table(df, precision=6):
    def cell(x):
        if isinstance(x,(float,np.floating)):
            return '' if not math.isfinite(x) else f'{x:.{precision}g}'
        return str(x).replace('|',' / ')
    return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']+
                     ['| '+' | '.join(cell(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])

SPECS=[
 ('MarketForge-QTR','main','market_signal/results/market_rows.csv','dataset',None,None,
  ['weighted_mse','worst_path_mse','weighted_mae_Wh','worst_relative_regression','any_path_regression_over_1pct','activation_rate','gamma_fresh','gamma_delayed','gamma_unavailable','selected_updates','selected_at_boundary','candidate_count','candidate_updates','inference_models_upper_bound']),
 ('MarketForge-QTR','residual_aux_addendum','market_signal/addendum_results/residual_aux_rows.csv',None,'condition',None,
  ['mse','unshrunk_mse','anchor_mse','gamma','candidate_count','gradient_updates','residual_fit_labels','common_base_labels','gamma_labels','auxiliary_nuisance_labels','auxiliary_network_labels']),
 ('SignalForge-QX','offline','market_signal/results/signal_offline_rows.csv','dgp','scenario',None,
  ['log_score','brier','ordered_crps','prior_log_score','stage1_log_score','event1_log_score','event2_log_score','issued_prior_max_abs','issued_prior_max_l1','supplied_law_max_l1','root_leaf_max_l1','row_max_l1','column_max_l1','normalization_error','minimum_probability','bridge_lambda','epsilon_prior','epsilon_release']),
 ('SignalForge-QX','online','market_signal/results/signal_online_rows.csv',None,'scenario',None,
  ['log_score','brier','ordered_crps','pre_log_score','post_log_score','early_post_log_score','late_post_log_score','event1_log_score','event2_log_score','post_event1_log_score','post_event2_log_score','prior_log_score','maximum_coherence_error','normalization_error','minimum_probability','event_updates','target_updates']),
 ('Physical','main','physical/results/per_seed.csv',None,'mechanism','cell',
  ['response_mae_kwh','response_mse_kwh2','trajectory_mae_kwh','operating_violation_rate','capacity_violation_rate','increment_violation_rate','anchor_max_change_kwh','true_operating_violation_rate','n_observed_pairs','n_physical_rollouts','n_diagnostic_pairs','n_fit_only_pairs','n_admission_pairs','n_target_labels']),
 ('TwinResolve','main','twinresolve/results/per_seed.csv','track','scenario',None,
  ['mean_interval_score','coverage','lower_miss_rate','upper_miss_rate','coverage_error_abs','mean_width','rolling_120_coverage_min','rolling_120_coverage_max','support_violation_rate','lower_at_support_rate','hint_ledger_error','finite_identity_error','drained_hint_error','loss_ledger_error','drained_loss_error','known_lower_violations','jensen_violation','n_test']),
 ('DeviceGuard','main','deviceguard/results/per_seed.csv',None,'condition',None,
  ['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','household_p95_worst','clipping_rate','adapted_parameters','frozen_complement_max']),
 ('DeviceGuard','strict_age_addendum','deviceguard/age_holdout_results/per_seed.csv',None,'condition',None,
  ['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','household_p95_worst','clipping_rate','adapted_parameters','frozen_complement_max']),
 ('DeviceGuard','acquisition','deviceguard/results/acquisition_per_seed.csv',None,None,None,
  ['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','household_p95_worst','mse_change_from_none','purchases','decision_cases','budget'])]

def unit(project,study,dataset,metric):
    if metric.endswith('_Wh'):return 'Wh'
    if metric.endswith('_kwh2'):return 'kWh^2'
    if metric.endswith('_kwh'):return 'kWh'
    if project=='TwinResolve' and metric in ['mean_interval_score','mean_width']:
        return 'Wh' if dataset.startswith('uci') else 'normalized_target_units'
    if project=='DeviceGuard' and ('mse' in metric or metric=='household_p95_worst'):
        return 'public_target_standardized_squared'
    if project=='MarketForge-QTR' and metric in ['weighted_mse','worst_path_mse','mse','unshrunk_mse','anchor_mse']:
        return 'standardized_log_target_squared' if dataset=='uci_appliances' else 'synthetic_target_squared'
    if 'log_score' in metric:return 'nats'
    if metric.startswith('n_') or metric in ['selected_updates','candidate_count','candidate_updates','gradient_updates','inference_models_upper_bound','adapted_parameters','event_updates','target_updates','purchases','decision_cases','budget'] or metric.endswith('_labels'):
        return 'count'
    return 'dimensionless'

def tidy():
    rows=[];metadata=[]
    for project,study,path,dkey,ckey,extra,metrics in SPECS:
        frame=read(path)
        metadata.append(dict(project=project,study=study,source_file=path,rows=len(frame),sha256=hashlib.sha256((HERE/path).read_bytes()).hexdigest()))
        for r in frame.to_dict('records'):
            dataset=str(r[dkey]) if dkey else 'synthetic'
            cond=str(r[ckey]) if ckey else ('lag_unseen_age' if study=='acquisition' else 'all')
            if extra:cond+=' / '+str(r[extra])
            method=r.get('method',r.get('policy'))
            for metric in metrics:
                if metric not in r or pd.isna(r[metric]):continue
                if metric=='activation_rate' and str(method).endswith('_unshrunk'):continue
                rows.append(dict(project=project,study=study,dataset=dataset,condition=cond,
                    method=method,representation=r.get('representation',''),seed=r['seed'],
                    total_pair_budget=r.get('total_budget',''),metric=metric,value=float(r[metric]),
                    unit=unit(project,study,dataset,metric),source_file=path))
    df=pd.DataFrame(rows);assert np.isfinite(df.value).all()
    assert not df.duplicated(['project','study','dataset','condition','method','representation','seed','total_pair_budget','metric']).any()
    df.to_csv(HERE/'experiment_results.csv',index=False)
    info={'source_tables':metadata,'method_condition_seed_rows':sum(x['rows'] for x in metadata if x['study']!='acquisition'),
          'acquisition_policy_seed_rows':56,'tidy_metric_rows':len(df),
          'notes':['Signal dgp null is a literal negative-control label, preserved by keep_default_na=False.',
                   'Market unshrunk activation_rate=0 is a raw placeholder and omitted from tidy metrics.',
                   'Training sizes, observed pairs, physical rollouts, seeds and independent households are distinct units.',
                   'Tidy summary selects metrics; ZIP retains all raw columns, household rows and traces.',
                   'Device and residual-aux addenda were specified after the main pilots and used separate fresh seeds; not externally preregistered.']}
    (HERE/'results_metadata.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
    return info

def heading_shift(text):
    lines=[]
    for line in text.splitlines():
        if line.startswith('#'):line='#'+line
        lines.append(line)
    return '\n'.join(lines)+'\n'

def main():
    info=tidy()
    v=json.loads((HERE/'VERIFICATION.json').read_text())
    intro=(HERE/'report_intro_ko.md').read_text()
    parts=[intro, '\n## 실험 규모와 검증\n\n']
    count_table=pd.DataFrame(info['source_tables'])[['project','study','rows']]
    count_table.columns=['프로젝트','실험','Method-condition-seed 행']
    parts += [table(count_table),'\n\n']
    parts.append(f"본 실험 6,104행과 두 추가 연구 264행, 별도 acquisition 56행을 보존했다. 통합 CSV에는 {info['tidy_metric_rows']:,}개의 metric 행이 있다. 행 수는 독립 가구 또는 독립 물리 실험 수가 아니다.\n\n")
    parts.append(f"의미 있는 불변식·누출 검사는 {v['total_tests']}개가 통과했다. 독립 재실행의 42개 CSV는 원 실행과 byte 단위로 같았다. 기존 파일 {v['original_integrity']['checked_files']}개의 내용은 보존되었다. 상세 증거는 VERIFICATION.json과 verification/에 있다. 재현성은 외부 환경에서의 성능 검증을 대신하지 않는다.\n\n")
    parts.append('## 상세 방법과 결과\n\n다음 절은 저장된 수치에서 생성한 프로젝트별 보고서다. 각 절의 경로는 압축 파일 안의 energy_method_lab/v3를 기준으로 읽는다.\n\n')
    for folder in ['market_signal','physical','twinresolve','deviceguard']:
        parts.append(heading_shift((HERE/folder/'METHODS_RESULTS.md').read_text()))
        parts.append('\n')
    parts.append('## 최초 설계와 수정 기록\n\n아래 기록은 결과를 보기 전의 설계, 구현 중 발견한 문제, 결과 후의 해석 정정을 함께 보존한다. 기존 v2 보고서와 코드도 압축 파일에 그대로 들어 있다.\n\n')
    parts.append(heading_shift((HERE/'REVIEW_LOG.md').read_text()))
    for folder in ['market_signal','physical','twinresolve','deviceguard']:
        parts.append('\n### '+folder+'의 기록\n\n')
        parts.append(heading_shift((HERE/folder/'REVIEW_LOG.md').read_text()))
    parts.append('\n## 재현과 파일 구성\n\n'+(HERE/'README.md').read_text().split('## 재현\n',1)[1])
    refs=json.loads((HERE/'references.json').read_text())
    parts.append('\n## 1차 참고자료 색인\n\n이전 버전의 직접 선행연구와 이번에 추가 확인한 논문을 함께 보존했다. 각 논문의 결과를 본 구현의 보장으로 이전하지 않았다.\n\n')
    for r in refs:
        parts.append(f"- [{r['id']} {r['title']}]({r['url']}), {r['authors']}, {r['year']}, {r['venue']}. {r['role']}\n")
    text=''.join(parts)
    assert '—' not in text and '**' not in text
    (HERE/'REPORT_KO.md').write_text(text)
    (HERE/'build_summary.json').write_text(json.dumps({'report_bytes':len(text.encode()),'tidy_metric_rows':info['tidy_metric_rows'],'primary_and_additional_rows':info['method_condition_seed_rows'],'acquisition_rows':56,'tests':v['total_tests']},indent=2)+'\n')
    print(json.dumps({'report_bytes':len(text.encode()),'tidy_metric_rows':info['tidy_metric_rows'],'model_rows':info['method_condition_seed_rows']}))

if __name__=='__main__':main()
