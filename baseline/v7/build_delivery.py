"""Assemble verified v7 artifacts without altering any experiment output."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, gzip, hashlib, io, json, re, zipfile
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITES = ['deviceguard', 'market_signal', 'physical', 'twinresolve']
CORE = [
    ('deviceguard', 'per_seed.csv', 'deployable_and_paid_ablations', 1920),
    ('deviceguard', 'factorial_per_seed.csv', 'oracle_factorial_diagnostic', 768),
    ('market_signal', 'market_rows.csv', 'market_method_per_seed', 672),
    ('market_signal', 'offline_rows.csv', 'signal_offline_method_per_seed', 216),
    ('market_signal', 'sentinel_rows.csv', 'signal_static_method_per_seed', 3360),
    ('market_signal', 'acquisition_rows.csv', 'signal_acquisition_method_per_seed', 432),
    ('physical', 'per_seed.csv', 'independent_continuous_evaluation', 1632),
    ('twinresolve', 'per_seed.csv', 'interval_method_per_seed', 1520),
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows])


def primary_frame():
    rows=[]
    p=HERE/'deviceguard/results/paired.csv'
    d=pd.read_csv(p,keep_default_na=False)
    for _,r in d[d.holm_family_member].iterrows():
        rows.append(dict(project='DeviceGuard', family='device_total_objective_24',
            condition=json.dumps({k:r[k] for k in ['condition','response_type','budget_per_case','price']},ensure_ascii=False),
            candidate='structured_residual',reference=r.contrast.replace('structured_residual_minus_',''),
            metric=r.metric,unit='normalized_MSE_plus_synthetic_cost',n_pairs=r.n_seeds,
            difference=r.mean_difference,ci95_pointwise_low=r.ci95_low,ci95_pointwise_high=r.ci95_high,
            p_unadjusted=r.p_two_sided,p_holm=float(r.holm_p),evaluation_only=False,
            source='v7/deviceguard/results/paired.csv'))
    p=HERE/'market_signal/results/primary_comparisons.csv'
    for _,r in pd.read_csv(p).iterrows():
        cond=json.loads(r.condition)
        unit=('Wh' if cond.get('objective')=='Wh_mae' else
            'standardized_log_coordinate_MSE' if cond.get('dataset')=='uci_appliances' else
            'synthetic_normalized_MSE' if r.family=='market_ridge' else
            'nats_plus_current_label_cost' if r.family=='acquisition_cost' else 'nats')
        rows.append(dict(project='MarketForge' if r.family=='market_ridge' else 'SignalForge',
            family=r.family,condition=r.condition,candidate=r.method,reference=r.reference,
            metric=r.metric,unit=unit,n_pairs=r.n_pairs,difference=r.difference,
            ci95_pointwise_low=r.descriptive_low,ci95_pointwise_high=r.descriptive_high,
            p_unadjusted=r.p_unadjusted,p_holm=r.p_holm,evaluation_only=False,
            source='v7/market_signal/results/primary_comparisons.csv'))
    p=HERE/'physical/results/primary_comparisons.csv'
    for _,r in pd.read_csv(p).iterrows():
        rows.append(dict(project='PhysicalTwin',family='physical_48',
            condition=json.dumps({k:r[k] for k in ['mechanism','cell','contrast_id']},ensure_ascii=False),
            candidate=r.candidate,reference=r.reference,metric=r.metric,unit='kWh',n_pairs=r.n_seeds,
            difference=r.mean_difference,ci95_pointwise_low=r.ci_low,ci95_pointwise_high=r.ci_high,
            p_unadjusted=r.p_t_two_sided,p_holm=r.p_holm_48,evaluation_only=False,
            source='v7/physical/results/primary_comparisons.csv'))
    p=HERE/'twinresolve/results/paired_comparisons.csv'
    d=pd.read_csv(p)
    for _,r in d[d.primary_family.notna()].iterrows():
        rows.append(dict(project='TwinResolve',family='twin_'+r.primary_family,
            condition=json.dumps({k:r[k] for k in ['track','scenario']},ensure_ascii=False),
            candidate=r.candidate,reference=r.control,metric=r.metric,
            unit='Wh' if r.track.startswith('uci') else 'synthetic_Y_unit',n_pairs=r.n,
            difference=r.mean_difference,ci95_pointwise_low=r.t95_lower,ci95_pointwise_high=r.t95_upper,
            p_unadjusted=r.p_t,p_holm=r.p_holm_family,evaluation_only=r.primary_family=='oracle_20',
            source='v7/twinresolve/results/paired_comparisons.csv'))
    d=pd.DataFrame(rows)
    assert len(d)==161 and set(d.n_pairs)=={8}
    d['conclusion']=d.apply(lambda r:'improved' if r.p_holm<.05 and r.difference<0 else
        'worsened' if r.p_holm<.05 and r.difference>0 else 'unresolved',axis=1)
    assert d.groupby('family').size().to_dict()=={
        'device_total_objective_24':24,'market_ridge':9,'offline_refit':9,
        'sentinel_expansion':12,'acquisition_cost':9,'physical_48':48,
        'twin_deployable_30':30,'twin_oracle_20':20}
    return d


def export_core(path):
    parts=[]; records=[]
    errata=pd.read_csv(HERE/'market_signal/accounting_corrections.csv')
    for suite,filename,role,expected in CORE:
        p=HERE/suite/'results'/filename
        d=pd.read_csv(p,keep_default_na=False,dtype=str)
        assert len(d)==expected
        d.insert(0,'_source_data_row_1based',range(1,len(d)+1))
        d.insert(0,'_source_file',f'v7/{suite}/results/{filename}')
        d.insert(0,'_record_role',role)
        d.insert(0,'_suite',suite)
        if filename=='sentinel_rows.csv':
            d['historical_labels_required_corrected']=d.historical_labels_required
            d['historical_labels_accounting_erratum']='False'
            for _,e in errata[errata.source_table=='results/sentinel_rows.csv'].iterrows():
                i=int(e.source_data_row_1based)-1
                for key in ['operator','scenario','seed','law_samples_per_class','event_observations','current_label_budget','method']:
                    assert str(d.loc[i,key])==str(e[key])
                assert d.loc[i,'historical_labels_required']==str(e.original_value)
                d.loc[i,'historical_labels_required_corrected']=str(e.corrected_historical_labels_required)
                d.loc[i,'historical_labels_accounting_erratum']='True'
            assert (d.historical_labels_accounting_erratum=='True').sum()==96
        parts.append(d)
        records.append(dict(source=f'v7/{suite}/results/{filename}',rows=len(d),sha256=sha(p),role=role))
    merged=pd.concat(parts,ignore_index=True,sort=False).fillna('')
    assert len(merged)==10520
    with path.open('wb') as f:
        with gzip.GzipFile(fileobj=f,filename='',mode='wb',mtime=0) as z:
            with io.TextIOWrapper(z,encoding='utf-8',newline='') as t:
                merged.to_csv(t,index=False)
    check=pd.read_csv(path,keep_default_na=False,dtype=str)
    assert check.shape==merged.shape
    return records


def main():
    a=argparse.ArgumentParser();a.add_argument('--output',required=True,type=Path)
    args=a.parse_args(); out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    verification=json.loads((HERE/'verification/FINAL_VERIFICATION.json').read_text())
    assert verification['status']=='passed' and verification['independent_process_csvs']==54
    assert verification['invariant_tests']==72 and verification['parent_files_unchanged']==1352
    for suite in SUITES:
        assert (HERE/suite/'METHODS_RESULTS.md').exists()
        assert (HERE/suite/'result_inventory.json').exists()
    primary=primary_frame()
    pp=out/'energy_methods_v7_primary_comparisons.csv';primary.to_csv(pp,index=False)
    cp=out/'energy_methods_v7_core_results.csv.gz'; core=export_core(cp)
    primary.to_csv(HERE/'verification/PRIMARY_COMPARISONS.csv',index=False)
    (HERE/'verification/EXPORT_INVENTORY.json').write_text(json.dumps(dict(
        core_rows=10520,primary_comparisons=161,families=8,sources=core,
        core_csv='Original column names and textual values retained; blank union fields are unavailable, not zero.',
        metadata_errata='Only explicit corrected column added for 96 sentinel prediction rows; original field preserved.',
        statistical_unit='8 paired seeds per condition; methods, time rows, diagnostics and reproduction are not additional independent samples.'
    ),indent=2,ensure_ascii=False)+'\n')
    counts=primary.groupby(['family','conclusion']).size().unstack(fill_value=0)
    count_rows=[]
    for family in primary.family.drop_duplicates():
        v=counts.loc[family]
        count_rows.append([family,int(v.sum()),int(v.get('improved',0)),int(v.get('worsened',0)),int(v.get('unresolved',0))])
    verification_text='\n\n## 11. 실제 검증 완료 요약\n\n'+table(
        ['Family','사전 대조 수','Holm 개선','Holm 악화','미해결'],count_rows)
    verification_text+='\n\nHolm 보정은 각 행의 family 안에서 각각 수행했다. 서로 다른 family의 결과를 합쳐 전역 유의수준을 주장하지 않는다. 모든 대조는 차이가 음수일수록 주손실이 낮다.\n\n'
    verification_text+=table(['검증 항목','완료 결과'],[
        ['이전 버전 파일 SHA256','1,352개 모두 불변'],
        ['의미 있는 invariant tests','72개 통과'],
        ['새 최종 핵심 방법·seed 결과','10,520행'],
        ['사전 지정 primary 비교','161개, 8개 별도 family'],
        ['별도 프로세스 CSV 재현','54개 모두 byte-identical'],
        ['Device / Market·Signal / Physical / Twin CSV','12 / 20 / 12 / 10'],
        ['재현 표본의 통계 재사용','없음'],
        ['실행 환경','CPU, BLAS thread 1, Python 3.12.14'],
    ])
    verification_text+='\n\n근거: `v7/verification/FINAL_VERIFICATION.json`, `invariant_suite/VERIFICATION.json`, `EXPORT_INVENTORY.json`. 상세 소스·프로토콜 hash와 파일별 재현 hash가 코드 묶음에 포함된다.\n\n'
    verification_text+='## 12. 파일 사용 방법\n\n'
    verification_text+='`energy_methods_v7_core_results.csv.gz`는 여덟 개 원시 성능 표를 세로로 연결한10,520행 파일이다. `_suite`, `_record_role`, `_source_file`, `_source_data_row_1based`로 원본에 연결한다. 서로 다른 metric과 단위를 섞어 평균하지 않는다. 모든 원본 열을 보존하며 해당하지 않는 열은 빈칸이다. 문자열 `null`은 Device response와 Signal DGP의 실제 범주이므로 `keep_default_na=False`로 읽는다.\n\n'
    verification_text+='`energy_methods_v7_primary_comparisons.csv`는161개 primary 대조만 담는다. `difference`는 candidate−reference이며 낮을수록 좋다. Pointwise CI와 family별 Holm p를 구분하고, oracle 진단은 `evaluation_only`로 표시했다. 원본과 연결되는 source 열을 포함한다.\n\n'
    verification_text+='전체 코드 묶음에는 기존 의존 코드와 UCI 파일, v7 구현·프로토콜·원자료·재현 출력·검토 기록이 포함된다. 실행 방법은 `energy_method_lab/v7/README.md`에 있다. 이 보고서의 네 부록은 각 suite의 상세 방법·전체 결과·비용·한계를 담은 완료 문서다.\n\n'
    report=(HERE/'INTEGRATED_FINDINGS.md').read_text()+verification_text
    for name,suite in [('A. DeviceGuard','deviceguard'),('B. MarketForge와 SignalForge','market_signal'),('C. PhysicalTwin','physical'),('D. TwinResolve','twinresolve')]:
        content=(HERE/suite/'METHODS_RESULTS.md').read_text()
        content=re.sub(r'^(#{1,4}) ',lambda m:'#'+m.group(1)+' ',content,flags=re.M)
        report+='\n\n# 부록 '+name+'\n\n문헌 번호와 파일 경로는 이 부록의 suite를 기준으로 한다.\n\n'+content
    report_path=out/'energy_methods_v7_report_ko.md';report_path.write_text(report)
    review=(HERE/'REVIEW_LOG.md').read_text()
    for suite in SUITES:
        p=HERE/suite/'REVIEW_LOG.md'
        if p.exists():review+='\n\n## '+suite+' 상세 검토 기록\n\n'+p.read_text()
    review+='\n\n## Signal 비용 메타데이터 정정 원문\n\n'+(HERE/'market_signal/ACCOUNTING_ERRATA.md').read_text()
    rp=out/'energy_methods_v7_review_log_ko.md';rp.write_text(review)
    for p in [report_path,rp]:
        text=p.read_text()
        assert '\u2014' not in text, p
        assert not re.search(r'^\s*\*\s|\*\*',text,re.M),p
    # Preserve correction predecessors as an explicitly separate deliverable.
    initial=[]
    for p in sorted(HERE.rglob('*')):
        if p.is_file() and ('audit_archive' in p.parts or 'development_corrections' in p.parts or '.initial.' in p.name
                or p.name in {'debug_run_initial.log','invariant_tests_initial.txt'}
                or 'reproduction_incomplete_attempt1' in p.parts or p.name.startswith('REPRODUCTION_INCOMPLETE')):
            if '__pycache__' not in p.parts:initial.append(p)
    assert initial
    ip=out/'energy_methods_v7_initial_versions.zip'
    with zipfile.ZipFile(ip,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('README.txt','정정 전 문서와 개발 단계 실패 원문입니다. 현재 실행용 최종 소스는 code_results 묶음을 사용합니다. 정정 이유와 영향은 review_log를 확인하세요.\n')
        for p in initial:z.write(p,'energy_method_lab/'+str(p.relative_to(ROOT)))
    # Include the complete parent snapshot so its preservation audit remains runnable.
    parents=json.loads((HERE/'PARENT_SNAPSHOT.json').read_text())['records']
    files={ROOT/r['path'] for r in parents}
    files.update(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    manifest_path=HERE/'DELIVERY_CONTENTS.json'
    files.discard(manifest_path)
    manifest=[dict(path=str(p.relative_to(ROOT)),size_bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)]
    manifest_path.write_text(json.dumps(dict(files=manifest,excluded='Python bytecode caches only; all 1352 parent snapshot files included.'),indent=2)+'\n')
    files.add(manifest_path)
    zp=out/'energy_methods_v7_code_results.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,'energy_method_lab/'+str(p.relative_to(ROOT)))
    for p in [ip,zp]:
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
    artifacts=[report_path,zp,cp,pp,rp,ip]
    receipt=dict(status='built_and_verified',artifacts=[dict(path=str(p),size_bytes=p.stat().st_size,sha256=sha(p)) for p in artifacts],
        core_rows=10520,primary_comparisons=161,byte_identical_reproduction_csvs=54,
        report_includes_complete_suite_appendices=True,automatic_preview=False)
    (out/'energy_methods_v7_delivery_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__=='__main__':main()
