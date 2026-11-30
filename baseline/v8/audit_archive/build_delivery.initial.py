"""Build complete v8 artifacts from verified, immutable numerical outputs."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, gzip, hashlib, io, json, re, zipfile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITES = ['deviceguard', 'market_signal', 'physical', 'twinresolve']
CORE = [
    ('deviceguard', 'per_seed.csv', 'deployable_policy_per_seed', 3840),
    ('deviceguard', 'oracle_per_seed.csv', 'privileged_optional_oracle_diagnostic', 1536),
    ('deviceguard', 'ablation_per_seed.csv', 'same_purchase_mask_updater_diagnostic', 1152),
    ('market_signal', 'market_rows.csv', 'market_method_per_seed', 1440),
    ('market_signal', 'offline_rows.csv', 'signal_offline_unchanged_control', 432),
    ('market_signal', 'sentinel_rows.csv', 'signal_static_method_per_seed', 12000),
    ('market_signal', 'acquisition_rows.csv', 'signal_acquisition_method_per_seed', 2080),
    ('physical', 'per_seed.csv', 'independent_continuous_evaluation', 5184),
    ('twinresolve', 'per_seed.csv', 'interval_method_per_seed', 2016),
]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
        ['| '+' | '.join(str(v).replace('|', '/') for v in row)+' |' for row in rows])


def primary_frame():
    rows = []
    for _, r in pd.read_csv(HERE/'deviceguard/results/primary_comparisons.csv', keep_default_na=False).iterrows():
        rows.append(dict(project='DeviceGuard', family='device_'+r.primary_family,
            condition=json.dumps({k:r[k] for k in ['condition', 'response_type', 'budget_per_case', 'price']}, ensure_ascii=False),
            candidate=r.candidate, reference=r.baseline, metric=r.metric, unit='normalized_MSE_plus_synthetic_cost',
            n_pairs=r.n_seeds, candidate_mean=r.candidate_mean, reference_mean=r.baseline_mean,
            difference=r.mean_difference, relative_change_percent=r.relative_difference_percent,
            ci95_pointwise_low=r.ci95_low, ci95_pointwise_high=r.ci95_high,
            p_unadjusted=r.p_two_sided, p_holm=r.holm_p, sign_p=r.sign_p_two_sided, sign_p_holm=r.sign_holm_p,
            wins=r.wins, ties=r.ties, losses=r.losses,
            practical_mean_improvement=r.practical_mean_improvement, evaluation_only=r.primary_family=='oracle_4',
            source='v8/deviceguard/results/primary_comparisons.csv'))
    for _, r in pd.read_csv(HERE/'market_signal/results/primary_comparisons.csv', keep_default_na=False).iterrows():
        cond = json.loads(r.condition)
        unit = ('Wh' if cond.get('objective') == 'Wh_mae' else 'standardized_log_coordinate_MSE'
                if cond.get('dataset') == 'uci_appliances' else 'synthetic_normalized_MSE'
                if r.family == 'market_gamma' else 'nats_plus_current_label_cost'
                if r.family == 'acquisition_cost' else 'nats')
        rows.append(dict(project='MarketForge' if r.family == 'market_gamma' else 'SignalForge', family=r.family,
            condition=r.condition, candidate=r.method, reference=r.reference, metric=r.metric, unit=unit,
            n_pairs=r.n_pairs, candidate_mean=r.candidate_mean, reference_mean=r.reference_mean,
            difference=r.difference, relative_change_percent=r.relative_change_percent,
            ci95_pointwise_low=r.descriptive_low, ci95_pointwise_high=r.descriptive_high,
            p_unadjusted=r.p_unadjusted, p_holm=r.p_holm, sign_p=r.exact_sign_p, sign_p_holm=r.exact_sign_p_holm,
            wins=r.wins, ties=r.ties, losses=r.n_pairs-r.wins-r.ties,
            practical_mean_improvement=r.practical_mean_improvement, evaluation_only=False,
            source='v8/market_signal/results/primary_comparisons.csv'))
    for _, r in pd.read_csv(HERE/'physical/results/primary_comparisons.csv', keep_default_na=False).iterrows():
        rows.append(dict(project='PhysicalTwin', family='physical_macro_4',
            condition=json.dumps(dict(scope='12cell_seed_macro', contrast=r.contrast_id), ensure_ascii=False),
            candidate=r.candidate, reference=r.reference, metric=r.metric, unit='kWh', n_pairs=r.n_seeds,
            candidate_mean=r.candidate_mean, reference_mean=r.reference_mean,
            difference=r.mean_difference, relative_change_percent=r.relative_change_percent,
            ci95_pointwise_low=r.ci_low, ci95_pointwise_high=r.ci_high,
            p_unadjusted=r.p_t_two_sided, p_holm=r.p_holm_4, sign_p=r.p_sign_two_sided,
            sign_p_holm=r.p_sign_holm_4, wins=r.wins, ties=r.ties, losses=r.losses,
            practical_mean_improvement=r.practical_mean_improvement, evaluation_only=False,
            source='v8/physical/results/primary_comparisons.csv'))
    for _, r in pd.read_csv(HERE/'twinresolve/results/primary_comparisons.csv', keep_default_na=False).iterrows():
        rows.append(dict(project='TwinResolve', family='twin_'+r.primary_family,
            condition=json.dumps(dict(scope=r.scope), ensure_ascii=False), candidate=r.candidate, reference=r.control,
            metric=r.metric, unit='Wh' if r.scope.startswith('uci') else 'synthetic_Y_unit', n_pairs=r.n,
            candidate_mean=r.candidate_mean, reference_mean=r.control_mean,
            difference=r.mean_difference, relative_change_percent=r.relative_change_percent,
            ci95_pointwise_low=r.t95_lower, ci95_pointwise_high=r.t95_upper,
            p_unadjusted=r.p_t, p_holm=r.p_t_holm_family, sign_p=r.p_sign, sign_p_holm=r.p_sign_holm_family,
            wins=r.lower_loss_seeds, ties=r.ties, losses=r.higher_loss_seeds,
            practical_mean_improvement=r.practical_mean_improvement,
            evaluation_only=r.primary_family=='oracle_information_macro_4',
            source='v8/twinresolve/results/primary_comparisons.csv'))
    d = pd.DataFrame(rows)
    expected = {'device_deployable_8':8, 'device_oracle_4':4, 'market_gamma':6, 'sentinel_selection':10,
                'acquisition_cost':5, 'physical_macro_4':4, 'twin_deployable_macro_3':3, 'twin_oracle_information_macro_4':4}
    assert len(d) == 44 and set(d.n_pairs) == {16}
    assert d.groupby('family').size().to_dict() == expected
    assert np.isfinite(d[['candidate_mean', 'reference_mean', 'difference', 'p_holm', 'sign_p_holm']].to_numpy(float)).all()
    d['conclusion'] = np.where(d.p_holm >= .05, 'unresolved', np.where(d.difference < 0, 'improved', 'worsened'))
    d['sign_sensitivity_conclusion'] = np.where(d.sign_p_holm >= .05, 'unresolved', np.where(d.wins > d.losses, 'improved', 'worsened'))
    return d


def export_core(path):
    parts = []; inventory = []
    corrections = pd.read_csv(HERE/'market_signal/accounting_corrections.csv', keep_default_na=False, dtype=str)
    for suite, name, role, expected in CORE:
        p = HERE/suite/'results'/name
        d = pd.read_csv(p, keep_default_na=False, dtype=str)
        assert len(d) == expected, (suite, name, len(d), expected)
        d.insert(0, '_source_data_row_1based', range(1, len(d)+1))
        d.insert(0, '_source_file', f'v8/{suite}/results/{name}')
        d.insert(0, '_record_role', role); d.insert(0, '_suite', suite)
        if name == 'acquisition_rows.csv':
            d['historical_labels_required_corrected'] = d.historical_labels_required
            d['historical_labels_accounting_erratum'] = 'False'
            selected = corrections[corrections.source_table == 'results/acquisition_rows.csv']
            assert len(selected) == 320
            for _, e in selected.iterrows():
                idx = int(e.source_data_row_1based)-1
                for key in ['seed','operator','scenario','method']:
                    assert str(d.loc[idx,key]) == str(e[key]), (idx,key)
                assert str(d.loc[idx,'historical_labels_required']) == str(e.original_value)
                d.loc[idx,'historical_labels_required_corrected'] = str(e.corrected_historical_labels_required)
                d.loc[idx,'historical_labels_accounting_erratum'] = 'True'
            assert (d.historical_labels_accounting_erratum == 'True').sum() == 320
        parts.append(d)
        inventory.append(dict(source=f'v8/{suite}/results/{name}', rows=len(d), sha256=sha(p), role=role))
    merged = pd.concat(parts, ignore_index=True, sort=False).fillna('')
    assert len(merged) == 29680
    with path.open('wb') as f:
        with gzip.GzipFile(fileobj=f, filename='', mode='wb', mtime=0) as z:
            with io.TextIOWrapper(z, encoding='utf-8', newline='') as t: merged.to_csv(t, index=False)
    # Parse the export only for structural verification; do not render or preview it.
    check = pd.read_csv(path, keep_default_na=False, dtype=str)
    assert check.shape == merged.shape
    assert (check._source_file == merged._source_file).all()
    return inventory


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    verification = json.loads((HERE/'verification/FINAL_VERIFICATION.json').read_text())
    assert verification['status'] == 'passed' and verification['independent_process_csvs'] == 64
    assert verification['invariant_tests'] == 106 and verification['parent_files_unchanged'] == 1682
    for suite in SUITES:
        assert (HERE/suite/'METHODS_RESULTS.md').is_file()
        assert (HERE/suite/'result_inventory.json').is_file()
    primary = primary_frame()
    pp = out/'energy_methods_v8_primary_comparisons.csv'; primary.to_csv(pp, index=False)
    cp = out/'energy_methods_v8_core_results.csv.gz'; core = export_core(cp)
    primary.to_csv(HERE/'verification/PRIMARY_COMPARISONS.csv', index=False)
    export = dict(core_rows=29680, primary_comparisons=44, families=8, sources=core,
        core_csv='Original textual values retained. Inapplicable union fields are empty, never zero.',
        accounting_overlay='320 fixed-supervised acquisition rows: retain original historical8192 and add corrected standalone dependency0; no numerical prediction or current-label objective changed.',
        statistical_unit='16 paired RNG seeds per suite; methods, conditions, time rows and reproduction are not additional independent units.')
    (HERE/'verification/EXPORT_INVENTORY.json').write_text(json.dumps(export, indent=2, ensure_ascii=False)+'\n')
    count_rows = []
    for family, d in primary.groupby('family', sort=False):
        a, b = d.conclusion.value_counts(), d.sign_sensitivity_conclusion.value_counts()
        count_rows.append([family, len(d), a.get('improved',0), a.get('worsened',0), a.get('unresolved',0),
                           b.get('improved',0), b.get('worsened',0), b.get('unresolved',0)])
    end = '\n\n## 완료 검증과 사전 대조 전체 집계\n\n'+table(
        ['Family','대조 수','t 개선','t 악화','t 미해결','sign 개선','sign 악화','sign 미해결'], count_rows)
    end += '\n\n위 두 검정은 각각 family 안에서 Holm 보정했다. 평균 차이와 방향 확률은 서로 다른 가설이므로 두 열의 판정을 동등한 보장으로 해석하지 않는다. Pointwise t95 구간은 동시 신뢰구간이 아니다.\n\n'
    end += table(['검증 항목','결과'], [
        ['선행 버전 SHA256 보존','1,682개 모두 불변'], ['불변식 검사','106개 통과'],
        ['새 최종 핵심 성능 행','29,680행'], ['사전 primary','44개, 8개 별도 family'],
        ['독립 프로세스 수치 CSV 재현','64개 모두 바이트 동일'],
        ['Device / Market·Signal / Physical / Twin CSV','17 / 20 / 14 / 13'],
        ['Physical models.json','별도 재현 바이트 동일'], ['미성숙 label·미래 관측 접근 검사','통과'],
        ['실행 환경','CPU, BLAS thread1, Python3.12.14'], ['자동 파일 미리보기','실행하지 않음']])
    end += '\n\n근거는 `v8/verification/FINAL_VERIFICATION.json`, `invariant_suite/VERIFICATION.json`, `EXPORT_INVENTORY.json`이다. 아래 부록의 수치 파일은 전부 코드 묶음에 포함된다.\n\n'
    end += '## 전달 파일 읽는 법\n\n'
    end += '핵심 원자료는9개 성능 표를 합친29,680행 압축 CSV이다. `_suite`, `_record_role`, `_source_file`, `_source_data_row_1based`로 원본 행에 연결한다. 다른 단위와 역할을 하나의 평균으로 합치지 않는다. `null` 범주는 `keep_default_na=False`로 보존한다. Primary CSV는44개 주대조만 담으며, 차이는 candidate−reference이다. `evaluation_only`는 oracle 진단을 구분한다.\n\n'
    end += 'Signal의 고정 supervised acquisition320행은 과거 label 의존성 표기에 오류가 있었다. 원본8192를 보존하고 `historical_labels_required_corrected=0`과 정정 여부 열을 함께 제공한다. 예측, 현재 label 비용, 목적함수와 주가설 판정은 변하지 않았다. 실행 가능한 정정 스크립트와 전체 corrected 표, keyed overlay를 코드 묶음에 포함했다.\n\n'
    end += '코드 묶음은 이전 버전 전체, 데이터, v8 소스·프로토콜·최종 수치·별도 재현·검증 로그를 포함한다. 정정 전 원본 묶음에는 개발 중 수정한 초기 소스와 문서를 따로 보존했다. 최종 실행에는 코드 묶음의 v8 폴더를 사용한다.\n'
    report = (HERE/'INTEGRATED_FINDINGS.md').read_text()+end
    for title, suite in [('A. DeviceGuard','deviceguard'), ('B. MarketForge와 SignalForge','market_signal'),
                         ('C. PhysicalTwin','physical'), ('D. TwinResolve','twinresolve')]:
        body = (HERE/suite/'METHODS_RESULTS.md').read_text()
        body = re.sub(r'^(#{1,4}) ', lambda m:'#'+m.group(1)+' ', body, flags=re.M)
        report += '\n\n# 부록 '+title+'\n\n문헌 번호와 상대 경로는 이 부록의 실험군 기준이다.\n\n'+body
    rp = out/'energy_methods_v8_report_ko.md'; rp.write_text(report)
    review = (HERE/'REVIEW_LOG.md').read_text()
    for suite in SUITES:
        p = HERE/suite/'REVIEW_LOG.md'
        if p.exists(): review += '\n\n## '+suite+' 상세 검토\n\n'+p.read_text()
    vp = out/'energy_methods_v8_review_log_ko.md'; vp.write_text(review)
    for path in [rp,vp]:
        content = path.read_text()
        assert '\u2014' not in content and not re.search(r'^\s*\*\s|\*\*', content, re.M), path
    initial = [p for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and
               ('audit_archive' in p.parts or 'development_corrections' in p.parts or '.initial.' in p.name)]
    assert initial
    ip = out/'energy_methods_v8_initial_versions.zip'
    with zipfile.ZipFile(ip,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('README.txt', '수정 전 초기 소스와 문서 원본입니다. 수정 이유와 최종 검증은 review_log를 참조하세요. 현재 실행용 최종 소스는 code_results 묶음에 있습니다.\n')
        for path in initial: z.write(path, 'energy_method_lab/'+str(path.relative_to(ROOT)))
    parents = json.loads((HERE/'PARENT_SNAPSHOT.json').read_text())['files']
    files = {ROOT/x['path'] for x in parents}
    files.update(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    manifest_path = HERE/'DELIVERY_CONTENTS.json'; files.discard(manifest_path)
    entries = [dict(path=str(p.relative_to(ROOT)),size_bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(files)]
    manifest_path.write_text(json.dumps(dict(files=entries, all_1682_parent_files_included=True), indent=2)+'\n')
    files.add(manifest_path)
    zp = out/'energy_methods_v8_code_results.zip'
    with zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(files): z.write(path,'energy_method_lab/'+str(path.relative_to(ROOT)))
    for path in [ip,zp]:
        with zipfile.ZipFile(path) as z: assert z.testzip() is None
    artifacts = [rp,zp,cp,pp,vp,ip]
    receipt = dict(status='built_and_verified', created_utc=datetime.now(timezone.utc).isoformat(),
        artifacts=[dict(path=str(p),size_bytes=p.stat().st_size,sha256=sha(p)) for p in artifacts],
        core_rows=29680,primary_comparisons=44,byte_identical_reproduction_csvs=64,
        report_includes_complete_suite_appendices=True,automatic_preview=False)
    (out/'energy_methods_v8_delivery_manifest.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt))


if __name__ == '__main__': main()
