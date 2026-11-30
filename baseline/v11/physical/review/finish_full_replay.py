"""Post-run reporting only; does not alter locked algorithms or final outputs.

Run after report.py when reproducing the final report. The original template
covered the first-seed replay; this extends the report to the completed full run.
"""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def main():
    a,b=HERE/'results',HERE/'reproduction'
    files=[p for p in a.rglob('*') if p.is_file() and p.name!='RUN.json']
    checks={str(p.relative_to(a)):sha(p)==sha(b/p.relative_to(a)) for p in files}
    assert all(checks.values())
    record=dict(status='passed',independent_process='All16 final performance seeds and all fixed-geometry calibration trials',
        byte_identical_files=len(checks),checks=checks,source_or_parameter_changes=False,new_statistical_samples=False,
        excluded=['RUN.json contains runtime and completion timestamp'])
    write(HERE/'FULL_REPLAY_VERIFICATION.json',record)
    verification=json.loads((HERE/'VERIFICATION.json').read_text())
    verification.update(full_replay_verification='FULL_REPLAY_VERIFICATION.json',full_replay_byte_identical_files=len(checks),
        replay_scope='All16 final performance seeds and all calibration trials independently rerun; byte-identical numerical files')
    write(HERE/'VERIFICATION.json',verification)
    findings=json.loads((HERE/'KEY_FINDINGS.json').read_text())
    findings.update(verification_scope=verification['replay_scope'],full_replay_byte_identical_files=len(checks))
    write(HERE/'KEY_FINDINGS.json',findings)
    text=(HERE/'REPORT_KO.md').read_text().replace('16시드 전체를 독립 재실행한 것으로 확대하지 않는다.',
        f'이어서 전체 16시드와 모든 보정 실험도 별도 프로세스에서 재실행했고, 시간 메타데이터 RUN.json을 제외한 {len(checks)}개 파일이 바이트 단위로 동일했다. FULL_REPLAY_VERIFICATION.json에 파일별 확인을 보존했다.')
    if '## 첫 시드 재현의 집계 진단' not in text:
        text+='\n## 첫 시드 재현의 집계 진단\n\n첫 시드 재현의 primary_comparisons.csv는 n=1이라 분산과 추론 p값을 해석할 수 없다. 해당 진단 파일은 원시 재현 trace로 보존하고 통계적 결과로 사용하지 않는다. 전체16시드 독립 재실행에서는 최종 통계표까지 바이트 단위로 일치했다. 최종 results와 잠긴 알고리즘은 변경하지 않았다.\n'
    (HERE/'REPORT_KO.md').write_text(text)
    note=dict(issue='Single-seed diagnostic summary has undefined variance and invalid inferential placeholders',
        first_replay_files_preserved=True,affects_final_n16_statistics=False,
        resolution='All16 seeds independently replayed; every numerical artifact identical. Do not interpret reproduction_first primary statistics.',
        algorithm_source_or_final_results_modified=False)
    write(HERE/'INITIAL_DIAGNOSTIC_NOTE.json',note)
    readme=(HERE/'REPRODUCE.md').read_text().replace(
        'Full reproduction is available through `--phase reproduce` but is not claimed as already run.',
        'The full --phase reproduce run was completed: all16 performance seeds and all calibration trials; all non-runtime files byte-identical. See FULL_REPLAY_VERIFICATION.json.')
    if 'review/finish_full_replay.py' not in readme:
        readme+='\nAfter report.py, run `python -B review/finish_full_replay.py` to verify the full replay and reproduce the final reporting supplement. This post-run reviewer does not modify locked model code or final numerical output.\n'
    (HERE/'REPRODUCE.md').write_text(readme)
    print(json.dumps(dict(status='passed',files=len(checks))))

if __name__=='__main__':main()
