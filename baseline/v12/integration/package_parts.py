"""Losslessly repack a verified large ZIP as independent smaller ZIP volumes."""
import copy
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parents[1] / 'deliverables_v12'
ORIGINAL = OUT / 'energy_methods_v12_code_results.zip'
LIMIT = 420_000_000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert ORIGINAL.is_file()
    source_sha = sha(ORIGINAL)
    with zipfile.ZipFile(ORIGINAL) as src:
        groups, group, size = [], [], 0
        for info in src.infolist():
            estimate = info.compress_size + len(info.filename.encode()) * 2 + 200
            assert estimate < LIMIT
            if group and size + estimate > LIMIT:
                groups.append(group)
                group, size = [], 0
            group.append(info)
            size += estimate
        if group:
            groups.append(group)
        assert len(groups) == 3
        paths = []
        for index, group in enumerate(groups, 1):
            target = OUT / f'energy_methods_v12_code_results_{index}_of_3.zip'
            with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as dst:
                for info in group:
                    copied = copy.copy(info)
                    with src.open(info) as read, dst.open(copied, 'w') as write:
                        shutil.copyfileobj(read, write, 1024 * 1024)
                if index == len(groups):
                    guide = '''# v12 코드와 원자료 복원

energy_methods_v12_code_results_1_of_3.zip, 2_of_3.zip, 3_of_3.zip을 모두 받아 같은 대상 폴더에 압축 해제한다. 각각 독립적인 정상 ZIP이며 별도의 binary 결합은 필요 없다. 세 파일의 경로는 겹치지 않고 같은 energy_method_lab 트리를 완성한다.

기존 원본 묶음의 모든3787개 항목을 내용 변경 없이 분배했다. 추가한 것은 이 설명과 분할 포장 스크립트뿐이다. 과학 코드·실험값·판정은 그대로다. 전체 원래 프로젝트 payload의 검증은 v12/MANIFEST_SHA256.json과 v12/INTEGRATED_VERIFICATION.json에 있으며, 다운로드 ZIP별 SHA256은 함께 제공한 energy_methods_v12_verification.json의 download_parts에 있다.

큰 단일 ZIP을 포함한 최초 저장 요청은 prepare_uploads 단계에서 실패했다. 부분 finalization 성공 기록은 없었다. 작은 정상 ZIP 세 개를 제공하는 방식으로 전달 형식만 바꿨다. 원 단일 ZIP의 SHA256은 다음과 같다.

'''+source_sha+'\n'
                    dst.writestr('energy_method_lab/v12/PACKAGE_DOWNLOAD.md', guide)
                    dst.write(Path(__file__), 'energy_method_lab/v12/integration/package_parts.py')
            assert target.stat().st_size < 450_000_000
            paths.append(target)
            print(json.dumps(dict(stage='part_written',part=index,bytes=target.stat().st_size)),flush=True)
        original_names = set(src.namelist())
        seen, verified = set(), 0
        for target in paths:
            with zipfile.ZipFile(target) as part:
                for name in part.namelist():
                    assert name not in seen
                    seen.add(name)
                    h = hashlib.sha256()
                    with part.open(name) as stream:
                        for block in iter(lambda: stream.read(1024 * 1024),b''):
                            h.update(block)
                    if name in original_names:
                        expected = hashlib.sha256()
                        with src.open(name) as stream:
                            for block in iter(lambda: stream.read(1024 * 1024),b''):
                                expected.update(block)
                        assert h.hexdigest()==expected.hexdigest(),name
                        verified+=1
        assert original_names <= seen and verified == len(original_names)
    part_rows=[dict(file_name=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in paths]
    result=dict(passed=True,reason='Original prepared Library upload failed before finalization; smaller valid ZIPs used.',
        source_zip_sha256=source_sha,original_entries_unchanged=verified,
        added_delivery_files=['v12/PACKAGE_DOWNLOAD.md','v12/integration/package_parts.py'],
        parts=part_rows,restore='Extract all three ZIPs into the same destination directory. No binary concatenation.',
        scientific_results_changed=False)
    verification_path=OUT/'energy_methods_v12_verification.json'
    verification=json.loads(verification_path.read_text())
    verification['download_parts']=result
    verification_path.write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    names=['energy_methods_v12_report_ko.md','energy_methods_v12_report_initial_ko.md',
           'energy_methods_v12_primary_comparisons.csv','energy_methods_v12_verification.json']+[p.name for p in paths]
    (OUT/'delivery_manifest.json').write_text(json.dumps([dict(file_name=name,bytes=(OUT/name).stat().st_size,sha256=sha(OUT/name)) for name in names],indent=2)+'\n')
    (OUT/'package_parts_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
