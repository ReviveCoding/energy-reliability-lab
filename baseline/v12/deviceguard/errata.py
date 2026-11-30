"""Correct reporting of literal null responses without altering v11 artifacts."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json,shutil
import numpy as np,pandas as pd
from methods import HERE,LAB
from analysis import read_csv,aggregate,gain_cv,completeness,dump,sha

def main():
    out=HERE/'errata_v11';assert not out.exists();out.mkdir()
    old=LAB/'v11/deviceguard';c=json.loads((old/'protocol.json').read_text())
    paths=[old/'results/per_seed.csv',old/'results/aggregate.csv',old/'development/audit_queries.csv',
        old/'development/gain_cv.csv',old/'development/gain_cv_summary.csv',old/'DEVELOPMENT_SELECTION.json']
    before={str(p.relative_to(LAB)):sha(p) for p in paths}
    for p in paths[1:]:
        if p.name!='audit_queries.csv':shutil.copyfile(p,out/('original_'+p.name))
    raw=read_csv(paths[0]);corrected=aggregate(raw);original=read_csv(old/'results/aggregate.csv')
    corrected.to_csv(out/'corrected_aggregate.csv',index=False,float_format='%.17g')
    raw_default=pd.read_csv(paths[0]);keys=['seed','condition','response_type','budget_per_case','price','policy']
    filters=lambda x:x[(x.response_type=='heterogeneous')&(x.budget_per_case==.5)&(x.price==.02)].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(filters(raw),filters(raw_default))
    cv,scores=gain_cv(read_csv(old/'development/audit_queries.csv'),c)
    cv.to_csv(out/'corrected_gain_cv.csv',index=False,float_format='%.17g')
    scores.to_csv(out/'corrected_gain_cv_summary.csv',index=False,float_format='%.17g')
    ocv=read_csv(old/'development/gain_cv.csv');join=ocv.merge(cv,on=['prior','ridge','seed','condition','response_type','fold'],suffixes=('_old','_corrected'))
    maximum_error=float(np.max(np.abs(join.heldout_gain_mse_old-join.heldout_gain_mse_corrected)))
    assert len(raw)==7680 and len(original)==320 and len(corrected)==480
    assert len(ocv)==480 and len(cv)==720 and len(join)==480 and maximum_error<1e-12
    assert set(cv.response_type)=={'homogeneous','heterogeneous','null'}
    assert all(sha(LAB/p)==s for p,s in before.items())
    result=dict(original_files_unchanged=True,source_sha256=before,
        cause='pandas default NA parsing converts literal null to missing; groupby default drops missing groups',
        original_aggregate_cells=len(original),corrected_aggregate_cells=len(corrected),omitted_null_aggregate_cells=160,
        raw_rows=len(raw),raw_null_rows=int((raw.response_type=='null').sum()),
        original_cv_description='all5conditions3responses',actual_original_cv_responses=sorted(ocv.response_type.unique().tolist()),
        original_cv_rows=len(ocv),corrected_cv_rows=len(cv),omitted_null_cv_rows=240,
        unchanged_common_cv_cells=len(join),max_common_cv_mse_difference=maximum_error,
        original_selected=json.loads((old/'DEVELOPMENT_SELECTION.json').read_text()),
        corrected_retrospective_best=scores.iloc[0].to_dict(),
        primary_heterogeneous_rows=len(filters(raw)),primary_unchanged=True,
        no_v11_refit_or_retuning=True,corrected_historical_cv_not_used_to_select_v12=True)
    dump(out/'PROVENANCE.json',result)
    text='''# v11 최초 기록과 정정\n\nv11 원본은 수정하지 않았다. 이 폴더의 original_ 파일은 당시 산출물의 사본이다.\n\n## 최초 기록\n\n개발 선택 설명은 5조건과 3response 전부를 사용했다고 적었으나, 실제 gain_cv.csv는 480행이고 homogeneous/heterogeneous 두 response만 포함했다. 최종 aggregate.csv도 320셀만 포함했다.\n\n## 원인과 정정\n\npandas의 기본 결측값 파싱이 문자 null을 결측값으로 바꿨고, groupby가 그 그룹을 제외했다. v12는 keep_default_na=False, na_values=['']로 빈 필드만 결측 처리한다. 수정된 집계는 480셀, 수정된 과거 개발 CV는 720행이다. 누락분은 null 집계160셀과 CV240행이다. v11 원시 결과7680행 중 null2560행은 원래 존재했다.\n\n기존 CV480행의 계산값은 정정 CV의 동일 셀과 수치적으로 일치한다. heterogeneous/.5/.02 primary640행도 동일하다. 따라서 기존 primary 결과가 바뀌는 정정은 아니다. null 응답까지 검증했다는 과거 CV 설명과 전체 집계의 완전성을 바로잡는 정정이다.\n\n정정 CV의 최선 설정은 과거 자료의 사후 재계산이며 v11 선택을 소급 교체하지 않는다. v12 설정은 지정된 새 개발 seed만으로 고른다. 정확한 숫자와 입력 해시는 PROVENANCE.json에 있다.\n'''
    side_by_side='''| 항목 | 최초 문구 또는 산출물 | 정정 문구 또는 산출물 | 직접 증거 |
| --- | --- | --- | --- |
| 개발 CV 범위 | all5conditions3responses | 실제 최초 CV는 homogeneous/heterogeneous만, 정정 후 null 포함3response | original_DEVELOPMENT_SELECTION.json, original_gain_cv.csv, corrected_gain_cv.csv |
| 개발 CV 셀 수 | 480행 | 720행, null240행 복원 | PROVENANCE.json의 original_cv_rows/corrected_cv_rows |
| 최종 집계 | 320셀 | 480셀, null160셀 복원 | original_aggregate.csv, corrected_aggregate.csv |
| primary 영향 | heterogeneous/.5/.02 640행 | 동일640행, 수치 변경 없음 | PROVENANCE.json의 primary_unchanged |
'''
    text=text.replace('## 원인과 정정',side_by_side+'\n## 원인과 정정')
    (HERE/'ERRATA_KO.md').write_text(text)
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
