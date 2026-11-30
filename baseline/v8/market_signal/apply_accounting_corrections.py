"""Apply reviewed metadata only to a new complete table, keeping source files intact."""
from pathlib import Path
import csv,hashlib,json

ROOT=Path(__file__).resolve().parent
source=ROOT/'results/acquisition_rows.csv';overlay=ROOT/'accounting_corrections.csv'
verification=json.loads((ROOT/'ACCOUNTING_CORRECTION_VERIFICATION.json').read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest()==verification['original_acquisition_sha256']
assert hashlib.sha256(overlay.read_bytes()).hexdigest()==verification['correction_sha256']
with source.open(newline='') as file:
    reader=csv.DictReader(file);fields=list(reader.fieldnames);original=list(reader)
with overlay.open(newline='') as file:corrections=list(csv.DictReader(file))
assert len(original)==2080 and len(corrections)==320
rows=[dict(row,historical_labels_required_original=row['historical_labels_required'],accounting_correction_applied='False') for row in original]
seen=set();keys=('operator','scenario','seed','method','cap')
for correction in corrections:
    idx=int(correction['source_row_1based'])-1
    assert idx==int(correction['source_row_index']) and idx not in seen
    assert correction['source_table']=='results/acquisition_rows.csv'
    assert correction['field']=='historical_labels_required' and correction['corrected_historical_labels_required']=='0'
    row=rows[idx]
    assert all(row[key]==correction[key] for key in keys)
    assert row['historical_labels_required']==correction['original_value']=='8192'
    row['historical_labels_required']='0';row['accounting_correction_applied']='True';seen.add(idx)
protected=[field for field in fields if field!='historical_labels_required']
for before,after in zip(original,rows):assert all(before[field]==after[field] for field in protected)
assert sum(row['accounting_correction_applied']=='True' for row in rows)==320
outdir=ROOT/'accounting';outdir.mkdir(exist_ok=True);target=outdir/'corrected_acquisition_rows.csv'
with target.open('w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=fields+['historical_labels_required_original','accounting_correction_applied'])
    writer.writeheader();writer.writerows(rows)
report=dict(status='passed',original_rows=2080,corrected_rows=320,source_row_numbering='1-based data row excluding header',
    keys_verified=list(keys),protected_columns_identical=protected,all_original_nonhistorical_fields_identical=True,
    original_source_unchanged=hashlib.sha256(source.read_bytes()).hexdigest()==verification['original_acquisition_sha256'],
    corrected_path=str(target.relative_to(ROOT)),corrected_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
    preserves_original_historical_values=True)
(outdir/'VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
