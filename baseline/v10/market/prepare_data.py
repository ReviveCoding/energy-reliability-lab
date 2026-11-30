"""Reproducible UCI235 archive ingestion. No model or test-risk computation."""
from pathlib import Path
import json,hashlib,zipfile,io
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
def main():
    p=HERE/'external_data';z=p/'household_power_original.zip'
    with zipfile.ZipFile(z) as f:
        names=f.namelist();assert names==['household_power_consumption.txt']
        d=pd.read_csv(f.open(names[0]),sep=';',na_values=['?'],low_memory=False)
    dates=pd.to_datetime(d.Date+' '+d.Time,format='%d/%m/%Y %H:%M:%S')
    assert dates.is_monotonic_increasing and not dates.duplicated().any()
    x=d.drop(columns=['Date','Time']).apply(pd.to_numeric);x.index=dates
    means=x.resample('10min').mean();counts=x.resample('10min').count()
    # Keep all timestamps. Feature gaps are filled causally later. Targets with
    # incomplete minute readings are excluded under a locked complete-target rule.
    for col in x:means[col+'_count']=counts[col]
    means.index.name='DateTime';out=p/'household_10min.csv'
    means.to_csv(out,float_format='%.17g')
    meta=dict(dataset='UCI235 Individual Household Electric Power Consumption',
        url='https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption',
        download_url='https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip',
        doi='10.24432/C58K54',authors=['Georges Hebrail','Alice Berard'],license='CC BY 4.0',
        downloaded_utc='2026-11-26',minute_rows=len(x),ten_minute_rows=len(means),
        first_timestamp=str(dates.iloc[0]),last_timestamp=str(dates.iloc[-1]),
        unit='kW for Global_active_power',timezone='source local timestamps; no timezone conversion',
        aggregate_rule='mean in left-closed 10-minute bins; 10 valid minutes required for target bin',
        raw_sha256=hashlib.sha256(z.read_bytes()).hexdigest(),csv_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        incomplete_target_bins=int((counts.Global_active_power!=10).sum()),
        external_to_versions_1_through_9=True,weather_dataset=False,independent_households=1)
    (p/'SOURCE.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta))
if __name__=='__main__':main()
