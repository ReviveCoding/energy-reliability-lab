"""Reproduce all v4 pilots into a new directory; never opens generated files."""
from __future__ import annotations
import argparse,json,os,subprocess,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--only',choices=['deviceguard','market_signal','physical','twinresolve','twin_geometry'])
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='1'
    env['PYTHONDONTWRITEBYTECODE']='1'
    jobs=[('deviceguard','deviceguard/run.py'),('market_signal','market_signal/run.py'),
          ('physical','physical/run.py'),('twinresolve','twinresolve/run.py'),
          ('twin_geometry','twinresolve/geometry_addendum.py')]
    records=[]
    for name,relative in jobs:
        if args.only and name!=args.only:continue
        script=HERE/relative
        command=[sys.executable,'-B',str(script),'--output',str(out/name)]
        print(f'Running {name}',flush=True)
        with (out/f'{name}.log').open('w') as log:
            completed=subprocess.run(command,cwd=script.parent,env=env,stdout=log,stderr=subprocess.STDOUT)
        records.append({'project':name,'returncode':completed.returncode,'output':str(out/name)})
        (out/'RUN_STATUS.json').write_text(json.dumps(records,indent=2)+'\n')
        if completed.returncode:raise RuntimeError(f'{name} failed; inspect its log')
    print('All requested v4 runs completed. No file preview was opened.',flush=True)


if __name__=='__main__':main()
