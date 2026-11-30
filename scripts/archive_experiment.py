#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, subprocess
from pathlib import Path

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(8*1024*1024),b''): h.update(c)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('artifact_dir')
    ap.add_argument('--output',default='ARTIFACT_MANIFEST.json')
    args=ap.parse_args()
    root=Path(args.artifact_dir).resolve()
    files=[]
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.name != args.output:
            files.append({'path':str(p.relative_to(root)),'size_bytes':p.stat().st_size,'sha256':sha256(p)})
    commit=subprocess.run(['git','rev-parse','HEAD'],text=True,capture_output=True).stdout.strip()
    out={'root':str(root),'git_commit':commit,'files':files}
    (root/args.output).write_text(json.dumps(out,indent=2))
    print(root/args.output)
if __name__=='__main__': main()
