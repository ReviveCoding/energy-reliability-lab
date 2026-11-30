from __future__ import annotations
import json
from methods import HERE
from analysis import sha,dump
from run import sources

def main():
    c=json.loads((HERE/'protocol.json').read_text());seed=c['final_seeds'][0]
    original=HERE/'results/checkpoints'/str(seed);replay=HERE/'replay_first/checkpoints'/str(seed)
    records=[]
    for p in sorted(original.glob('*.csv')):
        q=replay/p.name;records.append(dict(file=p.name,original_sha256=sha(p),replay_sha256=sha(q),byte_identical=p.read_bytes()==q.read_bytes()))
    assert len(records)==8 and all(r['byte_identical'] for r in records)
    lock=json.loads((HERE/'PROTOCOL_LOCK.json').read_text());assert sources()==lock['sha256']
    report=dict(seed=seed,all_identical=True,full_generator_replayed=True,tables=len(records),files=records,
        locked_source_files=len(lock['sha256']),source_lock_unchanged=True,
        scope='One final seed, all five conditions, three responses, two budgets, two prices, seven policies. New generator and acquisition decisions; no extra independent evidence.',
        new_statistical_units=0)
    dump(HERE/'REPLAY_VERIFICATION.json',report);print(json.dumps(report,indent=2))
if __name__=='__main__':main()
