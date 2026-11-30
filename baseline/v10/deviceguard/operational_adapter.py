"""Collection-order adapter for the locked candidate. Not a deployed service.

The experiment generates counterfactual audits for all comparison policies.
This separate adapter requires the screen to pass before invoking the paid
collection-and-settlement callback. It does not change any frozen final result.
"""
from __future__ import annotations
import numpy as np
from methods import source_screen,audit_evidence,fast_actions

def plan_with_paid_audit(public_meta,deployment_meta,c,budget,price,collect_and_settle):
    n=deployment_meta['base_score'].shape[1]
    if not source_screen(public_meta,c,budget,price,n):
        return dict(choice=np.full(n,-1,int),upfront_total_cost=0.,audit_collected=False,
            evidence=None,receipt=None,screen_pass=False)
    rows,receipt=collect_and_settle()
    # The callback represents genuinely paid observations, settled before launch.
    labels={(r['household_index'],r['window'],r['case']) for r in rows}
    paid=sum(r['query_cost'] for r in rows)+len(labels)*c['study']['target_label_cost']
    assert abs(paid-receipt['total_upfront_cost'])<1e-9
    assert all(r['arrival_time']<=r['deadline'] for r in rows)
    assert max(r['label_arrival_clock'] for r in rows)<receipt['deployment_launch_clock']
    evidence,diagnostics=audit_evidence(rows,c)
    allowed=dict(deployment_meta,eligible=deployment_meta['eligible'].copy())
    allowed['eligible'][1]=False
    allowed['eligible'][:,deployment_meta['state']==0]=False
    # The final candidate is fixed to the mean sign gate, not selected here.
    assert c['v10']['fixed_candidate']=='audit_gate_mean'
    for state in [1,2]:allowed['eligible'][:,deployment_meta['state']==state]&=evidence[state][0]>0
    choice=fast_actions(deployment_meta['base_score'],allowed,int(np.floor(budget*n)),price,paid)
    assert choice is not None
    return dict(choice=choice,upfront_total_cost=paid,audit_collected=True,evidence=evidence,
        diagnostics=diagnostics,receipt=receipt,screen_pass=True)
