from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import copy,json,unittest
import numpy as np
from methods import HERE,LAB,legacy,old,grid_gamma,decide_gates,tetouan_data,study_dataset,digest


def fixture():
    cfg=json.loads((HERE/'protocol.json').read_text())['market'];rng=np.random.default_rng(4242)
    n=280;B=np.abs(rng.normal(5,1,(4,n)));end=np.abs(rng.normal(5,2,(4,n)));d=end-B
    state=np.broadcast_to(np.array([0,1,2,0])[:,None],(4,n));y=np.abs(rng.normal(5,1,n))
    return cfg,B,d,state,y,np.arange(80),np.arange(90,200),np.array([.2,.5,.8])


class Invariants(unittest.TestCase):
    def test_native_original_gate_exact_identity(self):
        c,b,d,s,y,sel,gate,prior=fixture()
        got,_=grid_gamma(b,d,s,y,gate,c,'Wh_mae',True,False,prior)
        oldg=legacy.fit_gamma(b,d,s,y,gate,c,'Wh_mae')
        np.testing.assert_array_equal(got,oldg)

    def test_test_targets_do_not_change_any_gate(self):
        c,b,d,s,y,sel,gate,prior=fixture();pool=[dict(direction=d)]
        before,_=decide_gates(b,y,pool,0,s,sel,gate,c,'Wh_mae')
        yy=y.copy();yy[200:]=1e15
        after,_=decide_gates(b,yy,pool,0,s,sel,gate,c,'Wh_mae')
        for key in before:np.testing.assert_array_equal(before[key][1],after[key][1])

    def test_zero_direction_tie_is_zero(self):
        c,b,d,s,y,sel,gate,prior=fixture()
        for se in [False,True]:
          for po in [False,True]:
            got,_=grid_gamma(b,np.zeros_like(d),s,y,gate,c,'Wh_mae',se,po,prior)
            np.testing.assert_array_equal(got,np.zeros(3))

    def test_prior_off_has_no_prior_dependence(self):
        c,b,d,s,y,sel,gate,prior=fixture()
        a,_=grid_gamma(b,d,s,y,gate,c,'Wh_mae',False,False,prior)
        z,_=grid_gamma(b,d,s,y,gate,c,'Wh_mae',False,False,np.array([100.,-100.,100.]))
        np.testing.assert_array_equal(a,z)

    def test_native_unit_rescaling_preserves_gamma(self):
        c,b,d,s,y,sel,gate,prior=fixture()
        for se in [False,True]:
          for po in [False,True]:
            a,_=grid_gamma(b,d,s,y,gate,c,'Wh_mae',se,po,prior)
            z,_=grid_gamma(b*100,d*100,s,y*100,gate,c,'Wh_mae',se,po,prior)
            np.testing.assert_array_equal(a,z)

    def test_continuous_training_loss_no_worse_than_grid(self):
        c,b,d,s,y,sel,gate,prior=fixture();w=np.asarray(c['path_probabilities'])[:,None]
        for po in [False,True]:
            g,log=grid_gamma(b,d,s,y,gate,c,'Wh_mae',False,po,prior)
            h,_=legacy.objective_gamma(b,d,s,y,gate,c['path_probabilities'],'Wh_mae',prior,c['gate_prior_origins'] if po else 0.)
            for state in range(3):
                mask=s[:,gate]==state;mass=(w*mask).sum();pen=log[state]['prior_penalty_coefficient']
                f=lambda v:float((w*mask*abs(b[:,gate]+v*d[:,gate]-y[gate])).sum()/mass+pen*(v-prior[state])**2)
                self.assertLessEqual(f(h[state]),f(g[state])+1e-12)

    def test_tetouan_unit_and_temporal_contract(self):
        cfg=json.loads((HERE/'protocol.json').read_text())['market']
        data=tetouan_data(LAB/'v9/external_data/tetouan_power_consumption.csv',1,cfg)
        self.assertFalse(data['metadata']['target_is_energy_Wh'])
        self.assertEqual(data['metadata']['physical_units'],'source_power_units_unspecified')
        self.assertLess(data['origins'][data['train'][-1]]+5,data['origins'][data['dev'][0]])
        self.assertLess(data['origins'][data['dev'][-1]]+5,data['origins'][data['test'][0]])
        self.assertTrue(np.isfinite(data['X']).all())

    def test_base_pool_reproduces_v8_recipe(self):
        cfg=copy.deepcopy(json.loads((HERE/'protocol.json').read_text())['market'])
        cfg.update(warmup_checkpoints=[20,40],candidate_steps=2,synthetic_rows=1800)
        seed=9994199;offset=810000000
        original=legacy.run_market(cfg,[seed],offset,None)
        data=old.synthetic_market(offset+seed,cfg)
        result=study_dataset(data,cfg,seed,offset,'synthetic')
        original_rows={r['method']:r['primary_loss'] for r in original['rows']}
        new_rows={r['method']:r['primary_loss'] for r in result['rows']}
        self.assertAlmostEqual(original_rows['ridge'],new_rows['ridge'],places=13)
        self.assertAlmostEqual(original_rows['ridge_base_pool'],new_rows['legacy_gate'],places=13)
        self.assertAlmostEqual(original_rows['ridge_base_objective_erm'],new_rows['continuous_prior0'],places=13)
        self.assertAlmostEqual(original_rows['ridge_base_temporal_shrink'],new_rows['continuous_prior1'],places=13)


if __name__=='__main__':unittest.main(verbosity=2)
