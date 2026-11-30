from __future__ import annotations
import numpy as np
from common import old,load_module,LAB,linear_fit,linear_predict,packaged
diag3=load_module('residual_v3_readonly_v4',LAB/'v3/market_signal/run_addendum.py')

class LinearShared(old.TinySharedNetwork):
    def predict(self,X):return (X@self.W+self.b)@self.V+self.c
    def gradients(self,X,Y,weights,decay=0.):
        h=X@self.W+self.b;e=h@self.V+self.c-Y;de=e*weights/len(X);dh=de@self.V.T
        return .5*np.mean((e*e)@weights),dict(W=X.T@dh+decay*self.W,b=dh.sum(0),V=h.T@de+decay*self.V,c=de.sum(0))

def run_diagnostic(cfg,seeds,offset):
    rows=[];details=[];cfg={**cfg,'fresh_seed_base':offset}
    for condition in ('additional','redundant','unrelated'):
      for seed in seeds:
        X,y,Z,B,muG,muX,ix=diag3.problem(cfg,seed,condition);fit=ix['fit'];cal=ix['gamma'];te=ix['test']
        residual=y-B;scale=max(residual[fit].std(),1e-6);aux,auxscale=diag3.residual_targets(Z,muG,fit)
        shuffled=aux.copy();shuffled[fit]=aux[np.random.default_rng(offset+9000+seed).permutation(fit)]
        methods={};predictor=muX-muG
        for name,features in [('full_X_ridge',X),('ridge_aux_feature',np.column_stack((X,predictor)))]:
            beta=linear_fit(features[fit],residual[fit],cfg['ridge_penalty']);methods[name]=(linear_predict(features,beta),0)
        for activation,cls in [('linear',LinearShared),('tanh',old.TinySharedNetwork)]:
            for family in ('noaux','aux','shuffled'):
                model=cls(X.shape[1],cfg['hidden_units'],offset+1000+seed)
                weights=np.array([1.,0.,0.]) if family=='noaux' else np.array([1.,cfg['auxiliary_loss_weight'],cfg['auxiliary_loss_weight']])
                labels=np.column_stack((residual/scale,shuffled if family=='shuffled' else aux))
                rng=np.random.default_rng(offset+3000+seed)
                for _ in range(cfg['updates']):
                    idx=rng.choice(fit,cfg['batch_size'],replace=True)
                    model.step(X[idx],labels[idx],weights,cfg['learning_rate'],cfg['weight_decay'])
                methods[activation+'_'+family]=(model.predict(X)[:,0]*scale,cfg['updates'])
        for method,(d,updates) in methods.items():
            gamma=float(np.clip(np.mean(residual[cal]*d[cal])/max(np.mean(d[cal]**2),1e-15),0,1))
            prediction=B+gamma*d
            rows.append(dict(condition=condition,seed=seed,method=method,mse=float(np.mean((prediction[te]-y[te])**2)),
                unshrunk_mse=float(np.mean((B[te]+d[te]-y[te])**2)),gamma=gamma,
                primary_labels=len(ix['nuisance'])+len(fit),auxiliary_nuisance_labels=len(ix['nuisance']) if method not in ('full_X_ridge','linear_noaux','tanh_noaux') else 0,
                auxiliary_gradient_labels=len(fit) if method.endswith(('_aux','_shuffled')) else 0,
                calibration_labels=len(cal),updates=updates,candidate_count=1,inference_models=3 if method=='ridge_aux_feature' else 2))
        residual_loss=np.mean((np.zeros_like(aux[fit])-aux[fit])**2)
        skip_loss=np.mean(((muG[fit]-Z[fit])/auxscale)**2)
        assert abs(residual_loss-skip_loss)<1e-12
        details.append(dict(condition=condition,seed=seed,residual_skip_loss_error=abs(residual_loss-skip_loss),
            linear_feature_rank=int(np.linalg.matrix_rank(np.column_stack((np.ones(len(fit)),X[fit])))),augmented_feature_rank=int(np.linalg.matrix_rank(np.column_stack((np.ones(len(fit)),X[fit],predictor[fit])))),
            note='Predicted linear auxiliary features change ridge penalty, not the intercept-augmented linear function class.'))
        print(f'diagnostic v4 {condition} seed={seed} done',flush=True)
    return packaged(rows,['condition'],['full_X_ridge','linear_noaux','tanh_noaux','tanh_shuffled'],['mse','unshrunk_mse','gamma'],decisions=details)
