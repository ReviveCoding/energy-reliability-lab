from __future__ import annotations
import numpy as np
from scipy.special import softmax
from common import old,LAB,load_module,normalize,aggregates,paired

v2signal=load_module('signal_v2_readonly_v3',LAB/'v2/market_signal/signal_methods.py')

def truth_tables(cfg):
    G,B,E=cfg['contexts'],cfg['target_bins'],cfg['release_events']
    y=np.arange(B); means=np.linspace(.8,B-1.8,G)+.3*np.sin(np.arange(G))
    priors=softmax(-.5*((y[None,:]-means[:,None])/1.25)**2,axis=1)
    laws=[]
    for stage in range(2):
        law=np.empty((G,B,E))
        for g in range(G):
            absent=.13+.12*y/(B-1)+.03*np.cos(g+stage)
            centers=np.linspace(.5,B-1.5,E-1)+.2*np.sin(g)
            present=softmax(-.5*((y[:,None]-centers)/(1.1+.25*stage))**2,axis=1)
            law[g,:,0]=absent; law[g,:,1:]=(1-absent[:,None])*present
        laws.append(law)
    return priors,laws

def generate_data(seed,cfg,dgp='independent'):
    rng=np.random.default_rng(seed)
    n=sum(cfg[k] for k in ('fit_episodes','tune_episodes','select_episodes','test_episodes'))
    priors,laws=truth_tables(cfg)
    g=rng.integers(cfg['contexts'],size=n)
    y=np.array([rng.choice(cfg['target_bins'],p=priors[c]) for c in g])
    e1=np.array([rng.choice(cfg['release_events'],p=laws[0][c,z]) for c,z in zip(g,y)])
    e2=np.array([rng.choice(cfg['release_events'],p=laws[1][c,z]) for c,z in zip(g,y)])
    if dgp=='dependent':
        copy=rng.random(n)<cfg['dependent_event_probability']; e2[copy]=e1[copy]
    elif dgp=='null':
        e1=rng.integers(cfg['release_events'],size=n); e2=rng.integers(cfg['release_events'],size=n)
    elif dgp!='independent': raise ValueError(dgp)
    return g,y,e1,e2

def indices(cfg):
    a=cfg['fit_episodes']; b=a+cfg['tune_episodes']; c=b+cfg['select_episodes']; d=c+cfg['test_episodes']
    return dict(fit=np.arange(a),tune=np.arange(a,b),select=np.arange(b,c),test=np.arange(c,d))

def tree_from_joint(joint):
    joint=np.asarray(joint,float)
    p0=joint.sum((1,2)); rho1=joint.sum((2,3))
    q1=normalize(joint.sum(2)); q2=normalize(joint)
    rho2=normalize(joint.sum(3))
    return dict(p0=p0,rho1=rho1,rho2=rho2,q1=q1,q2=q2)

def score_tree(tree,data,ix):
    g,y,e1,e2=[x[ix] for x in data]
    result=old.score_probabilities(tree['q2'][g,e1,e2],y)
    result.update(prior_log_score=old.score_probabilities(tree['p0'][g],y)['log_score'],
        stage1_log_score=old.score_probabilities(tree['q1'][g,e1],y)['log_score'],
        event1_log_score=old.score_probabilities(tree['rho1'][g],e1)['log_score'],
        event2_log_score=old.score_probabilities(tree['rho2'][g,e1],e2)['log_score'])
    return result

def fit_models(data,cfg,ix):
    g,y,e1,e2=data; G,B,E=cfg['contexts'],cfg['target_bins'],cfg['release_events']; fit=ix['fit']
    counts=np.zeros((G,E,E,B)); np.add.at(counts,(g[fit],e1[fit],e2[fit],y[fit]),1)
    disc_options={}
    for alpha in cfg['smoothing_candidates']:
        J=counts+alpha; J/=J.sum((1,2,3),keepdims=True)
        disc_options[alpha]=J
    alpha=min(disc_options,key=lambda a:score_tree(tree_from_joint(disc_options[a]),data,ix['tune'])['log_score'])
    p0=normalize(counts.sum((1,2))+1.)
    c1=counts.sum(2).transpose(0,2,1); c2=counts.sum(1).transpose(0,2,1)
    pooled1=normalize(c1.sum(0)+1.); pooled2=normalize(c2.sum(0)+1.)
    gen_options={}
    for strength in cfg['generative_shrinkage_candidates']:
        l1=normalize(c1+strength*pooled1[None]); l2=normalize(c2+strength*pooled2[None])
        J=p0[:,None,None,:]*l1.transpose(0,2,1)[:,:,None,:]*l2.transpose(0,2,1)[:,None,:,:]
        gen_options[strength]=J/J.sum((1,2,3),keepdims=True)
    strength=min(gen_options,key=lambda s:score_tree(tree_from_joint(gen_options[s]),data,ix['tune'])['log_score'])
    return gen_options[strength],disc_options[alpha],dict(discriminative_smoothing=alpha,generative_shrinkage=strength,
        fit_labels=len(fit),tune_labels=len(ix['tune']),selection_labels=len(ix['select']))

def supplied_contract(joint,cfg,prior_bad,release_bad):
    tree=tree_from_joint(joint)
    out={k:tree[k].copy() for k in ('p0','rho1','rho2')}
    if prior_bad:
        wrong=np.full(cfg['target_bins'],.05/(cfg['target_bins']-1)); wrong[0]=.95
        w=cfg['bad_prior_mixing_weight']; out['p0']=(1-w)*out['p0']+w*wrong
    if release_bad:
        w=cfg['bad_release_law_mixing_weight']
        for key in ('rho1','rho2'): out[key]=(1-w)*out[key]+w*out[key][...,::-1]
    return out

def project_joint(reference,prior,release,tolerance=1e-11):
    q,error,iterations=old.kl_project(prior,release,normalize(reference),tolerance=tolerance)
    return release[:,None]*q,error,iterations

def budget_segment(hard,reference,prior,release,epsilon_prior,epsilon_release):
    if epsilon_prior<0 or epsilon_release<0: raise ValueError('Nonnegative budgets required')
    reference=np.asarray(reference,float); reference=reference/reference.sum()
    colgap=float(np.abs(reference.sum(0)-prior).sum()); rowgap=float(np.abs(reference.sum(1)-release).sum())
    scale=1.
    for gap,budget in ((colgap,epsilon_prior),(rowgap,epsilon_release)):
        if gap>1e-14: scale=min(scale,budget/gap)
    scale=float(np.clip(scale,0,1)); J=hard+scale*(reference-hard)
    return J,scale

def build_tree(gen,disc,contract,lam,epsilon=0.,rule='hard',tolerance=1e-11):
    if not 0<=lam<=1: raise ValueError('Bridge weight outside [0,1]')
    G,E,_,B=gen.shape
    q0=contract['p0'].copy(); q1=np.empty((G,E,B)); q2=np.empty((G,E,E,B))
    rho1=np.empty((G,E)); rho2=np.empty((G,E,E)); shifts=[]; max_projection=0.; max_dual=0.
    def node(KG,KD,parent,rho):
        nonlocal max_projection,max_dual
        KG=KG/KG.sum(); KD=KD/KD.sum()
        JG,eg,_=project_joint(KG,parent,rho,tolerance)
        JD,ed,_=project_joint(KD,parent,rho,tolerance)
        H=(1-lam)*JG+lam*JD; K=(1-lam)*KG+lam*KD
        max_projection=max(max_projection,eg,ed)
        if rule=='hard': J=H; scale=0.
        elif rule=='budget': J,scale=budget_segment(H,K,parent,rho,epsilon,epsilon)
        elif rule=='penalty':
            J,diag=v2signal.soft_joint(parent,rho,normalize(K),1.,1.)
            scale=None; max_dual=max(max_dual,diag['dual_gradient_error'])
        else: raise ValueError(rule)
        row=J.sum(1); col=J.sum(0)
        shifts.append(dict(prior_l1=float(np.abs(col-parent).sum()),release_l1=float(np.abs(row-rho).sum()),scale=scale))
        return normalize(J),row
    for g in range(G):
        q1[g],rho1[g]=node(gen[g].sum(1),disc[g].sum(1),q0[g],contract['rho1'][g])
        for e1 in range(E):
            q2[g,e1],rho2[g,e1]=node(gen[g,e1],disc[g,e1],q1[g,e1],contract['rho2'][g,e1])
    tree=dict(p0=q0,q1=q1,q2=q2,rho1=rho1,rho2=rho2)
    gap1=np.einsum('ge,geb->gb',rho1,q1)-q0
    gap2=np.einsum('gej,gejb->geb',rho2,q2)-q1
    supplied1=np.einsum('ge,geb->gb',contract['rho1'],q1)-q0
    supplied2=np.einsum('gej,gejb->geb',contract['rho2'],q2)-q1
    leaf=np.einsum('ge,gej,gejb->gb',contract['rho1'],contract['rho2'],q2)-q0
    tree['diagnostics']=dict(issued_prior_max_abs=float(max(abs(gap1).max(),abs(gap2).max())),
        issued_prior_max_l1=float(max(abs(gap1).sum(-1).max(),abs(gap2).sum(-1).max())),
        supplied_law_max_l1=float(max(abs(supplied1).sum(-1).max(),abs(supplied2).sum(-1).max())),
        root_leaf_max_l1=float(abs(leaf).sum(-1).max()),
        row_max_l1=max(x['release_l1'] for x in shifts),column_max_l1=max(x['prior_l1'] for x in shifts),
        normalization_error=float(max(abs(tree[k].sum(-1)-1).max() for k in tree)),
        minimum_probability=float(min(tree[k].min() for k in tree)),max_projection_error=max_projection,max_dual_error=max_dual)
    return tree

def diagnose_free(tree):
    g1=np.einsum('ge,geb->gb',tree['rho1'],tree['q1'])-tree['p0']
    g2=np.einsum('gej,gejb->geb',tree['rho2'],tree['q2'])-tree['q1']
    return dict(issued_prior_max_abs=float(max(abs(g1).max(),abs(g2).max())),
        issued_prior_max_l1=float(max(abs(g1).sum(-1).max(),abs(g2).sum(-1).max())),
        supplied_law_max_l1=None,root_leaf_max_l1=None,row_max_l1=None,column_max_l1=None,
        normalization_error=float(max(abs(tree[k].sum(-1)-1).max() for k in tree)),
        minimum_probability=float(min(tree[k].min() for k in tree)),max_projection_error=0.,max_dual_error=0.)

def choose_offline_methods(gen,disc,contract,data,ix,cfg):
    hard={lam:build_tree(gen,disc,contract,lam,tolerance=cfg['projection_tolerance']) for lam in cfg['bridge_grid']}
    scores={lam:score_tree(tree,data,ix['select']) for lam,tree in hard.items()}
    best=min(scores,key=lambda k:scores[k]['log_score']); base=scores[best]
    budget={0.:hard[best]}
    budget_scores={0.:base}
    for epsilon in cfg['coherence_budgets']:
        if epsilon:
            budget[epsilon]=build_tree(gen,disc,contract,best,epsilon,'budget',cfg['projection_tolerance'])
            budget_scores[epsilon]=score_tree(budget[epsilon],data,ix['select'])
    feasible=[eps for eps,score in budget_scores.items() if all(score[key]<=base[key]+cfg['event_tolerance_nats']+1e-12 for key in ('event1_log_score','event2_log_score'))]
    selected_epsilon=min(feasible,key=lambda eps:budget_scores[eps]['log_score'])
    methods={'free_generative':tree_from_joint(gen),'free_discriminative':tree_from_joint(disc),
        'hard_generative':hard[0.],'hard_discriminative':hard[1.],'hard_fixed_half_bridge':hard[.5],
        'hard_selected_bridge':hard[best],'budget_005':budget[.05],'budget_010':budget[.1],
        'budget_020':budget[.2],'budget_selected':budget[selected_epsilon],
        'soft_fixed_penalty_reference':build_tree(gen,disc,contract,best,rule='penalty',tolerance=cfg['projection_tolerance'])}
    decisions=dict(selected_lambda=best,selected_budget=selected_epsilon,hard_scores=scores,budget_scores=budget_scores,
                   event_feasible_budgets=feasible)
    return methods,decisions

def run_offline(cfg,seeds,fresh_base):
    rows=[]; decisions=[]
    ix=indices(cfg)
    for dgp_i,dgp in enumerate(('independent','dependent','null')):
        for seed in seeds:
            data=generate_data(fresh_base+100000+dgp_i*10000+seed,cfg,dgp)
            gen,disc,fit_info=fit_models(data,cfg,ix)
            for scenario,pbad,rbad in [('matched',False,False),('wrong_prior',True,False),('wrong_release',False,True),('both_wrong',True,True)]:
                contract=supplied_contract(disc,cfg,pbad,rbad)
                methods,choice=choose_offline_methods(gen,disc,contract,data,ix,cfg)
                for name,tree in methods.items():
                    scores=score_tree(tree,data,ix['test'])
                    diag=diagnose_free(tree) if name.startswith('free_') else tree['diagnostics']
                    epsilon={'budget_005':.05,'budget_010':.1,'budget_020':.2,'budget_selected':choice['selected_budget']}.get(name,0.)
                    lam={'hard_generative':0.,'hard_discriminative':1.,'hard_fixed_half_bridge':.5}.get(name,choice['selected_lambda'])
                    if name.startswith('free_'): lam=None
                    row=dict(dgp=dgp,scenario=scenario,seed=seed,method=name,
                        contract='own' if name.startswith('free_') else 'relaxed' if name.startswith('soft_') else 'bounded' if name.startswith('budget') else 'fixed',
                        bridge_lambda=lam,epsilon_prior=epsilon,epsilon_release=epsilon,fit_labels=cfg['fit_episodes'],
                        tune_labels=cfg['tune_episodes'],selection_labels=cfg['select_episodes'],**scores,**diag)
                    if name.startswith('hard_'):
                        assert row['issued_prior_max_abs']<2e-10
                    if name.startswith('budget'):
                        assert row['column_max_l1']<=epsilon+2e-10
                        assert row['row_max_l1']<=epsilon+2e-10
                        assert row['supplied_law_max_l1']<=2*epsilon+3e-10
                        assert row['root_leaf_max_l1']<=4*epsilon+5e-10
                    rows.append(row)
                decisions.append(dict(dgp=dgp,scenario=scenario,seed=seed,fit=fit_info,selection=choice))
            print(f'signal offline v3 dgp={dgp} seed={seed} complete',flush=True)
    metrics=['log_score','brier','ordered_crps','prior_log_score','stage1_log_score','event1_log_score','event2_log_score',
        'issued_prior_max_abs','issued_prior_max_l1','supplied_law_max_l1','root_leaf_max_l1','row_max_l1','column_max_l1']
    return dict(rows=rows,aggregate=aggregates(rows,['dgp','scenario','method'],metrics),
        paired=paired(rows,['dgp','scenario'],['hard_generative','hard_discriminative','hard_selected_bridge','hard_fixed_half_bridge'],metrics),decisions=decisions)
